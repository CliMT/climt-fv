"""The dycore in time: tendency, Wicker-Skamarock RK3 step, time-step limit and run loop.

In a hydrostatic run z is a diagnostic. It is balanced over the ground z[-1] before the energy's slopes and the motion
are taken: at the start of a run, at every stage and at the end of a step; w is 0.

Between the stops of the run loop (``climt_fv.driver``) the state is not checked. What conserves what is in
:mod:`climt_fv.dycore.motion` and :mod:`climt_fv.dycore.sources`: energy is exact in space, not over a time step.
"""

from .. import driver
from .._xp import namespace, tree_map
from ..integrate import ws_rk3
from .energy import balanced_heights, slopes
from .motion import motion
from .sources import source_rates
from .thermo import mixture, pressure_temperature

_RK3_IMAGINARY = 1.73   # the RK3 region reaches sqrt(3) along the imaginary axis


def _balanced(state, config, planet, column):
    """``state`` with z balanced and w 0 if the run is hydrostatic, else ``state``."""
    if config.nonhydrostatic:
        return state
    z = balanced_heights(state.mass, state.entropy, state.water, state.z[-1], planet, column)
    return state._replace(z=z, w=0 * state.w)


def _add(rates, held):
    return rates if held is None else tree_map(lambda a, b: a + b, rates, held)


def tendency(state, config, planet, column, sources=None):
    """(rates, heat): the rates of change by the motion and by ``sources``, a ``DycoreState`` per second.

    ``sources`` is a :class:`climt_fv.dycore.sources.Sources` or None. ``heat`` (W/m2 per layer) is that of
    ``motion.motion``. In a hydrostatic run the rates are those at the balanced heights, and those of z and w are 0.
    """
    state = _balanced(state, config, planet, column)
    slope = slopes(state, config, planet, column)
    mass_source = 0 * state.mass if sources is None else sources.mass
    held = None if sources is None else source_rates(sources, state, slope, config)
    rates, heat = motion(state, slope, mass_source, config, planet, column)
    return _add(rates, held), heat


def step(state, config, planet, column, dt, sources=None):
    """(state, returned): one Wicker-Skamarock RK3 step of ``dt`` seconds.

    ``sources`` and the entropy they give are evaluated once, at the start of the step, and held through the stages.
    ``returned`` (W/m2) is the box mean of the column sum of the last stage's heat. Mass and water change by
    ``dt`` times the sources; energy is not exact over a time step.
    """
    state = _balanced(state, config, planet, column)
    if sources is None:
        mass_source, held = 0 * state.mass, None
    else:
        mass_source = sources.mass
        held = source_rates(sources, state, slopes(state, config, planet, column), config)

    def rhs(stage):
        stage = _balanced(stage, config, planet, column)
        rates, heat = motion(stage, slopes(stage, config, planet, column), mass_source, config, planet, column)
        return _add(rates, held), heat

    new, heat = ws_rk3(state, rhs, dt)
    xp = namespace(heat)
    return _balanced(new, config, planet, column), xp.mean(xp.sum(heat, axis=0))


def max_stable_dt(state, config, planet, *, safety=0.8):
    """``safety`` times the longest stable RK3 step of ``dt`` in s: 1.73 / (2 (c + |wind|) sqrt(sum 1/dx2 + 1/dz2)).

    c is the largest sound speed, sqrt(cp / (cp - R) R T), of the layers' mixtures at the heights of ``state.z`` (which
    a hydrostatic run should have balanced), |wind| the largest magnitude among the wind components and, in a
    non-hydrostatic run, w. dz is the smallest layer depth; a hydrostatic run has no vertical term. sum 1/dx2 is a
    quarter of the largest eigenvalue of the lattice's Laplacian, which is 4/d2 on a slice, 8/d2 on squares and 9 x
    2/(3 d2) = 6/d2 on hexagons. An estimate, not a guarantee: a run's guard catches what it misses. Under JAX the
    result may be a tracer.
    """
    xp = namespace(state.mass, state.entropy, *state.water, *state.wind, state.z, state.w, *planet)
    depth = state.z[:-1] - state.z[1:]
    _, T = pressure_temperature(state.mass, state.entropy, state.water, depth, planet)
    R, cp = mixture(state.mass, state.water, planet)
    sound = xp.max(xp.sqrt(cp / (cp - R) * R * T))
    winds = (*state.wind, state.w) if config.nonhydrostatic else state.wind
    wind = xp.max(xp.stack([xp.max(xp.abs(u)) for u in winds]))
    # The Laplacian (divergence of gradient) multiplies a Fourier mode by per_area / distance x the sum over the
    # directions of 2 - 2 cos(phase step), at most: one direction 4; two 4 + 4; three, 120 degrees apart, 3 x 3.
    lattice = config.geometry
    largest = lattice.per_area / lattice.distance * {1: 4., 2: 8., 3: 9.}[len(lattice.shifts)]
    inverse_squares = largest / 4
    if config.nonhydrostatic:
        inverse_squares = inverse_squares + 1 / xp.min(depth)**2
    return safety * _RK3_IMAGINARY / (2 * (sound + wind) * xp.sqrt(inverse_squares))


def _step(state, t, dt, traced, static):
    """``step`` with the processes' sources at time ``t``, as ``climt_fv.driver.run`` calls it."""
    planet, column = traced
    config, processes = static
    sources = None if processes is None else processes(state, t, config, planet, column)
    return step(state, config, planet, column, dt, sources)


def _health(xp, state):
    """One boolean: all fields finite, every layer with mass and depth."""
    healthy = xp.all(state.mass > 0) & xp.all(state.z[:-1] - state.z[1:] > 0)
    for field in (*state.wind, state.mass, state.entropy, *state.water, state.z, state.w):
        healthy = healthy & xp.all(xp.isfinite(field))
    return (healthy,)


def _guard(n, dt, healthy):
    if not bool(healthy):
        raise FloatingPointError(f"step {n}: a field is no longer finite, or a layer has no mass or no depth "
                                 f"(t = {n * dt:.6g} s). The run became unstable or a process took more than there "
                                 "was: reduce dt.")


def _text(x):
    """``x`` for a message; a tracer under ``jax.grad`` has no float."""
    try:
        return f"{float(x):.6g}"
    except Exception:  # a JAX tracer
        return str(x)


def run(state, config, planet, column, dt, nsteps, *, processes=None, save_every=None, check_every=200,
        snapshot=None):
    """Advance ``state`` by ``nsteps`` steps of ``dt`` seconds from t = 0; returns ``driver.RunResult``.

    ``processes(state, t, config, planet, column) -> Sources`` gives what arrives in the step that starts at ``t``;
    None is adiabatic. It sees balanced heights in a hydrostatic run. The result's ``flux`` is ``step``'s
    ``returned`` of the last step (W/m2; None if ``nsteps`` is 0). Snapshots are the states after steps save_every,
    2 save_every, ..., passed through ``snapshot``.

    A NumPy state runs a Python loop, a JAX state a jitted scan: ``config`` and ``processes`` are static (compared by
    identity: a function made anew compiles anew), ``planet`` and ``column`` are traced.

    Raises ValueError before stepping if ``dt`` exceeds ``max_stable_dt(..., safety=1)`` of the initial state, or if
    the sources' waters are not the state's, and FloatingPointError("step n: ...") if a check (at step 0 and at least
    every ``check_every`` steps) finds a field that is not finite or a layer without mass or depth.
    """
    driver.check_schedule(nsteps, save_every, check_every)
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_text(dt)}")
    state = _balanced(state, config, planet, column)
    limit = max_stable_dt(state, config, planet, safety=1.)
    if dt > limit:
        raise ValueError(f"dt = {_text(dt)} s exceeds the stability limit max_stable_dt(state, config, planet, "
                         f"safety=1) = {_text(limit)} s; use a shorter step, dt <= {_text(.8 * limit)} s")
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, column),
                      static=(config, processes), save_every=save_every, check_every=check_every, snapshot=snapshot)
