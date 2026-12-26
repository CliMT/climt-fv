"""The dycore in time: tendency, Wicker-Skamarock RK3 step, time-step limit and run loop.

In a hydrostatic run z is a diagnostic. It is balanced over the ground z[-1] before the energy's slopes and the motion
are taken: at the start of a run, at every stage and at the end of a step; w is 0.

Between the stops of the run loop (``climt_fv.driver``) the state is not checked. What conserves what is in
:mod:`climt_fv.dycore.motion` and :mod:`climt_fv.dycore.sources`: energy is exact in space, not over a time step.
"""

import numpy as np

from .. import driver
from .._xp import namespace, tree_map
from ..integrate import ws_rk3
from .acoustic import frozen, sub_step
from .energy import balanced_heights, slopes
from .motion import _mass_fluxes, motion, motion_and_parts
from .sources import source_rates
from .state import Column
from .thermo import mixture, pressure_temperature

_RK3_IMAGINARY = 1.73   # the RK3 region reaches sqrt(3) along the imaginary axis
# The largest (sound + wind) dt sqrt(sum 1/dx2) of a step with acoustic sub-steps, however many they are:
# docs/acoustic_substeps.md, section 3.
_SPLIT_COURANT = 2.8


def _check_shapes(state, config, column):
    """Refuse a state or a column whose shapes are not those of ``config``. Reads shapes only, so tracers pass."""
    nz, ny, nx = config.shape
    advice = "use the config that the state was made for, or build the state for this one"
    fields = [("mass", state.mass), ("entropy", state.entropy), ("z", state.z), ("w", state.w)]
    fields += [(f"wind[{i}]", u) for i, u in enumerate(state.wind)]
    fields += [(f"water[{i}]", m) for i, m in enumerate(state.water)]
    for name, field in fields:
        shape = (nz + 1, ny, nx) if name == "z" else config.shape
        if np.shape(field) != shape:
            raise ValueError(f"state.{name} has shape {np.shape(field)}, but config.shape = {config.shape} needs "
                             f"{shape}: {advice}")
    winds = len(config.geometry.shifts)
    if len(state.wind) != winds:
        raise ValueError(f"state.wind has {len(state.wind)} components, but lattice = {config.lattice!r} with "
                         f"config.shape = {config.shape} needs {winds}: {advice}")
    if len(state.water) > 2:
        raise ValueError(f"the state has {len(state.water)} waters, but its water must be (), (vapour,) or (vapour, "
                         "condensate): leave the others out")
    if np.shape(column.p_top) != ():
        raise ValueError(f"column.p_top has shape {np.shape(column.p_top)}: give a scalar pressure at the lid")
    if np.shape(column.shares) != (nz, 1, 1):
        raise ValueError(f"column.shares has shape {np.shape(column.shares)}, but config.shape = {config.shape} needs "
                         f"{(nz, 1, 1)}, one share per layer: a profile is shares[:, None, None]")


def _balanced(state, config, planet, column):
    """``state`` with z balanced and w 0 if the run is hydrostatic, else ``state``."""
    if not config.hydrostatic:
        return state
    z = balanced_heights(state.mass, state.entropy, state.water, state.z[-1], planet, column)
    return state._replace(z=z, w=0 * state.w)


def _add(rates, held):
    return rates if held is None else tree_map(lambda a, b: a + b, rates, held)


def tendency(state, config, planet, column, sources=None):
    """(rates, heat): the rates of change by the motion and by ``sources``, a ``DycoreState`` per second.

    ``sources`` is a :class:`climt_fv.dycore.sources.Sources` or None. ``heat`` (W/m2 per layer) is that of
    ``motion.motion``. In a hydrostatic run the rates are those at the balanced heights, and those of z and w are 0.
    Raises ValueError if the shapes of the state, the column or the sources are not those of ``config``.
    """
    _check_shapes(state, config, column)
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
    ``dt`` times the sources; energy and momentum are not exact over a time step. Shapes are checked as in
    :func:`tendency`.

    With ``config.n_acoustic`` sound moves in sub-steps (:mod:`climt_fv.dycore.acoustic`), that many in the last
    stage, and ``returned`` takes the mean of the heat over them. Off-centring removes energy of the motion, and
    this is not returned as heat. Momentum changes more than in the explicit step, because the mass that the
    sub-steps move does not take its momentum along (docs/dycore_box.md, "What is not conserved").
    """
    _check_shapes(state, config, column)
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

    def split_rhs(stage):
        slope = slopes(stage, config, planet, column)
        rates, heat, parts = motion_and_parts(stage, slope, mass_source, config, planet, column)
        return _add(rates, held), frozen(stage, parts, heat, slope, planet)

    def fast_step(y, slow, at_stage, dtau):
        return sub_step(y, slow, at_stage, dtau, config, planet, column)

    if config.n_acoustic is None:
        new, heat = ws_rk3(state, rhs, dt)
    else:
        new, moved = ws_rk3(state, split_rhs, dt, fast_step=fast_step, n_substeps=config.n_acoustic)
        heat = moved.heat
    xp = namespace(heat)
    return _balanced(new, config, planet, column), xp.mean(xp.sum(heat, axis=0))


def _largest_share_passed(state, config, column):
    """The largest share of a layer's mass that the flux between two layers carries in a second, 1/s; the mass is the
    smaller of the two layers'. Without a ``column`` each layer's share is that of the box's mass."""
    xp = namespace(state.mass, *state.wind)
    if column is None:
        column = Column(None, xp.sum(state.mass, axis=(1, 2), keepdims=True) / xp.sum(state.mass))
    fluxes, _ = _mass_fluxes(state, 0 * state.mass, config.geometry, column)
    return xp.max(xp.abs(fluxes.down[1:-1]) / xp.minimum(state.mass[1:], state.mass[:-1]))


def max_stable_dt(state, config, planet, *, safety=0.8, column=None):
    """``safety`` times the longest stable RK3 step of ``dt`` in s: 1.73 / (2 (c + |wind|) sqrt(sum 1/dx2 + 1/dz2)).

    c is the largest sound speed, sqrt(cp / (cp - R) R T), of the layers' mixtures at the heights of ``state.z`` (which
    a hydrostatic run should have balanced), |wind| the largest magnitude among the wind components and, in a
    non-hydrostatic run, w. dz is the smallest layer depth; a hydrostatic run has no vertical term. sum 1/dx2 is a
    quarter of the largest eigenvalue of the lattice's Laplacian, which is 4/d2 on a slice, 8/d2 on squares and 9 x
    2/(3 d2) = 6/d2 on hexagons. An estimate, not a guarantee: a run's guard catches what it misses. Under JAX the
    result may be a tracer.

    With ``config.n_acoustic`` sound moves in sub-steps and the longest step is instead the one with

        1 / dt = (c + |wind|) sqrt(sum 1/dx2) / min(n_acoustic, 2.8) + max(|exchange| / mass)

    |wind| is then the largest horizontal component, without w. The depth of the layers no longer limits sound. It still
    enters the second term: exchange is the flux of mass between two layers (kg/m2/s) and mass the smaller of theirs,
    so the term is larger for thinner layers. Vertical advection stays explicit, and the flux through any one interface
    may not carry a layer's whole mass in one step. Vertical motion enters only here. The exchange needs ``column``;
    None takes each layer's share of the box's mass. Without ``n_acoustic`` ``column`` is not read.
    """
    xp = namespace(state.mass, state.entropy, *state.water, *state.wind, state.z, state.w, *planet)
    depth = state.z[:-1] - state.z[1:]
    _, T = pressure_temperature(state.mass, state.entropy, state.water, depth, planet)
    R, cp = mixture(state.mass, state.water, planet)
    sound = xp.max(xp.sqrt(cp / (cp - R) * R * T))
    split = config.n_acoustic is not None
    winds = state.wind if config.hydrostatic or split else (*state.wind, state.w)
    wind = xp.max(xp.stack([xp.max(xp.abs(u)) for u in winds]))
    # The Laplacian (divergence of gradient) multiplies a Fourier mode by per_area / distance x the sum over the
    # directions of 2 - 2 cos(phase step), at most: one direction 4; two 4 + 4; three, 120 degrees apart, 3 x 3.
    lattice = config.geometry
    largest = lattice.per_area / lattice.distance * {1: 4., 2: 8., 3: 9.}[len(lattice.shifts)]
    inverse_squares = largest / 4
    if split:
        along = (sound + wind) * xp.sqrt(inverse_squares) / min(config.n_acoustic, _SPLIT_COURANT)
        return safety / (along + _largest_share_passed(state, config, column))
    if not config.hydrostatic:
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
    if not bool(healthy) and n == 0:
        raise FloatingPointError("step 0: the initial state has a field that is not finite, or a layer without mass or "
                                 "depth (heights z must fall from the lid, level 0, to the ground): correct the state.")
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

    ``jax.vmap`` of ``run`` over states fails with a TracerBoolConversionError, because the checks before the first
    step need values. So does ``vmap`` over ``dt``, over the constants that the sound speed depends on (gas constants,
    heat capacities, ``t_ref``, ``p_ref``) and, in a hydrostatic run, over ``g0`` and ``p_top``, which the balance
    needs. ``vmap`` over :func:`step` works for all of them.

    Raises ValueError before stepping if the shapes of the state, the column or the sources are not those of
    ``config``, or if ``dt`` exceeds ``max_stable_dt(..., safety=1)`` of the initial state (with
    ``config.n_acoustic`` the limit of the sub-steps, with this ``column``), and
    FloatingPointError("step n: ...") if a check (at step 0 and at least every ``check_every`` steps) finds a field
    that is not finite or a layer without mass or depth; at step 0 it is the initial state that is at fault.
    """
    driver.check_schedule(nsteps, save_every, check_every)
    _check_shapes(state, config, column)
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_text(dt)}")
    state = _balanced(state, config, planet, column)
    limit = max_stable_dt(state, config, planet, safety=1., column=column)
    if dt > limit:
        given = "" if config.n_acoustic is None else ", column=column"
        raise ValueError(f"dt = {_text(dt)} s exceeds the stability limit max_stable_dt(state, config, planet, "
                         f"safety=1{given}) = {_text(limit)} s; use a shorter step, dt <= {_text(.8 * limit)} s")
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, column),
                      static=(config, processes), save_every=save_every, check_every=check_every, snapshot=snapshot)
