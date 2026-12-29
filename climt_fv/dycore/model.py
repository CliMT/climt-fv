"""The dycore in time: tendency, Wicker-Skamarock RK3 step, time-step limit and run loop.

In a hydrostatic run z is a diagnostic. It is balanced over the ground z[-1] before the energy's slopes and the motion
are taken: at the start of a run, at every stage and at the end of a step; w is 0.

Between the stops of the run loop (``climt_fv.driver``) the state is not checked. What conserves what is in
:mod:`climt_fv.dycore.motion` and :mod:`climt_fv.dycore.sources`: energy is exact in space, not over a time step.
"""

import numpy as np

from .. import driver
from .. import tracers as passive
from .._xp import namespace, tree_map
from ..integrate import ws_rk3
from .acoustic import Moved, frozen, sub_step
from .energy import balanced_heights, slopes
from .motion import _mass_fluxes, motion_and_parts, tracer_rates
from .sources import Forces, Sources, source_rates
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


def _split(state, config, *, positive=False):
    """(air, tracers): ``state`` without its tracers, and these as one array or ()."""
    return state._replace(tracers=()), passive.prepared(state.tracers, config.shape, positive=positive)


def _joined(air, tracers, given):
    """``air`` with ``tracers``; without any, with ``given`` itself, as a JAX scan must get back the kind it gave."""
    return air._replace(tracers=given if passive.none(given) else tracers)


def _add(rates, held):
    return rates if held is None else tree_map(lambda a, b: a + b, rates, held)


def _held(sources, air, tracers, slope, config):
    """(mass source, rates of the air or None, rates of the tracers) by ``sources``, which may be None."""
    if sources is None:
        return 0 * air.mass, None, 0 * tracers if len(tracers) else ()
    held = source_rates(sources, air._replace(tracers=tracers), slope, config)
    return sources.mass, held._replace(tracers=()), held.tracers


def tendency(state, config, planet, column, sources=None):
    """(rates, heat): the rates of change by the motion and by ``sources``, a ``DycoreState`` per second.

    ``sources`` is a :class:`climt_fv.dycore.sources.Sources` or None. ``heat`` (W/m2 per layer) is that of
    ``motion.motion``. In a hydrostatic run the rates are those at the balanced heights, and those of z and w are 0.
    Those of the tracers are not cut by ``positive=True`` in ``config.tracers``, which needs the length of a step.
    Raises ValueError if the shapes of the state, the column or the sources are not those of ``config``.
    """
    _check_shapes(state, config, column)
    air, tracers = _split(_balanced(state, config, planet, column), config)
    slope = slopes(air, config, planet, column)
    mass_source, held, brought = _held(sources, air, tracers, slope, config)
    rates, heat, parts = motion_and_parts(air, slope, mass_source, config, planet, column)
    moved = tracer_rates(tracers, air.mass, parts.fluxes.across, mass_source, brought, config, column)
    return _joined(_add(rates, held), moved, state.tracers), heat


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

    Tracers move once at the end of each stage, with the mass that the stage moved across the faces, the mean over its
    sub-steps if there are any. They change by ``dt`` times their sources. The flows of a tracer
    whose ``Transport`` has ``positive=True``, but not its sources, are cut so that no cell loses more than it held at
    the start of the step, less what sinks take; so it does not fall below 0 unless a sink takes more than there was.
    """
    return _advanced(state, config, planet, column, dt, sources, None)[:2]


def step_with_forces(state, config, planet, column, dt, forces, sources=None):
    """(state, returned, booked): :func:`step` with ``forces`` that are evaluated at every Runge-Kutta stage.

    ``forces(state) -> (Forces, booked)`` gets the state of each stage, balanced in a hydrostatic run and without its
    tracers, and gives the :class:`climt_fv.dycore.sources.Forces` that act there. ``booked`` is anything, such as the
    fluxes that belong to them; that of the last stage is returned. Raises TypeError for anything but ``Forces``. The
    step is the first state plus ``dt`` times the rates of the last stage, so ``dt`` times these fluxes is what the
    step brought.

    With ``config.n_acoustic`` strong damping, such as conduction and viscosity near their limit on ``dt``, belongs here
    and not into ``sources``: held over a step, it makes sound grow that turns by more than half a turn in the step.
    Energy, as in :func:`step`, is not exact over a time step.
    """
    return _advanced(state, config, planet, column, dt, sources, forces)


def _advanced(state, config, planet, column, dt, sources, forces):
    """``step_with_forces``; without ``forces``, which is None, ``booked`` is None."""
    _check_shapes(state, config, column)
    air, tracers = _split(_balanced(state, config, planet, column), config)
    slope = None if sources is None else slopes(air, config, planet, column)
    mass_source, held, brought = _held(sources, air, tracers, slope, config)
    still = 0. if len(tracers) else ()      # the rate of the tracers until the end of a stage
    booked = None

    def pushed(at, slope):
        """The rates by ``forces`` at the state ``at`` of a stage. The integrator asks once per stage, the last last."""
        nonlocal booked
        acting, booked = forces(at)
        if not isinstance(acting, Forces):
            raise TypeError(f"forces(state) must return (Forces, booked), got a {type(acting).__name__} first; what "
                            "brings mass, water or tracers is held over the step: give it as sources=")
        return source_rates(Sources.zero(at)._replace(**acting._asdict()), at, slope, config)

    def rhs(stage):
        at = _balanced(stage[0], config, planet, column)
        slope = slopes(at, config, planet, column)
        rates, heat, parts = motion_and_parts(at, slope, mass_source, config, planet, column)
        rates = _add(rates, held)
        if forces is not None:
            rates = _add(rates, pushed(at, slope))
        rates = rates, still
        if config.n_acoustic is None:
            return rates, Moved(parts.fluxes.across, heat)
        return rates, frozen(at, parts, heat, slope, planet)

    def fast_step(y, slow, at_stage, dtau):
        new, moved = sub_step(y[0], slow[0], at_stage, dtau, config, planet, column)
        return (new, y[1]), moved

    def move_tracers(start, stage, new, moved, length):
        room = None
        if np.any(passive.positive(config.tracers)) and len(tracers):
            room = tracers / length + namespace(brought).minimum(brought, 0)
        rates = tracer_rates(stage[1], stage[0].mass, moved.across, mass_source, brought, config, column, room)
        after = passive.each(lambda amount, rate: amount + length * rate, tracers, rates)
        return new[0], passive.mended(config.tracers, after, tracers)

    split = {} if config.n_acoustic is None else {"fast_step": fast_step, "n_substeps": config.n_acoustic}
    (air, tracers_after), moved = ws_rk3((air, tracers), rhs, dt, after_stage=move_tracers, **split)
    xp = namespace(moved.heat)
    return (_joined(_balanced(air, config, planet, column), tracers_after, state.tracers),
            xp.mean(xp.sum(moved.heat, axis=0)), booked)


def _largest_share_passed(state, config, column):
    """The largest share of a layer's mass that the flux between two layers carries in a second, 1/s; the mass is the
    smaller of the two layers'. Without a ``column`` each layer's share is that of the box's mass."""
    xp = namespace(state.mass, *state.wind)
    if column is None:
        column = Column(None, xp.sum(state.mass, axis=(1, 2), keepdims=True) / xp.sum(state.mass))
    xp = namespace(state.mass, *state.wind, column.shares)
    fluxes, _ = _mass_fluxes(state, 0 * state.mass, config.geometry, column)
    return xp.max(xp.abs(fluxes.down[1:-1]) / xp.minimum(state.mass[1:], state.mass[:-1]))


def max_stable_dt(state, config, planet, *, safety=0.8, column=None):
    """``safety`` times the longest stable RK3 step of ``dt`` in s: 1.73 / (2 (c + |wind|) sqrt(sum 1/dx2 + 1/dz2)),
    and in a hydrostatic run 1 / dt = 2 (c + |wind|) sqrt(sum 1/dx2) / 1.73 + max(|exchange| / mass).

    c is the largest sound speed, sqrt(cp / (cp - R) R T), of the layers' mixtures at the heights of ``state.z`` (which
    a hydrostatic run should have balanced), |wind| the largest magnitude among the wind components and, in a
    non-hydrostatic run, w. dz is the smallest layer depth; a hydrostatic run has no vertical sound. sum 1/dx2 is a
    quarter of the largest eigenvalue of the lattice's Laplacian, which is 4/d2 on a slice, 8/d2 on squares and 9 x
    2/(3 d2) = 6/d2 on hexagons. An estimate, not a guarantee: a run's guard catches what it misses. Under JAX the
    result may be a tracer.

    With ``config.n_acoustic`` sound moves in sub-steps and the longest step is instead the one with

        1 / dt = (c + |wind|) sqrt(sum 1/dx2) / min(n, 2.8) + max(|exchange| / mass),
        n = n_acoustic / sqrt(1 + 2 sound_damping).

    |wind| is then the largest horizontal component, without w. The depth of the layers no longer limits sound. n is
    there because the damping of sound makes the longest stable sub-step shorter: it counts with 2 sub-steps, or with 4
    and a damping above 0.52.

    exchange is the flux of mass between two layers (kg/m2/s) and mass the smaller of theirs, so the term is larger for
    thinner layers. Vertical advection is explicit, and the flux through any one interface may not carry a layer's
    whole mass in one step. In a hydrostatic run and with ``n_acoustic`` vertical motion enters only here. The exchange
    needs ``column``; None takes each layer's share of the box's mass. The explicit step without hydrostatic balance
    does not read ``column``.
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
        sub_steps = config.n_acoustic / (1 + 2 * config.sound_damping)**.5
        along = (sound + wind) * xp.sqrt(inverse_squares) / min(sub_steps, _SPLIT_COURANT)
        return safety / (along + _largest_share_passed(state, config, column))
    if config.hydrostatic:
        along = 2 * (sound + wind) * xp.sqrt(inverse_squares) / _RK3_IMAGINARY
        return safety / (along + _largest_share_passed(state, config, column))
    inverse_squares = inverse_squares + 1 / xp.min(depth)**2
    return safety * _RK3_IMAGINARY / (2 * (sound + wind) * xp.sqrt(inverse_squares))


def _step(state, t, dt, traced, static):
    """``step`` with the processes' sources at time ``t``, as ``climt_fv.driver.run`` calls it."""
    planet, column = traced
    config, processes = static
    sources = None if processes is None else processes(state, t, config, planet, column)
    return step(state, config, planet, column, dt, sources)


def _health(xp, state):
    """One number, since one per field can break ``jax.vmap`` (see ``driver.run``): 0 if all fields are finite and every
    layer has mass and depth, 1 if only a tracer is not finite, else 2."""
    healthy = xp.all(state.mass > 0) & xp.all(state.z[:-1] - state.z[1:] > 0)
    for field in (*state.wind, state.mass, state.entropy, *state.water, state.z, state.w):
        healthy = healthy & xp.all(xp.isfinite(field))
    return (xp.where(healthy, xp.where(passive.finite(state.tracers), 0, 1), 2),)


def _guard(n, dt, wrong):
    wrong = int(wrong)
    if wrong == 1 and n == 0:
        raise FloatingPointError("step 0: a tracer of the initial state is not finite: correct state.tracers.")
    if wrong == 1:
        raise FloatingPointError(f"step {n}: a tracer is no longer finite (t = {n * dt:.6g} s), while the air is: look "
                                 "at what the processes put into Sources.tracers.")
    if wrong and n == 0:
        raise FloatingPointError("step 0: the initial state has a field that is not finite, or a layer without mass or "
                                 "depth (heights z must fall from the lid, level 0, to the ground): correct the state.")
    if wrong:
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
    ``config``, if a tracer with ``positive=True`` is negative somewhere, if the column's shares do not sum to
    1, or if ``dt`` exceeds ``max_stable_dt(..., safety=1)`` of the initial state with this ``column``, and
    FloatingPointError("step n: ...") if a check (at step 0 and at least every ``check_every`` steps) finds a field
    that is not finite or a layer without mass or depth; at step 0 it is the initial state that is at fault.
    """
    driver.check_schedule(nsteps, save_every, check_every)
    _check_shapes(state, config, column)
    if not dt > 0:
        raise ValueError(f"dt must be > 0, got {_text(dt)}")
    air, tracers = _split(state, config, positive=passive.positive(config.tracers))
    state = _balanced(air._replace(tracers=tracers), config, planet, column)
    wrong, = _health(namespace(state.mass, state.z, state.entropy, *state.wind), state)
    if wrong != 0:          # before the limit on dt, which a wind that is not finite would make 0
        _guard(0, dt, wrong)
    whole = column.shares.sum()
    if not abs(whole - 1) < 1e-6:
        raise ValueError(f"the column's shares must sum to 1, got {_text(whole)}: divide them by their sum")
    limit = max_stable_dt(state, config, planet, safety=1., column=column)
    if dt > limit:
        given = ", column=column" if config.hydrostatic or config.n_acoustic is not None else ""
        raise ValueError(f"dt = {_text(dt)} s exceeds the stability limit max_stable_dt(state, config, planet, "
                         f"safety=1{given}) = {_text(limit)} s; use a shorter step, dt <= {_text(.8 * limit)} s")
    return driver.run(_step, state, dt, nsteps, health=_health, guard=_guard, traced=(planet, column),
                      static=(config, processes), save_every=save_every, check_every=check_every, snapshot=snapshot)
