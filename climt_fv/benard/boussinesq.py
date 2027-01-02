"""The equations of the Boussinesq box: one tendency with every term of its energy, heat and water budgets, its time
step and its run.

Lengths are in units of the depth, times in free-fall times and b in units of the temperature difference between the
plates, so that nu = sqrt(Pr/Ra) and kappa = 1/sqrt(Ra Pr). With delta = 0 if hydrostatic and 1 if not:

    delta Dw/Dt = -dp/dz + b + nu lap(w)     D(u, v)/Dt = -grad p + nu lap(u, v)     div(u, v, w) = 0
    Db/Dt = gamma C + kappa lap(b)           Dq/Dt = -C + kappa lap(q)
    C = max(q - q_s, 0)/tau                  q_s = exp(alpha (b - beta z))

q and C are there if ``config.moist``: the Rainy-Benard model of Vallis, Parker and Tobias (2019,
doi:10.1017/jfm.2018.954). The vapour q is dilute: it has no weight and no heat capacity, so it acts on the flow only
through the heat its condensation releases. What condenses leaves at once as rain.

Any number of passive tracers c, which act on nothing and do not pass through the plates:

    Dc/Dt = kappa lap(c)
"""

import functools
import math
import operator
from typing import Any, NamedTuple

import numpy as np

from climt_fv import driver, tracers
from climt_fv._xp import namespace
from climt_fv.benard.pressure import project
from climt_fv.flux import flux_divergence
from climt_fv.grids import CartesianGrid
from climt_fv.integrate import ws_rk3
from climt_fv.positivity import renormalise_outflow
from climt_fv.transport import face_value

_AXES = (-3, -2, -1)  # z, y, x
_PERIODIC = (False, True, True)

# The limits of ws_rk3 on a linear problem, where a step multiplies a mode of rate lambda by 1 + z + z²/2 + z³/6 with
# z = lambda dt, which must not exceed 1 in size.
# For the sum over the axes of speed * dt / spacing. A margin, not a derived limit: in one dimension, with all the
# eigenvalues of each scheme, ws_rk3 is stable up to 1.63 for "upwind3", 1.43 for "upwind5" (and "weno5z" in smooth
# flow) and 1.73 for "centred2", but only 1.26 for "upwind1" and "centred4". The largest eigenvalue alone would allow
# 1.68 for "upwind3" and 1.49 for "upwind5": others leave the stable region first.
_COURANT_LIMIT = 1.4
# Of the schemes that are stable up to less than that.
# "stable2" is "upwind1" where its jump is clipped to the plain one.
_SHORTER = {"upwind1": 1.25, "centred4": 1.26, "centred6": 1.09, "stable2": 1.25}
# For dt times the largest rate of decay: on the negative real axis the factor is -1 at z = -2.51.
_DECAY_LIMIT = 2.5


class BoussinesqParams(NamedTuple):
    """Physical parameters: numbers that may be traced under ``jax.jit``.

    ``ra`` and ``pr`` are the Rayleigh and Prandtl numbers; ``b_lower``, ``b_upper``, ``q_lower`` and ``q_upper`` the
    values on the plates. Of a moist configuration, ``gamma`` is the warming per unit of rain, ``alpha`` and ``beta``
    set ``saturation``, and ``tau`` is the time condensation takes. ``exchange`` is the transfer velocity of the bulk
    formula at the lower plate, in units of the free-fall speed; its default of 0 lets nothing through."""

    ra: Any
    pr: Any = 1.0
    b_lower: Any = 0.5
    b_upper: Any = -0.5
    q_lower: Any = 0.0
    q_upper: Any = 0.0
    gamma: Any = 0.0
    alpha: Any = 0.0
    beta: Any = 0.0
    tau: Any = 0.05
    exchange: Any = 0.0


class BoussinesqLedger(NamedTuple):
    """Terms of the budgets: time integrals in a state, present values in a tendency.

    ``heat_lower``, ``heat_upper``, ``vapour_lower`` and ``vapour_upper`` are fluxes through the plates per unit of
    their area, positive upward. The others are means over the box: ``rain``; the ``work`` of buoyancy; the kinetic
    energy taken by ``friction`` and by the face values of the winds, ``scheme_loss``, which can have either sign; and
    ``potential_source``, the change of the potential energy by everything but advection, the heat of the rain and the
    fluxes through the plates included, -mean(z (db/dt)_other)."""

    heat_lower: Any
    heat_upper: Any
    vapour_lower: Any
    vapour_upper: Any
    rain: Any
    work: Any
    friction: Any
    scheme_loss: Any
    potential_source: Any


class BoussinesqState(NamedTuple):
    """The fields and the ledger. ``u``, ``v``, ``b`` and ``q`` have the shape (nz, ny, nx); ``w`` has nz + 1 levels and
    is 0 on the first and the last, the plates. The wind is free of divergence. ``tracers`` holds the concentrations of
    any number n of passive tracers, (n, nz, ny, nx); ``()`` is none."""

    u: Any
    v: Any
    w: Any
    b: Any
    q: Any
    ledger: BoussinesqLedger
    tracers: Any = ()


def _diffusivities(params):
    """(nu, kappa)."""
    return (params.pr / params.ra)**0.5, (params.ra * params.pr)**-0.5


def _box_mean(xp, a, config):
    """Sum over the box over the number of cells: for ``w``, whose plates hold 0, a level stands for one cell depth."""
    nz, ny, nx = config.shape
    return xp.sum(a, axis=_AXES) / (nz * ny * nx)


def _heights(config):
    """Heights of the centres, shape (nz, 1, 1)."""
    return ((np.arange(config.shape[0]) + 0.5) * config.spacing[0])[:, None, None]


def kinetic_energy(state, config):
    """Box mean of (u² + v² + w²)/2, without w² in the hydrostatic model."""
    xp = namespace(*state[:3])
    winds = state[:2] if config.hydrostatic else state[:3]
    return 0.5 * sum(_box_mean(xp, a**2, config) for a in winds)


def potential_energy(state, config):
    """Box mean of -b z, z from the lower plate."""
    return -_box_mean(namespace(state.b), state.b * _heights(config), config)


def saturation(b, config, params):
    """The vapour that air of buoyancy ``b`` can hold, exp(alpha (b - beta z)), at the centres of the cells."""
    xp = namespace(b, params.alpha, params.beta)
    return xp.exp(params.alpha * (b - params.beta * _heights(config)))


def _between(c, axis):
    """Means of neighbours along a periodic axis: entry k lies between entries k - 1 and k of ``c``."""
    # Not cgrid.to_faces, which needs a CGridMetrics that this box does not build.
    xp = namespace(c)
    return 0.5 * (xp.roll(c, 1, axis) + c)


def _between_levels(c):
    """The same in z, with one level more than ``c`` and 0 at both ends."""
    xp = namespace(c)
    end = xp.zeros_like(c[..., :1, :, :])
    return xp.concatenate([end, 0.5 * (c[..., :-1, :, :] + c[..., 1:, :, :]), end], axis=-3)


def _outflow(fluxes, grid):
    """Divergence of the fluxes along z, y and x."""
    return sum(flux_divergence(flux, axis=axis, periodic=grid.is_periodic(axis)) / d
               for flux, axis, d in zip(fluxes, _AXES, grid.spacing))


def _advective_fluxes(c, winds, grid, transport, extrapolate=False):
    """(fluxes of ``c``, carried as ``transport`` says, along z, y and x, its face values in z); ``winds`` are those
    along z, y and x on the faces."""
    walls = "extrapolate" if extrapolate else "lower_order"
    values = [face_value(c, wind, grid, axis=axis, scheme=transport.scheme, limiter=transport.limiter, walls=walls)
              for wind, axis in zip(winds, _AXES)]
    return [wind * value for wind, value in zip(winds, values)], values[0]


def _advection(c, winds, grid, *how, **options):
    """(tendency of ``c`` in flux form, its face values in z), with the arguments of ``_advective_fluxes``."""
    fluxes, on_levels = _advective_fluxes(c, winds, grid, *how, **options)
    return -_outflow(fluxes, grid), on_levels


def _downgradient(c, grid, lower=None, upper=None, transfer=None):
    """Minus the gradient of ``c`` along z, y and x on the faces, second order.

    ``lower`` and ``upper`` are the values on the plates, half a cell away from the first and last level; None lets no
    flux through. ``transfer`` replaces the 2/dz by which the difference between the lower plate and the first level is
    multiplied: with a velocity over the diffusivity, the lower flux is that of a bulk formula."""
    xp = namespace(c)
    dz, dy, dx = grid.spacing
    first, last = c[..., :1, :, :], c[..., -1:, :, :]
    if lower is None:
        bottom = xp.zeros_like(first)
    else:
        bottom = (lower - first) / (0.5 * dz) if transfer is None else transfer * (lower - first)
    top = xp.zeros_like(last) if upper is None else (last - upper) / (0.5 * dz)
    flux_z = xp.concatenate([bottom, (c[..., :-1, :, :] - c[..., 1:, :, :]) / dz, top], axis=-3)
    return flux_z, (xp.roll(c, 1, -2) - c) / dy, (xp.roll(c, 1, -1) - c) / dx


def _diffusion(c, grid, *plates):
    """(Laplacian of ``c``, -dc/dz on the faces in z), with the arguments of ``_downgradient``."""
    fluxes = _downgradient(c, grid, *plates)
    return -_outflow(fluxes, grid), fluxes[0]


def _tracer_fluxes(state, cells, config, kappa):
    """The fluxes of the tracers along z, y and x, by the wind and by diffusion; ``()`` if there are none."""
    tracers.choices(config.tracers, len(state.tracers))     # for its message
    if tracers.none(state.tracers):
        return ()
    winds = state.w, state.v, state.u
    carried = tracers.by_choice(lambda how, c: tuple(_advective_fluxes(c, winds, cells, how)[0]),
                                config.tracers, state.tracers)
    return tuple(a + kappa * d for a, d in zip(carried, _downgradient(state.tracers, cells)))


def _cut(amounts, fluxes, cells, dt):
    """The tracers after ``dt`` if no cell gives away more than it held at the start."""
    # a hair less than all of it, so that rounding does not leave less than nothing
    per_depth = [flux / d for flux, d in zip(fluxes, cells.spacing)]
    kept = renormalise_outflow((1 - 1e-14) * amounts, per_depth, dt, axes=_AXES, periodic=_PERIODIC)
    return amounts - dt * sum(flux_divergence(f, axis=axis, periodic=p) for f, axis, p in zip(kept, _AXES, _PERIODIC))


def _hydrostatic_force(b_face, config):
    """-dp/dx and -dp/dy on the faces of u and v, with dp/dz = ``b_face`` summed upward from the lowest level."""
    xp = namespace(b_face)
    dz, dy, dx = config.spacing
    p = dz * xp.cumsum(b_face[..., :-1, :, :], axis=-3)  # b_face is 0 on the plate, so p is 0 at the lowest level
    return (xp.roll(p, 1, -1) - p) / dx, (xp.roll(p, 1, -2) - p) / dy


def _cells(config):
    """The grid of the cells of b, q and the tracers."""
    return CartesianGrid(config.shape, config.spacing, _PERIODIC)


def tendency(state, config, params):
    """Time derivative of ``state``, as a ``BoussinesqState`` with the present values of the budget terms in ``ledger``.
    The divergence is already removed from it; the wind of ``state`` must have none.

    Winds and scalars are advected in flux form with the face values that ``config.momentum``, ``config.b``,
    ``config.q`` and ``config.tracers`` choose. The buoyancy force on w (or
    dp/dz, if hydrostatic) is the face value of b that the vertical flux of b carries. With ``config.moist``, vapour
    above ``saturation`` rains out within ``params.tau`` and warms the air by ``params.gamma`` times its amount; q is
    dilute, without weight or heat capacity. With ``config.lower = "bulk"`` the fluxes of b and q through the lower
    plate are ``params.exchange`` times the plate value less that of the lowest level. The upper plate always conducts.

    For every scheme, to round-off:

    - the mean of b changes by ``heat_lower - heat_upper + gamma rain``;
    - the mean of q changes by ``vapour_lower - vapour_upper - rain``, so that of b + gamma q through the plates only;
    - ``potential_energy`` changes by ``potential_source - work``;
    - ``kinetic_energy`` changes by ``work - friction - scheme_loss``.

    Not conserved: what ``friction`` and ``scheme_loss`` take out is gone, it does not warm the fluid. ``scheme_loss``
    is 0 for "centred2"; the other schemes take out kinetic energy or, in smooth flow, may add some. The variance of b
    that the face values remove or add is not recorded. These are statements about the time derivative: a time step
    adds its own error to the energies.

    The face value of an upwind scheme jumps where w changes sign, and the buoyancy force with it, by an amount that
    shrinks with dz but not with w. So does that of a centred scheme with the limiter "monotone", which makes b uniform
    in the cells next to the plates. With such faces a disturbance below the onset of convection need not die out: a
    weak flow can remain. ``config.extrapolate = ("b",)`` removes that jump where b is a straight line in z, for all but
    "upwind1". Compare with linear theory on faces of that kind, or on centred ones without a limiter.

    Nothing keeps q from falling below 0: a limiter bounds its face values only. The rates of the tracers are those
    without the cut of ``positive=True`` in ``config.tracers``, which needs the length of a step.

    Without ``config.moist``, q stays as it is, and rain and the vapour fluxes are 0."""
    return _tendency(state, config, params)[0]


def _tendency(state, config, params):
    """(``tendency``, the fluxes of the tracers along z, y and x)."""
    u, v, w, b, q = state[:5]
    xp = namespace(u, v, w, b, q, *params)
    nz, ny, nx = config.shape
    cells = _cells(config)
    nu, kappa = _diffusivities(params)

    transfer = params.exchange / kappa if config.lower == "bulk" else None
    b_advected, b_face = _advection(b, (w, v, u), cells, config.b, "b" in config.extrapolate)
    b_diffused, heat = _diffusion(b, cells, params.b_lower, params.b_upper, transfer)
    b_source, heat = kappa * b_diffused, kappa * heat            # b_source: all but advection
    if config.moist:
        q_advected = _advection(q, (w, v, u), cells, config.q, "q" in config.extrapolate)[0]
        q_diffused, vapour = _diffusion(q, cells, params.q_lower, params.q_upper, transfer)
        rain = xp.maximum(q - saturation(b, config, params), 0.0) / params.tau
        b_source = b_source + params.gamma * rain
        q_rate, vapour = q_advected + kappa * q_diffused - rain, kappa * vapour
    else:
        q_rate, rain, vapour = xp.zeros_like(q), xp.zeros_like(q), xp.zeros_like(heat)

    # Each wind component is advected on its own cells, by the winds averaged to their faces. Averaged fluxes have no
    # divergence either, which is why centred faces lose no energy.
    plates = [None if free else 0.0 for free in config.slip]
    wind_walls = "winds" in config.extrapolate
    advected, diffused = [], []
    for c, axis in ((u, -1), (v, -2)):
        winds = [_between(wind, axis) for wind in (w, v, u)]
        advected.append(_advection(c, winds, cells, config.momentum, extrapolate=wind_walls)[0])
        diffused.append(nu * _diffusion(c, cells, *plates)[0])
    if config.hydrostatic:
        force = _hydrostatic_force(b_face, config)
    else:
        # The cells of w are centred on the levels. Those on the plates only supply w = 0 to their neighbours.
        levels = CartesianGrid((nz + 1, ny, nx), config.spacing, _PERIODIC)
        winds = [_between_levels(wind) for wind in (w, v, u)]
        advected.append(_advection(w, winds, levels, config.momentum, extrapolate=wind_walls)[0])
        diffused.append(nu * _diffusion(w, levels)[0])
        force = (0.0, 0.0, b_face)
    rates = [a + d + f for a, d, f in zip(advected, diffused, force)]
    if config.hydrostatic:
        w_rate = xp.zeros_like(w)  # not used by project, which gets w from continuity
    else:
        plate = xp.zeros_like(w[..., :1, :, :])
        w_rate = xp.concatenate([plate, rates[2][..., 1:-1, :, :], plate], axis=-3)

    def power(terms):
        """Kinetic energy that ``terms`` of the wind's tendency supply; in the hydrostatic model there is none for w."""
        return sum(_box_mean(xp, wind * term, config) for wind, term in zip((u, v, w), terms))

    def through_plates(flux):
        """Means of a flux in z over the lower and the upper plate."""
        return xp.mean(flux[..., 0, :, :], axis=(-2, -1)), xp.mean(flux[..., -1, :, :], axis=(-2, -1))

    ledger = BoussinesqLedger(
        *through_plates(heat), *through_plates(vapour), rain=_box_mean(xp, rain, config),
        work=_box_mean(xp, w * b_face, config), friction=-power(diffused), scheme_loss=-power(advected),
        potential_source=-_box_mean(xp, _heights(config) * b_source, config))
    fluxes = _tracer_fluxes(state, cells, config, kappa)
    tracer_rates = -_outflow(fluxes, cells) if fluxes else state.tracers
    return BoussinesqState(*project(rates[0], rates[1], w_rate, config), b_advected + b_source, q_rate, ledger,
                           tracer_rates), fluxes


def step(state, config, params, dt):
    """``state`` after one step ``dt`` of ``ws_rk3``, the ledger included.

    The means of b and q change by exactly the plate fluxes and the rain that the ledger gains, and the wind stays free
    of divergence. The energies change by what the ledger gains plus an error of the time step, which ``budget``
    reports. The means of the tracers stay. What a cell loses over the step of a tracer whose
    ``Transport`` has ``positive=True`` is cut to what it held, so that the tracer does not fall below 0 (Skamarock
    2006)."""
    new, fluxes = ws_rk3(state, lambda stage: _tendency(stage, config, params), dt)
    if fluxes:
        def cut(how, end, start, *fluxes):
            return _cut(start, fluxes, _cells(config), dt) if how.positive else end

        new = new._replace(tracers=tracers.by_choice(cut, config.tracers, new.tracers, state.tracers, *fluxes))
    return new


def _check(config, params):
    """Raise ValueError naming the first parameter in use that is out of its range. Under ``jax.jit`` a parameter has no
    value to compare, and is let through."""
    positive, not_negative = ["ra", "pr"], []
    if config.moist:
        positive.append("tau")
        not_negative += ["alpha", "gamma"]
    if config.moist or config.lower == "bulk":
        not_negative.append("exchange")
    for name in positive + not_negative:
        value = getattr(params, name)
        try:
            valid = bool(value > 0 if name in positive else value >= 0)
            infinite = bool(value == math.inf) and name != "tau"  # without end, condensation is only absent
        except TypeError:
            continue
        if infinite or not valid:
            least = f"{'>' if name in positive else '>='} 0"
            raise ValueError(f"{name} must be {'finite and ' if infinite else ''}{least}, got {_number(value)}")


def _step_limits(config, params, speed=1.0):
    """The limits of ``max_stable_dt``, keyed by what sets them."""
    # Nothing varies along a periodic axis with one cell; a single level still exchanges heat with the plates.
    inverse = [1 / d for d, n, axis in zip(config.spacing, config.shape, _AXES) if n > 1 or axis == -3]
    xp = namespace(speed, *params)
    used = [config.b, config.momentum, *tracers.kinds(config.tracers)] + [config.q] * bool(config.moist)
    courant = min(_SHORTER.get(how.scheme, _COURANT_LIMIT) for how in used)
    limits = {"advection": courant / (speed * sum(inverse))}
    # The second difference decays a mode at up to 4 times the diffusivity times the sum of 1/spacing².
    diffusion = 4 * xp.maximum(*_diffusivities(params)) * sum(i**2 for i in inverse)
    if config.moist:
        q = xp.maximum(xp.maximum(params.q_lower, params.q_upper), 0.)
        condensation = (1 + params.alpha * params.gamma * q) / params.tau
        limits["diffusion and condensation, the latter at the rate (1 + alpha gamma q)/tau"] = (
            _DECAY_LIMIT / (diffusion + condensation))
    else:
        limits["diffusion"] = _DECAY_LIMIT / diffusion
    return limits


def max_stable_dt(config, params, speed=1.0, safety=0.8):
    """``safety`` times the smaller of two limits on the time step: advection by winds of at most ``speed`` along each
    axis, 1.4/(speed (1/dx + 1/dy + 1/dz)), with 1.25 for "upwind1" and "stable2", 1.26 for "centred4" and 1.09 for
    "centred6", the smallest one of the schemes of b, momentum, the tracers and, if ``config.moist``, q; and the
    processes that only damp, 2.5 over the sum of their rates, which in dry air is that of diffusion,
    4 max(nu, kappa) (1/dx² + 1/dy² + 1/dz²), and, if ``config.moist``, that plus the rate of condensation,
    (1 + alpha gamma max(q_lower, q_upper))/tau. A horizontal axis with one cell drops out.

    Condensation: rain lowers q and, by warming the air, raises saturation q_s, so the excess q - q_s decays at the rate
    (1 + alpha gamma q_s)/tau. Where it rains q_s < q, and transport and diffusion keep q at or below the larger of its
    plate values. That fails for a start with q above both of them and where a scheme without a limiter overshoots.
    Diffusion damps the excess too, so their rates add. Above the limit q jumps across saturation at every step; it
    stays bounded and the budgets close, so nothing else reports it.

    A heuristic, not a guarantee: winds can exceed the free-fall speed of 1, in the hydrostatic model without bound;
    and advection and the damping processes are limited each by itself. The bulk formula has no limit here: it matters
    for ``exchange`` above 1 only.

    Raises ValueError unless ``ra`` and ``pr`` are > 0 and, if ``config.moist``, ``tau`` > 0 and ``alpha``, ``gamma``
    and ``exchange`` >= 0; with ``config.lower = "bulk"``, ``exchange`` >= 0 in dry air too. All of them must be finite
    but ``tau``: if it is infinite, it never rains."""
    _check(config, params)
    limits = list(_step_limits(config, params, speed).values())
    return safety * functools.reduce(namespace(*limits).minimum, limits)


def _run_step(state, t, dt, traced, static):
    """``step`` in the form ``climt_fv.driver.run`` calls it."""
    return step(state, *static, traced, dt), ()


def _health(xp, state):
    """(whether every field but the tracers is finite, the largest |w|/dz, whether the tracers are finite)."""
    finite = functools.reduce(operator.and_, [xp.all(xp.isfinite(a)) for a in state[:5]])
    speed_over_dz = xp.max(abs(state.w)) * (state.w.shape[-3] - 1)  # the depth is 1
    return finite, speed_over_dz, finite if tracers.none(state.tracers) else tracers.finite(state.tracers)


def _number(x, digits=4):
    """``x`` to ``digits`` digits; "(traced)" for a tracer of jax.grad, which can be compared but not converted."""
    try:
        return f"{float(x):.{digits}g}"
    except TypeError:
        return "(traced)"


def _guard(n, dt, finite, speed_over_dz, tracers_finite):
    """Raise FloatingPointError naming step ``n`` unless the fields are finite and w is slow enough for ``dt``."""
    if not bool(finite):
        if n == 0:
            raise FloatingPointError("step 0: the initial state is not finite: u, v, w, b or q holds NaN or inf; "
                                     "check the state passed to run")
        what = "u, v, w, b or q is no longer finite (NaN or inf)"
    elif bool(speed_over_dz * dt > _COURANT_LIMIT):
        what = f"the largest |w| dt/dz is {_number(speed_over_dz * dt, 3)}, above the stability limit {_COURANT_LIMIT}"
    elif not bool(tracers_finite):
        raise FloatingPointError(f"step {n}: a value of the tracers is not finite (t = {_number(n * dt, 6)}), but the "
                                 "other fields are; check the tracers of the initial state")
    else:
        return
    raise FloatingPointError(f"step {n}: {what} (t = {_number(n * dt, 6)}); reduce dt, now {_number(dt, 3)}. "
                             "max_stable_dt takes the largest speed of the run as its argument speed.")


def run(state, config, params, dt, nsteps, *, save_every=None, check_every=200):
    """``nsteps`` steps of ``dt`` from ``state``, as a ``climt_fv.driver.RunResult``: ``state``, the final one, and
    ``snapshots``, the states after every ``save_every`` steps, stacked. ``flux`` is empty.

    The winds of ``state`` must have no divergence. ``project`` removes it; if some is left, no error is raised, and
    it shows in the ``unexplained_energy`` of ``budget``.

    The tracers of ``state`` are first made one float64 array (n, nz, ny, nx).

    A state of NumPy arrays runs on NumPy, one of JAX arrays in compiled chunks. ``config`` is compiled in; runs that
    differ only in ``params`` or ``dt`` share the compiled code. ``params`` must hold concrete numbers: ``jax.grad``
    with respect to them works, ``jax.vmap`` and ``jax.jit`` do not.

    Raises ValueError if a parameter is out of the range that ``max_stable_dt`` gives, or unless 0 < ``dt`` <=
    ``max_stable_dt(config, params, safety=1.0)``, naming the limits that ``dt`` exceeds; and FloatingPointError if at a
    check, at step 0 and at least every ``check_every`` steps, a field is not finite or |w| dt/dz exceeds 1.4."""
    limit = max_stable_dt(config, params, safety=1.0)
    if not 0 < dt <= limit:
        exceeded = "".join(f", above the limit of {name} = {_number(value)}"
                           for name, value in _step_limits(config, params).items() if dt > value)
        raise ValueError(f"dt must be > 0 and at most max_stable_dt(config, params, safety=1.0) = "
                         f"{_number(limit)}, got dt = {_number(dt)}{exceeded}; use max_stable_dt(config, params) = "
                         f"{_number(max_stable_dt(config, params))}")
    state = state._replace(
        tracers=tracers.prepared(state.tracers, config.shape, positive=tracers.positive(config.tracers)))
    return driver.run(_run_step, state, dt, nsteps, health=_health, guard=_guard, traced=params, static=(config,),
                      save_every=save_every, check_every=check_every)


def budget(before, after, config, params, time):
    """The budgets between two states of a run, ``time`` apart, from their fields and the difference of their ledgers.

    ``unexplained_heat`` is the change of the mean of b that neither passed through the plates nor came from rain, and,
    if ``config.moist``, ``unexplained_water`` that of q that neither passed through the plates nor left as rain: both
    round-off.
    ``unexplained_energy`` is the change of the kinetic and potential energy that friction, the scheme and the
    potential source do not explain: the error of the time step, of second order in it. With upwind faces in rainy
    air it was measured to fall more slowly, by 2.2 to 3.9 times at half the step. That the face value of b, which jumps
    where w changes sign, causes this is a conjecture (docs/benard_hierarchy.md, section 2).

    The others are mean Nusselt numbers. ``nusselt_lower`` and ``nusselt_upper`` are the fluxes through the plates over
    the flux conducted between them. In dry air these are the fluxes of b, over kappa (b_lower - b_upper). In moist air
    they are those of m = b + gamma q, over kappa (m_lower - m_upper), because rain exchanges b for q but leaves m: at
    rest m is conducted along a straight line, rain or not. Between two conducting plates both are then 1. With
    ``config.lower = "bulk"`` the drop across the lower plate takes up part of m_lower - m_upper, and both are
    1/(kappa/exchange + 1 - dz/2) at rest. They are of no use where m_lower - m_upper is near 0. A negative one means
    that the flux runs against the one that would be conducted from m_lower to m_upper: at rest it is positive
    whichever way m slopes.

    For dry air there are also ``nusselt_work``, 1 + work/(kappa (b_lower - b_upper)), from the work of buoyancy, and
    ``nusselt_friction``, the same with friction. In a steady flow between two conducting plates (``config.lower`` is
    "plate") the first three are equal, and the last is smaller by what the scheme takes out, scheme_loss/(kappa
    (b_lower - b_upper))."""
    gained = BoussinesqLedger(*(b - a for a, b in zip(before.ledger, after.ledger)))
    energy = (kinetic_energy(after, config) - kinetic_energy(before, config)
              + potential_energy(after, config) - potential_energy(before, config))
    heat = _box_mean(namespace(before.b, after.b), after.b - before.b, config)
    terms = {
        "unexplained_energy": energy + gained.friction + gained.scheme_loss - gained.potential_source,
        "unexplained_heat": heat - (gained.heat_lower - gained.heat_upper + params.gamma * gained.rain),
    }
    difference, lower, upper = params.b_lower - params.b_upper, gained.heat_lower, gained.heat_upper
    if config.moist:
        water = _box_mean(namespace(before.q, after.q), after.q - before.q, config)
        terms["unexplained_water"] = water - (gained.vapour_lower - gained.vapour_upper - gained.rain)
        difference = difference + params.gamma * (params.q_lower - params.q_upper)
        lower, upper = lower + params.gamma * gained.vapour_lower, upper + params.gamma * gained.vapour_upper
    conducted = _diffusivities(params)[1] * difference * time
    terms.update(nusselt_lower=lower / conducted, nusselt_upper=upper / conducted)
    if not config.moist:
        terms.update(nusselt_work=1 + gained.work / conducted, nusselt_friction=1 + gained.friction / conducted)
    return terms
