"""The equations of the Boussinesq box: one tendency with every term of its energy and heat budgets, its time step and
its run.

Lengths are in units of the depth, times in free-fall times and b in units of the temperature difference between the
plates, so that nu = sqrt(Pr/Ra) and kappa = 1/sqrt(Ra Pr). With delta = 0 if hydrostatic and 1 if not:

    delta Dw/Dt = -dp/dz + b + nu lap(w)     D(u, v)/Dt = -grad p + nu lap(u, v)     div(u, v, w) = 0
    Db/Dt = kappa lap(b)
"""

import functools
import operator
from typing import Any, NamedTuple

import numpy as np

from climt_fv import driver
from climt_fv._xp import namespace
from climt_fv.benard.pressure import project
from climt_fv.flux import flux_divergence
from climt_fv.grids import CartesianGrid
from climt_fv.integrate import ws_rk3
from climt_fv.transport import face_value

_AXES = (-3, -2, -1)  # z, y, x
_COURANT_LIMIT = 1.4  # of ws_rk3 with the upwind schemes, for the sum over the axes of speed * dt / spacing


class BoussinesqParams(NamedTuple):
    """Physical parameters: numbers that may be traced under ``jax.jit``.

    ``ra`` and ``pr`` are the Rayleigh and Prandtl numbers; ``b_lower``, ``b_upper``, ``q_lower`` and ``q_upper`` the
    values on the plates. The rest belongs to the vapour and to the bulk formula, which are not implemented yet:
    ``gamma`` is the warming per unit of rain, ``alpha`` and ``beta`` set saturation, exp(alpha (b - beta z)), ``tau``
    is the time condensation takes and ``exchange`` the transfer velocity at the lower plate."""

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
    ``potential_source``, the change of the potential energy by everything but advection, -mean(z (db/dt)_other)."""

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
    is 0 on the first and the last, the plates. The wind is free of divergence."""

    u: Any
    v: Any
    w: Any
    b: Any
    q: Any
    ledger: BoussinesqLedger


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


def _between(c, axis):
    """Means of neighbours along a periodic axis: entry k lies between entries k - 1 and k of ``c``."""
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


def _advection(c, winds, grid, scheme, limiter=None):
    """(tendency of ``c`` in flux form, its face values in z); ``winds`` are those along z, y and x on the faces."""
    values = [face_value(c, wind, grid, axis=axis, scheme=scheme, limiter=limiter) for wind, axis in zip(winds, _AXES)]
    return -_outflow([wind * value for wind, value in zip(winds, values)], grid), values[0]


def _diffusion(c, grid, lower=None, upper=None):
    """(Laplacian of ``c``, -dc/dz on the faces in z), second order.

    ``lower`` and ``upper`` are the values on the plates, half a cell away from the first and last level; None lets no
    flux through."""
    xp = namespace(c)
    dz, dy, dx = grid.spacing
    first, last = c[..., :1, :, :], c[..., -1:, :, :]
    bottom = xp.zeros_like(first) if lower is None else (lower - first) / (0.5 * dz)
    top = xp.zeros_like(last) if upper is None else (last - upper) / (0.5 * dz)
    flux_z = xp.concatenate([bottom, (c[..., :-1, :, :] - c[..., 1:, :, :]) / dz, top], axis=-3)
    flux_y, flux_x = (xp.roll(c, 1, -2) - c) / dy, (xp.roll(c, 1, -1) - c) / dx
    return -_outflow((flux_z, flux_y, flux_x), grid), flux_z


def _hydrostatic_force(b_face, config):
    """-dp/dx and -dp/dy on the faces of u and v, with dp/dz = ``b_face`` summed upward from the lowest level."""
    xp = namespace(b_face)
    dz, dy, dx = config.spacing
    p = dz * xp.cumsum(b_face[..., :-1, :, :], axis=-3)  # b_face is 0 on the plate, so p is 0 at the lowest level
    return (xp.roll(p, 1, -1) - p) / dx, (xp.roll(p, 1, -2) - p) / dy


def tendency(state, config, params):
    """Time derivative of ``state``, as a ``BoussinesqState`` with the present values of the budget terms in ``ledger``.
    The divergence is already removed from it; the wind of ``state`` must have none.

    Winds and scalars are advected in flux form with the face values of ``config.momentum_scheme`` and
    ``config.scalar_scheme``; ``config.limiter`` acts on the scalars only. The buoyancy force on w (or dp/dz, if
    hydrostatic) is the face value of b that the vertical flux of b carries. So for every scheme, to round-off:

    - the mean of b changes by ``heat_lower - heat_upper``;
    - ``potential_energy`` changes by ``potential_source - work``;
    - ``kinetic_energy`` changes by ``work - friction - scheme_loss``.

    Not conserved: what ``friction`` and ``scheme_loss`` take out is gone, it does not warm the fluid. ``scheme_loss``
    is 0 for "centred2"; the other schemes take out kinetic energy or, in smooth flow, may add some. The variance of b
    that the face values remove or add is not recorded. These are statements about the time derivative: a time step
    adds its own error to the energies.

    Raises NotImplementedError for ``config.moist`` and ``config.lower = "bulk"``; the tendency of q, rain and the
    vapour fluxes are 0."""
    if config.moist:
        raise NotImplementedError("moist=True: vapour and rain are not implemented yet; use moist=False")
    if config.lower == "bulk":
        raise NotImplementedError('lower="bulk": the bulk formula is not implemented yet; use lower="plate"')
    u, v, w, b, q, _ = state
    xp = namespace(u, v, w, b, q, *params)
    nz, ny, nx = config.shape
    periodic = (False, True, True)
    cells = CartesianGrid(config.shape, config.spacing, periodic)
    nu, kappa = _diffusivities(params)

    b_advected, b_face = _advection(b, (w, v, u), cells, config.scalar_scheme, config.limiter)
    b_diffused, heat = _diffusion(b, cells, params.b_lower, params.b_upper)
    b_diffused, heat = kappa * b_diffused, kappa * heat

    # Each wind component is advected on its own cells, by the winds averaged to their faces. Averaged fluxes have no
    # divergence either, which is why centred faces lose no energy.
    plates = [None if free else 0.0 for free in config.slip]
    advected, diffused = [], []
    for c, axis in ((u, -1), (v, -2)):
        winds = [_between(wind, axis) for wind in (w, v, u)]
        advected.append(_advection(c, winds, cells, config.momentum_scheme)[0])
        diffused.append(nu * _diffusion(c, cells, *plates)[0])
    if config.hydrostatic:
        force = _hydrostatic_force(b_face, config)
    else:
        # The cells of w are centred on the levels. Those on the plates only supply w = 0 to their neighbours.
        levels = CartesianGrid((nz + 1, ny, nx), config.spacing, periodic)
        winds = [_between_levels(wind) for wind in (w, v, u)]
        advected.append(_advection(w, winds, levels, config.momentum_scheme)[0])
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

    work = _box_mean(xp, w * b_face, config)
    zero = xp.zeros_like(work)
    ledger = BoussinesqLedger(
        heat_lower=xp.mean(heat[..., 0, :, :], axis=(-2, -1)), heat_upper=xp.mean(heat[..., -1, :, :], axis=(-2, -1)),
        vapour_lower=zero, vapour_upper=zero, rain=zero, work=work, friction=-power(diffused),
        scheme_loss=-power(advected), potential_source=-_box_mean(xp, _heights(config) * b_diffused, config))
    return BoussinesqState(*project(rates[0], rates[1], w_rate, config), b_advected + b_diffused, xp.zeros_like(q),
                           ledger)


def step(state, config, params, dt):
    """``state`` after one step ``dt`` of ``ws_rk3``, the ledger included.

    The mean of b changes by exactly the plate fluxes that the ledger gains, and the wind stays free of divergence. The
    energies change by what the ledger gains plus an error of the time step, which ``budget`` reports."""
    return ws_rk3(state, lambda stage: (tendency(stage, config, params), ()), dt)[0]


def max_stable_dt(config, params, speed=1.0, safety=0.8):
    """``safety`` times the smallest of three limits on the time step: advection by winds of at most ``speed`` along
    each axis, 1.4/(speed (1/dx + 1/dy + 1/dz)); diffusion, 2.5/(4 max(nu, kappa) (1/dx² + 1/dy² + 1/dz²)); and, if
    ``config.moist``, condensation, 2.5 tau. A horizontal axis with one cell drops out.

    A heuristic, not a guarantee: winds can exceed the free-fall speed of 1, in the hydrostatic model without bound, and
    "centred4" is stable up to 1.26 only, not 1.4 (the default safety covers it)."""
    # Nothing varies along a periodic axis with one cell; a single level still exchanges heat with the plates.
    inverse = [1 / d for d, n, axis in zip(config.spacing, config.shape, _AXES) if n > 1 or axis == -3]
    limits = [_COURANT_LIMIT / (speed * sum(inverse)),
              2.5 / (4 * max(_diffusivities(params)) * sum(i**2 for i in inverse))]
    if config.moist:
        limits.append(2.5 * params.tau)
    return safety * min(limits)


def _run_step(state, t, dt, traced, static):
    """``step`` in the form ``climt_fv.driver.run`` calls it."""
    return step(state, *static, traced, dt), ()


def _health(xp, state):
    """(whether every field is finite, the largest |w|/dz)."""
    finite = functools.reduce(operator.and_, [xp.all(xp.isfinite(a)) for a in state[:5]])
    return finite, xp.max(abs(state.w)) * (state.w.shape[-3] - 1)  # the depth is 1


def _guard(n, dt, finite, speed_over_dz):
    """Raise FloatingPointError naming step ``n`` unless the fields are finite and w is slow enough for ``dt``."""
    if not bool(finite):
        what = "u, v, w, b or q is no longer finite (NaN or inf)"
    elif bool(speed_over_dz * dt > _COURANT_LIMIT):
        try:
            value = f" is {float(speed_over_dz * dt):.3g},"
        except TypeError:  # traced under jax.grad, where it can be compared but not converted
            value = " is"
        what = f"the largest |w| dt/dz{value} above the stability limit {_COURANT_LIMIT}"
    else:
        return
    raise FloatingPointError(f"step {n}: {what} (t = {n * dt:.6g}); reduce dt, now {dt:.3g}. max_stable_dt takes the "
                             "largest speed of the run as its argument speed.")


def run(state, config, params, dt, nsteps, *, save_every=None, check_every=200):
    """``nsteps`` steps of ``dt`` from ``state``, as a ``climt_fv.driver.RunResult``: ``state``, the final one, and
    ``snapshots``, the states after every ``save_every`` steps, stacked. ``flux`` is empty.

    A state of NumPy arrays runs on NumPy, one of JAX arrays in compiled chunks. ``config`` is compiled in; runs that
    differ only in ``params`` or ``dt`` share the compiled code. ``params`` must hold concrete numbers: ``jax.grad``
    with respect to them works, ``jax.vmap`` and ``jax.jit`` do not.

    Raises ValueError unless 0 < ``dt`` <= ``max_stable_dt(config, params, safety=1.0)``, and FloatingPointError if at
    a check, at step 0 and at least every ``check_every`` steps, a field is not finite or |w| dt/dz exceeds 1.4."""
    limit = max_stable_dt(config, params, safety=1.0)
    if not 0 < dt <= limit:
        raise ValueError(f"dt must be > 0 and at most max_stable_dt(config, params, safety=1.0) = {limit:.4g}, got "
                         f"dt = {dt:.4g}; use max_stable_dt(config, params) = {max_stable_dt(config, params):.4g}")
    return driver.run(_run_step, state, dt, nsteps, health=_health, guard=_guard, traced=params, static=(config,),
                      save_every=save_every, check_every=check_every)


def budget(before, after, config, params, time):
    """The budgets between two states of a run, ``time`` apart, from their fields and the difference of their ledgers.

    ``unexplained_heat`` is the change of the mean of b that did not pass through the plates: round-off.
    ``unexplained_energy`` is the change of the kinetic and potential energy that friction, the scheme and the
    potential source do not explain: the error of the time step, of second order in it. With upwind faces it can be of
    first order in a nearly steady flow, since the face value of b jumps where w changes sign.

    The others are mean Nusselt numbers, for a difference of 1 in b between the plates: from the heat fluxes through
    the plates, ``nusselt_lower`` and ``nusselt_upper``; from the work of buoyancy, ``nusselt_work`` = 1 + work/kappa;
    and ``nusselt_friction`` = 1 + friction/kappa. In a steady flow the first three are equal, and the last is smaller
    by what the scheme takes out, scheme_loss/kappa."""
    gained = BoussinesqLedger(*(b - a for a, b in zip(before.ledger, after.ledger)))
    energy = (kinetic_energy(after, config) - kinetic_energy(before, config)
              + potential_energy(after, config) - potential_energy(before, config))
    heat = _box_mean(namespace(before.b, after.b), after.b - before.b, config)
    conduction = _diffusivities(params)[1] * time
    return {
        "unexplained_energy": energy + gained.friction + gained.scheme_loss - gained.potential_source,
        "unexplained_heat": heat - (gained.heat_lower - gained.heat_upper),
        "nusselt_lower": gained.heat_lower / conduction,
        "nusselt_upper": gained.heat_upper / conduction,
        "nusselt_work": 1 + gained.work / conduction,
        "nusselt_friction": 1 + gained.friction / conduction,
    }
