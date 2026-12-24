"""The equations of the Boussinesq box: one tendency, and every term of its energy and heat budgets.

Lengths are in units of the depth, times in free-fall times and b in units of the temperature difference between the
plates, so that nu = sqrt(Pr/Ra) and kappa = 1/sqrt(Ra Pr). With delta = 0 if hydrostatic and 1 if not:

    delta Dw/Dt = -dp/dz + b + nu lap(w)     D(u, v)/Dt = -grad p + nu lap(u, v)     div(u, v, w) = 0
    Db/Dt = kappa lap(b)
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv._xp import namespace
from climt_fv.benard.pressure import project
from climt_fv.flux import flux_divergence
from climt_fv.grids import CartesianGrid
from climt_fv.transport import face_value

_AXES = (-3, -2, -1)  # z, y, x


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
    nu, kappa = (params.pr / params.ra)**0.5, (params.ra * params.pr)**-0.5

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
