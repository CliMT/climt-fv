"""Vertical mixing of a column of air: its geometry, one implicit step, and its response to a surface flux.

A boundary-layer scheme brings its diffusivities, its nonlocal fluxes and the exchange with the surface. All the rest
is here, so that two schemes differ in nothing but their closure. Arrays are ``(n, ncol)`` with level 0 at the ground,
``(n + 1, ncol)`` on interfaces and ``(n - 1, ncol)`` on those between layers. Fluxes are upward. NumPy and JAX arrays
are accepted, and the inputs are not changed. With NumPy arrays and numba installed, compiled kernels do the same.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import tracers as _tracers
from climt_fv._compiled import kernels, numpy_only, ready, single
from climt_fv._xp import namespace
from climt_fv.diffusion import column_diffusion


class AirColumn(NamedTuple):
    """What :func:`air_column` finds."""

    z: Any              # (n, ncol), m above the ground
    z_interface: Any    # (n + 1, ncol), m
    rho: Any            # (n - 1, ncol), kg m-3, between layers
    mass: Any           # (n, ncol), kg m-2
    coupling: Any       # (n - 1, ncol), rho / dz in kg m-4, dz hydrostatic; times K it is the conductance


class Mixing(NamedTuple):
    """What a boundary-layer scheme returns: diffusivities in m2 s-1 and nonlocal fluxes over density, between layers.

    None is no nonlocal flux."""

    K_heat: Any
    K_scalar: Any           # of vapour and of every tracer
    K_momentum: Any
    heat: Any = None        # K m s-1
    vapour: Any = None      # m s-1
    momentum_u: Any = None  # m2 s-2
    momentum_v: Any = None


class SurfaceEnd(NamedTuple):
    """The flux from the ground into the lowest layer, each a number or one value for every column.

    For vapour it is ``flux + exchange (target - new q)`` in kg m-2 s-1. For heat it is
    ``flux + cp exchange (target - new (T + g z / cp))`` in W m-2, with ``target`` in K. ``exchange`` is in kg m-2 s-1
    for both."""

    flux: Any = 0.
    exchange: Any = 0.
    target: Any = 0.


class Mixed(NamedTuple):
    """The column after the step, and the fluxes on all interfaces that brought it there.

    Each layer's change is the difference of the two fluxes through its faces. The temperature's has the layer's
    friction heat too, which arises there and which the sensible flux then mixes on."""

    T: Any
    q: Any
    u: Any
    v: Any
    tracers: Any        # (ntracer, n, ncol), or what was given if there are none
    sensible: Any       # W m-2, of dry static energy
    vapour: Any         # kg m-2 s-1
    momentum_u: Any     # N m-2
    momentum_v: Any


def _depth(T, q, p_lower, p_upper, Rd, g, eps_v, xp):
    """Depth in m between two pressures of air at temperature ``T`` and humidity ``q``."""
    return Rd * (1. + eps_v * q) * T / g * xp.log(p_lower / p_upper)


def air_column(T, q, p, p_int, ps, Rd, g, eps_v):
    """The :class:`AirColumn` of air at temperature ``T`` (K) and specific humidity ``q``, hydrostatic.

    ``p`` and ``p_int`` are the pressures (Pa) of the layers and the interfaces and ``ps``, ``(ncol,)``, that of the
    ground; ``eps_v`` is Rv / Rd - 1. The heights of the interfaces interpolate those of the layers in ln p. The top
    one, where the pressure may be zero, is as far above the top layer as the interface below is under it.
    """
    given = (T, q, p, p_int, ps, Rd, g, eps_v)
    if numpy_only(*given) and single(Rd, g, eps_v) and _geometry_fits(T, q, p, p_int, ps) and kernels() is not None:
        return _air_column_compiled(*given)
    xp = namespace(*given)
    T, q, p, p_int, ps = (xp.asarray(x, dtype=float) for x in (T, q, p, p_int, ps))
    lowest = _depth(T[0], q[0], ps, p[0], Rd, g, eps_v, xp)
    mean_T, mean_q = 0.5 * (T[:-1] + T[1:]), 0.5 * (q[:-1] + q[1:])
    z = xp.cumsum(xp.concatenate([lowest[None], _depth(mean_T, mean_q, p[:-1], p[1:], Rd, g, eps_v, xp)]), axis=0)
    weight = xp.log(p[:-1] / p_int[1:-1]) / xp.log(p[:-1] / p[1:])
    below = xp.concatenate([xp.zeros_like(z[:1]), z[:-1] + weight * (z[1:] - z[:-1])])
    rho = p_int[1:-1] / (Rd * (1. + eps_v * mean_q) * mean_T)
    return AirColumn(z=z, z_interface=xp.concatenate([below, 2. * z[-1:] - below[-1:]]), rho=rho,
                     mass=(p_int[:-1] - p_int[1:]) / g, coupling=g * rho * rho / (p[:-1] - p[1:]))


def _geometry_fits(T, q, p, p_int, ps):
    """Whether the kernel can take these arguments; the array code broadcasts the rest, or refuses it."""
    if np.ndim(T) != 2:
        return False
    n, ncol = shape = np.shape(T)
    return (np.shape(q) == shape and np.shape(p) == shape and np.shape(p_int) == (n + 1, ncol)
            and np.shape(ps) in ((), (ncol,)))


def _air_column_compiled(T, q, p, p_int, ps, Rd, g, eps_v):
    n, ncol = shape = np.shape(T)
    out = AirColumn(np.empty(shape), np.empty((n + 1, ncol)), np.empty((n - 1, ncol)), np.empty(shape),
                    np.empty((n - 1, ncol)))
    kernels().geometry(ncol)(ready(T, shape), ready(q, shape), ready(p, shape), ready(p_int, (n + 1, ncol)),
                             ready(ps, (ncol,)), float(Rd), float(g), float(eps_v), *out)
    return out


def _friction_heat(old, new, momentum, xp):
    """W m-2 per layer: the kinetic energy of one wind component that its momentum flux takes from the column.

    A layer's kinetic energy changes by the convergence of ``momentum`` times the mean of the old and new wind. Summed
    over the column that leaves ``momentum`` times the step of this mean wind at each interface: the heat, half of it
    to either side. The ground is at rest, and what is lost there is given to the lowest layer. Where the flux runs up
    the gradient of the mean wind, the wind gains energy there and the heat is negative: a nonlocal flux can do it, and
    a shear that turns within the step. It is not clipped, or the energy would not close.
    """
    wind = 0.5 * (old + new)
    between = -momentum[1:-1] * (wind[1:] - wind[:-1])
    from_below = xp.concatenate([-momentum[:1] * wind[:1], 0.5 * between])
    from_above = xp.concatenate([0.5 * between, xp.zeros_like(wind[:1])])
    return from_below + from_above


def mix_column(T, q, u, v, tracers, column, mixing, heat_end, vapour_end, drag, cp, g, dt, friction_heating=False):
    """One backward-Euler step of ``dt`` seconds of the mixing of a column, a :class:`Mixed`.

    Heat is mixed as T + g z / cp at fixed heights, which conserves c_p T + g z. The surface acts inside the solve.
    The column's energy changes by the surface heat flux and, without ``friction_heating``, loses the kinetic energy
    that the mixing takes from the winds. With it that energy warms the air, before the solve, which mixes it: added
    after, the heat of the drag would pile up in the lowest layer for the length of the step.

    ``tracers`` is one array ``(ntracer, n, ncol)`` of mixing ratios, a sequence of fields, or ``()``. They have the
    vapour's diffusivity, no nonlocal flux and no flux at the ground. ``column`` is an :class:`AirColumn`, ``mixing`` a
    :class:`Mixing`, ``heat_end`` and ``vapour_end`` are :class:`SurfaceEnd`, and ``drag`` (kg m-2 s-1) times the
    lowest wind is the stress on the ground, 0 for none.
    """
    # each refuses another number of values, which the kernel could not tell from the right one
    column, mixing = AirColumn._make(column), Mixing._make(mixing)
    heat_end, vapour_end = SurfaceEnd._make(heat_end), SurfaceEnd._make(vapour_end)
    given_tracers, tracers = tracers, _tracers.prepared(tracers, np.shape(T))
    known = [flux for flux in mixing[3:] if flux is not None]
    given = (T, q, u, v, *column, *mixing[:3], *known, *heat_end, *vapour_end, drag, cp, g, dt)
    if (numpy_only(*given) and (_tracers.none(tracers) or numpy_only(tracers)) and single(cp, g, dt)
            and _mixing_fits(T, (q, u, v, column.z, column.mass), (column.rho, column.coupling),
                             (*mixing[:3], *known), (*heat_end, *vapour_end, drag))
            and kernels() is not None):
        mixed = _mix_column_compiled(T, q, u, v, tracers, column, mixing, heat_end, vapour_end, drag,
                                     float(cp), float(g), float(dt), bool(friction_heating))
        return mixed._replace(tracers=given_tracers) if _tracers.none(tracers) else mixed
    xp = namespace(*given, *tracers)
    none = xp.zeros_like(T[:1])

    def mix(c, K, nonlocal_flux=0., end=SurfaceEnd()):
        between = column.rho * nonlocal_flux + xp.zeros_like(c[1:])
        flux = xp.concatenate([none + end.flux, between, none])
        return column_diffusion(c, column.mass, column.coupling * K, flux, dt, first=(end.exchange, end.target))

    heat_nonlocal, vapour_nonlocal, u_nonlocal, v_nonlocal = (0. if flux is None else flux for flux in mixing[3:])
    at_rest = SurfaceEnd(exchange=drag)
    new_u, momentum_u = mix(u, mixing.K_momentum, u_nonlocal, at_rest)
    new_v, momentum_v = mix(v, mixing.K_momentum, v_nonlocal, at_rest)
    height = g * column.z / cp
    heat = T + height
    if friction_heating:
        friction = _friction_heat(u, new_u, momentum_u, xp) + _friction_heat(v, new_v, momentum_v, xp)
        heat = heat + dt * friction / (column.mass * cp)
    heat, heat_flux = mix(heat, mixing.K_heat, heat_nonlocal, heat_end._replace(flux=heat_end.flux / cp))
    new_q, vapour = mix(q, mixing.K_scalar, vapour_nonlocal, vapour_end)
    return Mixed(T=heat - height, q=new_q, u=new_u, v=new_v,
                 tracers=given_tracers if _tracers.none(tracers) else _tracers.each(
                     lambda c: mix(c, mixing.K_scalar)[0], tracers),
                 sensible=cp * heat_flux, vapour=vapour, momentum_u=momentum_u, momentum_v=momentum_v)


def _mixing_fits(T, on_layers, between_layers, of_scheme, at_ground):
    """As ``_geometry_fits``. What a scheme gives may be one number, and so may each value at the ground."""
    if np.ndim(T) != 2:
        return False
    n, ncol = shape = np.shape(T)
    between = (n - 1, ncol)
    return (all(np.shape(x) == shape for x in on_layers) and all(np.shape(x) == between for x in between_layers)
            and all(np.shape(x) in (between, ()) for x in of_scheme)
            and all(type(x) is float or np.shape(x) in ((ncol,), ()) for x in at_ground))


def _mix_column_compiled(T, q, u, v, tracers, column, mixing, heat_end, vapour_end, drag, cp, g, dt,
                         friction_heating):
    n, ncol = shape = np.shape(T)
    between, interfaces = (n - 1, ncol), (n + 1, ncol)
    ends = np.empty((7, ncol))
    for end, value in zip(ends, (*heat_end, *vapour_end, drag), strict=True):
        end[:] = value
    closed = np.zeros(between)
    stack = np.empty((0, n, ncol)) if _tracers.none(tracers) else ready(tracers, tracers.shape)
    new, new_stack = tuple(np.empty(shape) for _ in range(4)), np.empty(stack.shape)
    fluxes = tuple(np.empty(interfaces) for _ in range(4))
    nonlocal_fluxes = tuple(closed if flux is None else ready(flux, between) for flux in mixing[3:])
    kernels().mix(ncol)(
        tuple(ready(x, shape) for x in (T, q, u, v)), stack, ready(column.z, shape), ready(column.rho, between),
        ready(column.mass, shape), ready(column.coupling, between), tuple(ready(K, between) for K in mixing[:3]),
        nonlocal_fluxes, ends, cp, g, dt, friction_heating, new, new_stack, fluxes)
    return Mixed(*new, new_stack, *fluxes)


def air_response(column, K_heat, dt):
    """R, ``(ncol,)`` in m2 s kg-1: what 1 kg m-2 s-1 into the lowest layer adds to it in one step of
    ``dt`` seconds of mixing with ``K_heat``.

    A surface heat flux H adds R H / cp to its temperature and an evaporation E adds R E to its humidity. The mixing is
    linear in the flux, so this is the whole response at a given K.
    """
    xp = namespace(*column, K_heat, dt)
    nothing = xp.zeros_like(column.mass)
    flux = xp.concatenate([xp.ones_like(nothing[:1]), nothing])
    return column_diffusion(nothing, column.mass, column.coupling * K_heat, flux, dt)[0][0]
