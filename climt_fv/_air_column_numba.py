"""numba kernels of ``climt_fv.diffusion`` and ``climt_fv.air_column``, which define what they compute.

Arrays are (level, column), float64 and contiguous. A block of neighbouring columns is worked on together: it is copied
into small arrays that stay in the cache, with the columns along the inner loop.

Each operator has one function that does everything for one block, and a serial and a parallel driver that only call it.
Keep it so. In numba 0.68 an assignment to a slice (``work[:] = 0.``) inside a ``prange`` loop did not take effect
where it stood, and one field's flux leaked into the next. The two drivers have different names because numba's cache
on disk confuses functions of one name.
"""

import numpy as np
from numba import njit, prange

BLOCK = 16                  # columns
PARALLEL_FROM = 64          # columns; below it, starting the threads costs more than they save


def _compile(**options):
    def compiled(function):
        try:
            return njit(cache=True, **options)(function)
        except RuntimeError:                    # no directory that numba can write its cache to
            return njit(**options)(function)
    return compiled


@_compile()
def _take(block, field, start):
    """Copy the block's columns out of ``field``."""
    for k in range(block.shape[0]):
        for j in range(block.shape[1]):
            block[k, j] = field[k, start + j]


@_compile()
def _give(field, block, start, factor):
    for k in range(block.shape[0]):
        for j in range(block.shape[1]):
            field[k, start + j] = factor * block[k, j]


@_compile()
def _step(c, mass, conductance, flux, dt, first_exchange, first_target, last_exchange, last_target, new, fluxes, ratio):
    """``column_diffusion`` for one block, into ``new`` and ``fluxes``. ``ratio`` is work space like ``new``."""
    n, m = c.shape
    for k in range(n):
        for j in range(m):
            below = dt * conductance[k - 1, j] if k > 0 else 0.
            above = dt * conductance[k, j] if k < n - 1 else 0.
            exchange = source = 0.
            if k == 0:
                exchange += first_exchange[j]
                source += first_exchange[j] * first_target[j]
            if k == n - 1:
                exchange += last_exchange[j]
                source += last_exchange[j] * last_target[j]
            pivot = mass[k, j] + below + above + dt * exchange
            right = mass[k, j] * c[k, j] + dt * (flux[k, j] - flux[k + 1, j]) + dt * source
            if k > 0:
                pivot += below * ratio[k - 1, j]
                right += below * new[k - 1, j]
            ratio[k, j] = -above / pivot
            new[k, j] = right / pivot
    for k in range(n - 2, -1, -1):
        for j in range(m):
            new[k, j] -= ratio[k, j] * new[k + 1, j]
    for j in range(m):
        fluxes[0, j] = flux[0, j] + first_exchange[j] * (first_target[j] - new[0, j])
        fluxes[n, j] = flux[n, j] - last_exchange[j] * (last_target[j] - new[n - 1, j])
    for k in range(1, n):
        for j in range(m):
            fluxes[k, j] = flux[k, j] - conductance[k - 1, j] * (new[k, j] - new[k - 1, j])


@_compile()
def _diffuse_block(start, stop, c, mass, conductance, flux, dt, ends, new, fluxes):
    n, m = c.shape[0], stop - start
    work = np.empty((7, n + 1, m))
    c_, mass_, conductance_, new_ = work[0, :n], work[1, :n], work[2, :n - 1], work[3, :n]
    flux_, fluxes_, ratio = work[4], work[5], work[6, :n]
    _take(c_, c, start)
    _take(mass_, mass, start)
    _take(conductance_, conductance, start)
    _take(flux_, flux, start)
    _step(c_, mass_, conductance_, flux_, dt, ends[0, start:stop], ends[1, start:stop], ends[2, start:stop],
          ends[3, start:stop], new_, fluxes_, ratio)
    _give(new, new_, start, 1.)
    _give(fluxes, fluxes_, start, 1.)


@_compile()
def diffuse_serial(c, mass, conductance, flux, dt, ends, new, fluxes):
    """``ends`` is (first exchange, first target, last exchange, last target) by column."""
    ncol = c.shape[1]
    for start in range(0, ncol, BLOCK):
        _diffuse_block(start, min(start + BLOCK, ncol), c, mass, conductance, flux, dt, ends, new, fluxes)


@_compile(parallel=True)
def diffuse_parallel(c, mass, conductance, flux, dt, ends, new, fluxes):
    ncol = c.shape[1]
    for block in prange((ncol + BLOCK - 1) // BLOCK):
        start = block * BLOCK
        _diffuse_block(start, min(start + BLOCK, ncol), c, mass, conductance, flux, dt, ends, new, fluxes)


def diffuse(ncol):
    return diffuse_parallel if ncol >= PARALLEL_FROM else diffuse_serial


@_compile()
def _depth(T, q, log_ratio, Rd, g, eps_v):
    return Rd * (1. + eps_v * q) * T / g * log_ratio


@_compile()
def _geometry_block(start, stop, T, q, p, p_int, ps, Rd, g, eps_v, z, z_interface, rho, mass, coupling):
    n = T.shape[0]
    for j in range(start, stop):
        z[0, j] = _depth(T[0, j], q[0, j], np.log(ps[j] / p[0, j]), Rd, g, eps_v)
        z_interface[0, j] = 0.
        mass[0, j] = (p_int[0, j] - p_int[1, j]) / g
    for k in range(1, n):
        for j in range(start, stop):
            mean_T, mean_q = 0.5 * (T[k - 1, j] + T[k, j]), 0.5 * (q[k - 1, j] + q[k, j])
            log_ratio = np.log(p[k - 1, j] / p[k, j])
            z[k, j] = z[k - 1, j] + _depth(mean_T, mean_q, log_ratio, Rd, g, eps_v)
            weight = np.log(p[k - 1, j] / p_int[k, j]) / log_ratio
            z_interface[k, j] = z[k - 1, j] + weight * (z[k, j] - z[k - 1, j])
            density = p_int[k, j] / (Rd * (1. + eps_v * mean_q) * mean_T)
            rho[k - 1, j] = density
            coupling[k - 1, j] = g * density * density / (p[k - 1, j] - p[k, j])
            mass[k, j] = (p_int[k, j] - p_int[k + 1, j]) / g
    for j in range(start, stop):
        z_interface[n, j] = 2. * z[n - 1, j] - z_interface[n - 1, j]


@_compile()
def geometry_serial(T, q, p, p_int, ps, Rd, g, eps_v, z, z_interface, rho, mass, coupling):
    ncol = T.shape[1]
    for start in range(0, ncol, BLOCK):
        _geometry_block(start, min(start + BLOCK, ncol), T, q, p, p_int, ps, Rd, g, eps_v,
                        z, z_interface, rho, mass, coupling)


@_compile(parallel=True)
def geometry_parallel(T, q, p, p_int, ps, Rd, g, eps_v, z, z_interface, rho, mass, coupling):
    ncol = T.shape[1]
    for block in prange((ncol + BLOCK - 1) // BLOCK):
        start = block * BLOCK
        _geometry_block(start, min(start + BLOCK, ncol), T, q, p, p_int, ps, Rd, g, eps_v,
                        z, z_interface, rho, mass, coupling)


def geometry(ncol):
    return geometry_parallel if ncol >= PARALLEL_FROM else geometry_serial


@_compile()
def _prepare(conductance, flux, coupling, rho, K, nonlocal_flux, start):
    """The conductance, and the known flux on all interfaces, 0 at the two ends."""
    between, m = conductance.shape
    for j in range(m):
        flux[0, j] = flux[between + 1, j] = 0.
    for k in range(between):
        for j in range(m):
            conductance[k, j] = coupling[k, j] * K[k, start + j]
            flux[k + 1, j] = rho[k, j] * nonlocal_flux[k, start + j]


@_compile()
def _add_friction(friction, old, new, momentum):
    """The heat of one wind component, as in ``climt_fv.air_column._friction_heat``."""
    n, m = old.shape
    for k in range(n):
        for j in range(m):
            wind = 0.5 * (old[k, j] + new[k, j])
            if k == 0:
                friction[0, j] -= momentum[0, j] * wind
            else:
                lower = 0.5 * (old[k - 1, j] + new[k - 1, j])
                half = 0.5 * (-momentum[k, j] * (wind - lower))
                friction[k - 1, j] += half
                friction[k, j] += half


@_compile()
def _mix_block(start, stop, fields, tracers, z, rho, mass, coupling, K, nonlocal_fluxes, ends, cp, g, dt,
               friction_heating, new_fields, new_tracers, fluxes):
    T, q, u, v = fields
    K_heat, K_scalar, K_momentum = K
    heat_nonlocal, vapour_nonlocal, u_nonlocal, v_nonlocal = nonlocal_fluxes
    new_T, new_q, new_u, new_v = new_fields
    sensible, vapour, momentum_u, momentum_v = fluxes
    n, m = T.shape[0], stop - start
    work = np.empty((11, n + 1, m))
    c, mass_, new, ratio, height, friction = (
        work[0, :n], work[1, :n], work[2, :n], work[3, :n], work[4, :n], work[5, :n])
    coupling_, rho_, conductance = work[6, :n - 1], work[7, :n - 1], work[8, :n - 1]
    flux, through = work[9], work[10]
    nothing = np.zeros(m)
    heat_flux, heat_exchange, heat_target, vapour_flux, vapour_exchange, vapour_target, drag = (
        ends[0, start:stop], ends[1, start:stop], ends[2, start:stop], ends[3, start:stop], ends[4, start:stop],
        ends[5, start:stop], ends[6, start:stop])
    _take(mass_, mass, start)
    _take(coupling_, coupling, start)
    _take(rho_, rho, start)
    for k in range(n):
        for j in range(m):
            friction[k, j] = 0.

    for wind, new_wind, momentum, wind_nonlocal in (
            (u, new_u, momentum_u, u_nonlocal), (v, new_v, momentum_v, v_nonlocal)):
        _prepare(conductance, flux, coupling_, rho_, K_momentum, wind_nonlocal, start)
        _take(c, wind, start)
        _step(c, mass_, conductance, flux, dt, drag, nothing, nothing, nothing, new, through, ratio)
        if friction_heating:
            _add_friction(friction, c, new, through)
        _give(new_wind, new, start, 1.)
        _give(momentum, through, start, 1.)

    _prepare(conductance, flux, coupling_, rho_, K_heat, heat_nonlocal, start)
    for j in range(m):
        flux[0, j] = heat_flux[j] / cp
    for k in range(n):
        for j in range(m):
            height[k, j] = g * z[k, start + j] / cp
            c[k, j] = T[k, start + j] + height[k, j]
            if friction_heating:
                c[k, j] += dt * friction[k, j] / (mass_[k, j] * cp)
    _step(c, mass_, conductance, flux, dt, heat_exchange, heat_target, nothing, nothing, new, through, ratio)
    for k in range(n):
        for j in range(m):
            new_T[k, start + j] = new[k, j] - height[k, j]
    _give(sensible, through, start, cp)

    _prepare(conductance, flux, coupling_, rho_, K_scalar, vapour_nonlocal, start)
    for j in range(m):
        flux[0, j] = vapour_flux[j]
    _take(c, q, start)
    _step(c, mass_, conductance, flux, dt, vapour_exchange, vapour_target, nothing, nothing, new, through, ratio)
    _give(new_q, new, start, 1.)
    _give(vapour, through, start, 1.)

    for k in range(n + 1):
        for j in range(m):
            flux[k, j] = 0.
    for i in range(tracers.shape[0]):
        _take(c, tracers[i], start)
        _step(c, mass_, conductance, flux, dt, nothing, nothing, nothing, nothing, new, through, ratio)
        _give(new_tracers[i], new, start, 1.)


@_compile()
def mix_serial(fields, tracers, z, rho, mass, coupling, K, nonlocal_fluxes, ends, cp, g, dt, friction_heating,
               new_fields, new_tracers, fluxes):
    """``ends`` is, by column: flux, exchange and target of heat, the same of vapour, and the drag."""
    ncol = z.shape[1]
    for start in range(0, ncol, BLOCK):
        _mix_block(start, min(start + BLOCK, ncol), fields, tracers, z, rho, mass, coupling, K, nonlocal_fluxes, ends,
                   cp, g, dt, friction_heating, new_fields, new_tracers, fluxes)


@_compile(parallel=True)
def mix_parallel(fields, tracers, z, rho, mass, coupling, K, nonlocal_fluxes, ends, cp, g, dt, friction_heating,
                 new_fields, new_tracers, fluxes):
    ncol = z.shape[1]
    for block in prange((ncol + BLOCK - 1) // BLOCK):
        start = block * BLOCK
        _mix_block(start, min(start + BLOCK, ncol), fields, tracers, z, rho, mass, coupling, K, nonlocal_fluxes, ends,
                   cp, g, dt, friction_heating, new_fields, new_tracers, fluxes)


def mix(ncol):
    return mix_parallel if ncol >= PARALLEL_FROM else mix_serial
