"""Dry and moist cases in a box: waves, air at rest over a hill, a density current and a warm bubble.

Each case returns ``(config, planet, column, state)`` with NumPy arrays and :meth:`Planet.earth`. The reference for
the waves and the bars for all of them are in docs/vertical_slice.md.
"""

import functools

import numpy as np

from ..._xp import namespace
from ...planet import Planet
from ..config import DycoreConfig, ahead, behind, face_mean, with_ends
from ..energy import balanced_heights
from ..sources import Sources, _work
from ..state import Column, DycoreState, interface_mass
from ..thermo import pressure_temperature, sigma

_P_GROUND = 1e5     # pressure at the ground of every case (at height 0 over hills), Pa


def _resting(config, planet, interfaces, T, shares, *, ground=0., wind=0., water=()):
    """(config, planet, column, state): layers in hydrostatic balance over ``ground`` (m).

    ``interfaces`` are the pressures of the nz + 1 interfaces, the first the lid's; ``T`` (K) and they broadcast to
    the config's shape. ``water`` holds the mass fractions of vapour and condensate, ``wind`` is that of the first
    direction of the lattice (m/s) and ``w`` is 0.
    """
    nz, ny, nx = config.shape
    interfaces = np.broadcast_to(interfaces, (nz + 1, ny, nx))
    p = .5 * (interfaces[1:] + interfaces[:-1])
    mass = np.diff(interfaces, axis=0) / planet.g0
    water = tuple(mass * q for q in water)
    entropy = mass * sigma(np.broadcast_to(T, config.shape), p, mass, water, planet)
    column = Column(float(interfaces[0, 0, 0]), shares)
    z = balanced_heights(mass, entropy, water, np.broadcast_to(ground, (ny, nx)), planet, column)
    winds = tuple(np.full(config.shape, wind if i == 0 else 0.) for i in range(len(config.geometry.shifts)))
    return config, planet, column, DycoreState(winds, mass, entropy, water, z, np.zeros(config.shape))


def _shares(interfaces):
    """Each layer's share of the column's pressure, (nz, 1, 1), for interface pressures of one column (nz + 1,)."""
    return (np.diff(interfaces) / (interfaces[-1] - interfaces[0]))[:, None, None]


def _isentropic(nz, theta, depth, planet):
    """(interface pressures, layer pressures, heights of the layers) of an atmosphere of uniform potential
    temperature ``theta`` (K), with nz layers of equal depth up to ``depth`` (m)."""
    def pressure(z):
        return _P_GROUND * (1 - planet.g0 * z / (planet.cp_dry * theta))**(planet.cp_dry / planet.r_dry)

    z = np.linspace(depth, 0, nz + 1)
    interfaces = pressure(z)
    return interfaces, .5 * (interfaces[1:] + interfaces[:-1]), .5 * (z[1:] + z[:-1])


def wave(nz, nonhydrostatic=True):
    """A warm disturbance of 0.01 K in isothermal air of 250 K in a wind of 20 m/s, under a lid at 2.5e4 Pa.

    160 km of 16 nz cells; nz layers of equal depth. The start has T' = 0.01 sin(pi s) / (1 + ((x - 80 km)/5 km)^2),
    with s the height over the depth of the air. Its linear solution is in tests/reference/linear_waves.py.
    """
    planet = Planet.earth()
    T0, p_top, length, nx = 250., 2.5e4, 1.6e5, 16 * nz
    config = DycoreConfig((nz, 1, nx), length / nx, nonhydrostatic=nonhydrostatic)
    scale = planet.r_dry * T0 / planet.g0
    z = np.linspace(scale * np.log(_P_GROUND / p_top), 0, nz + 1)
    interfaces = _P_GROUND * np.exp(-z / scale)
    interfaces[0] = p_top
    x = (np.arange(nx) + .5) * config.spacing
    s = .5 * (z[1:] + z[:-1]) / z[0]
    T = T0 + .01 * np.sin(np.pi * s)[:, None] / (1 + ((x - .5 * length) / 5e3)**2)
    return _resting(config, planet, interfaces[:, None, None], T[:, None], _shares(interfaces), wind=20.)


def hill(nz, height=1e3, lapse=0., nonhydrostatic=True):
    """Air at rest over a hill of ``height`` m and half-width 10 km in the middle of 120 km, lid at 2e4 Pa.

    6 nz cells; nz layers of equal mass in each column. The air is that of a hydrostatic atmosphere with 288 K and
    1e5 Pa at height 0 and a lapse rate ``lapse`` (K/m; 0 isothermal), so nothing should move.
    """
    planet = Planet.earth()
    T0, p_top, length, nx = 288., 2e4, 1.2e5, 6 * nz
    config = DycoreConfig((nz, 1, nx), length / nx, nonhydrostatic=nonhydrostatic)
    x = (np.arange(nx) + .5) * config.spacing
    ground = height / (1 + ((x - .5 * length) / 1e4)**2)
    if lapse == 0:
        p_ground = _P_GROUND * np.exp(-planet.g0 * ground / (planet.r_dry * T0))
    else:
        p_ground = _P_GROUND * (1 - lapse * ground / T0)**(planet.g0 / (planet.r_dry * lapse))
    interfaces = p_top + np.linspace(0, 1, nz + 1)[:, None, None] * (p_ground - p_top)
    p = .5 * (interfaces[1:] + interfaces[:-1])
    T = T0 * (p / _P_GROUND)**(planet.r_dry * lapse / planet.g0)
    return _resting(config, planet, interfaces, T, np.full((nz, 1, 1), 1 / nz), ground=ground)


def density_current(spacing):
    """The cold bubble of Straka et al. (1993) in a neutral atmosphere of 300 K, 51.2 x 6.4 km, at rest.

    Cells and layers of ``spacing`` m. T' = -7.5 (1 + cos(pi r)) K, r = min(1, distance from (middle, 3 km) over the
    radii 4 km along x and 2 km upward). The lid is a surface of constant pressure, where theirs is rigid. They
    diffuse with 75 m2/s: ``run(..., processes=diffusion(75.))``.
    """
    planet = Planet.earth()
    nz, nx = round(6400 / spacing), round(51200 / spacing)
    config = DycoreConfig((nz, 1, nx), spacing)
    interfaces, p, z = _isentropic(nz, 300., 6400., planet)
    x = (np.arange(nx) + .5) * spacing - .5 * nx * spacing
    r = np.minimum(np.sqrt((x / 4000)**2 + ((z[:, None] - 3000) / 2000)**2), 1)
    T = 300. * (p / _P_GROUND)[:, None]**(planet.r_dry / planet.cp_dry) - 7.5 * (1 + np.cos(np.pi * r))
    return _resting(config, planet, interfaces[:, None, None], T[:, None], _shares(interfaces))


def bubble(spacing, excess=2., *, lattice=None, humidity=None):
    """A warm bubble at rest in a neutral atmosphere of 300 K, 10 km wide and 6 km deep.

    T' = excess cos^2(pi r / 2) K for r < 1, r the distance over 2 km from a point 2 km up in the middle. With
    ``lattice`` None it is a slice in x and height with cells of ``spacing`` m; with "squares" or "hexagons" the box
    has as many cells along y as along x and the bubble is round. Cells of hexagons with ``spacing`` between centres
    have the area of squares of side spacing x sqrt(sqrt(3)/2), and the layers and the number of cells follow that
    side. ``humidity`` (kg/kg) gives the state vapour of that mass fraction, everywhere, and condensate of 0.
    """
    planet = Planet.earth()
    width, depth, radius = 1e4, 6e3, 2e3
    hexagons = lattice == "hexagons"
    side = spacing * np.sqrt(np.sqrt(3) / 2) if hexagons else spacing
    n, nz = round(width / side), round(depth / side)
    config = DycoreConfig((nz, 1 if lattice is None else n, n), spacing, lattice or "squares")
    interfaces, p, z = _isentropic(nz, 300., depth, planet)
    i = np.arange(n) + .5
    if lattice is None:
        x, y = (i[None] - .5 * n) * spacing, 0.
    elif hexagons:
        x = (i[None] + .5 * i[:, None] - .75 * n) * spacing
        y = (i[:, None] - .5 * n) * spacing * np.sqrt(3) / 2 + 0 * x
    else:
        x, y = (i[None] - .5 * n) * spacing, (i[:, None] - .5 * n) * spacing
    r = np.minimum(np.sqrt(x**2 + y**2 + (z[:, None, None] - 2000.)**2) / radius, 1)
    T = 300. * (p / _P_GROUND)[:, None, None]**(planet.r_dry / planet.cp_dry) + excess * np.cos(.5 * np.pi * r)**2
    water = () if humidity is None else (humidity, 0.)
    return _resting(config, planet, interfaces[:, None, None], T, _shares(interfaces), water=water)


def _laplacian(f, mass, depth, viscosity, config):
    """Divergence of viscosity x mass x gradient of f along and across the layers, for cells of mass ``mass`` (kg/m2)
    and depth ``depth`` (m): amount of f x kg/m2/s. Nothing crosses the lid and the ground."""
    lattice = config.geometry
    along = 0.
    for shift in lattice.shifts:
        flux = viscosity * face_mean(mass, shift) * (f - behind(f, shift)) / lattice.distance
        along = along + lattice.per_area * (ahead(flux, shift) - flux)
    density = (mass[1:] + mass[:-1]) / (depth[1:] + depth[:-1])
    across = with_ends(viscosity * density * (f[:-1] - f[1:]) / (.5 * (depth[1:] + depth[:-1])))
    return along + across[:-1] - across[1:]


def _w_laplacian(w, mass, depth, viscosity, config):
    """As ``_laplacian`` for w on the interfaces 0 ... nz - 1, with w = 0 at the ground: N/m2."""
    lattice = config.geometry
    xp = namespace(w, mass, depth)
    interfaces = interface_mass(mass)
    along = 0.
    for shift in lattice.shifts:
        flux = viscosity * face_mean(interfaces, shift) * (w - behind(w, shift)) / lattice.distance
        along = along + lattice.per_area * (ahead(flux, shift) - flux)
    full = xp.concatenate([w, xp.zeros_like(w[:1])])
    down = viscosity * mass / depth * (full[:-1] - full[1:]) / depth
    return along + xp.concatenate([xp.zeros_like(down[:1]), down[:-1]]) - down


def diffusion(viscosity):
    """``processes`` for ``model.run``: viscosity (m2/s) x the Laplacian of the winds, w and the potential temperature
    of dry air, with no frictional heating, as Straka et al. (1993) define it. Nothing passes the lid and the ground.

    Written as ``Sources``: the momentum and ``force_w`` of the Laplacians, and as energy the work they do on the
    winds and cp T/theta x the change of mass x theta, so theta changes by viscosity x its Laplacian and nothing
    else. Energy is not conserved: the kinetic energy that viscosity removes is not returned as heat, and the heat
    that diffuses is that of theta. Entropy is not conserved either. Mass is. The same viscosity gives the same
    function, so that the run loop compiles it once.
    """
    return _diffusion(float(viscosity))


@functools.lru_cache(maxsize=None)
def _diffusion(viscosity):
    def processes(state, t, config, planet, column):
        if state.water:
            raise ValueError("diffusion is for dry air, but the state carries water; give it water = ()")
        depth = state.z[:-1] - state.z[1:]
        p, T = pressure_temperature(state.mass, state.entropy, state.water, depth, planet)
        exner = (p / planet.p_ref)**(planet.r_dry / planet.cp_dry)
        momentum = []
        for u, shift in zip(state.wind, config.geometry.shifts, strict=True):
            momentum.append(_laplacian(u, face_mean(state.mass, shift), face_mean(depth, shift), viscosity, config))
        force_w = _w_laplacian(state.w, state.mass, depth, viscosity, config)
        warming = planet.cp_dry * exner * _laplacian(T / exner, state.mass, depth, viscosity, config)
        energy = _work(state, momentum, force_w, config) + warming
        return Sources.zero(state)._replace(momentum=tuple(momentum), energy=energy, force_w=force_w)

    return processes


def front(state, config, planet, *, theta=300.):
    """The furthest x (m from the middle of the slice) where theta - ``theta`` = -1 K in the lowest layer."""
    depth = np.asarray(state.z[-2] - state.z[-1])
    mass, entropy = np.asarray(state.mass[-1]), np.asarray(state.entropy[-1])
    p, T = pressure_temperature(mass, entropy, tuple(np.asarray(q[-1]) for q in state.water), depth, planet)
    excess = (T * (p / planet.p_ref)**(-planet.r_dry / planet.cp_dry) - theta)[0]
    nx = config.shape[2]
    x = (np.arange(nx) + .5) * config.spacing - .5 * nx * config.spacing
    cold = np.flatnonzero(excess < -1.)
    if cold.size == 0 or cold[-1] == nx - 1:
        raise ValueError(f"no front: theta - {theta} K crosses -1 K nowhere in the lowest layer (its minimum is "
                         f"{excess.min():.3g} K, at the last cell {excess[-1]:.3g} K)")
    i = cold[-1]
    return float(x[i] + config.spacing * (-1. - excess[i]) / (excess[i + 1] - excess[i]))
