"""States for the dycore's tests."""

import numpy as np

from climt_fv.dycore.config import behind
from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.sources import Sources
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma

P_TOP = 3.7e4       # pressure at the lid, Pa
P_GROUND = 1e5      # pressure at the ground before the noise, Pa


def rotated(c):
    """c, on n x n hexagons, turned by 60 degrees about the origin: the value at index (y, x) moves to (x + y, -y)."""
    n = c.shape[-1]
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    out = np.empty_like(c)
    out[..., (x + y) % n, (-y) % n] = c
    return out


def rotated_faces(faces, shifts):
    """Values on the faces of the hexagons' three directions, turned as by :func:`rotated`; they change sign with the
    direction, as a wind or a flux does.

    The rotation turns direction 0 into 1, 1 into 2 and 2 into the reverse of 0. A face along a reversed direction
    belongs to the cell at its other end."""
    return (-behind(rotated(faces[2]), shifts[0]), rotated(faces[0]), rotated(faces[1]))


def resting_state(config, planet, q=()):
    """(state, column): isothermal air at rest and in balance over flat ground, in layers of equal mass.

    ``q`` holds the mass fractions of the waters; they broadcast to the config's shape.
    """
    nz = config.shape[0]
    interfaces = np.linspace(P_TOP, P_GROUND, nz + 1)[:, None, None]
    zero = np.zeros(config.shape)
    mass = np.diff(interfaces, axis=0) / planet.g0 + zero
    water = tuple(mass * fraction for fraction in q)
    entropy = mass * sigma(288., .5 * (interfaces[1:] + interfaces[:-1]), mass, water, planet)
    column = Column(P_TOP, np.full((nz, 1, 1), 1 / nz))
    z = balanced_heights(mass, entropy, water, 0., planet, column)
    return DycoreState(tuple(zero for _ in config.geometry.shifts), mass, entropy, water, z, zero), column


def rough_state(config, planet, species, hills=0., seed=0):
    """(state, column): NumPy arrays far from balance and rest, the same for the same ``seed``.

    Layers of equal shares, their masses uneven by 2 %. T falls in ln p from 320 K at 1e5 Pa to 220 K at 3.7e4 Pa,
    with 3 K of noise; winds are up to 8 m/s; q is 0.02 within 30 % and the condensate up to 2e-3. The ground is
    a smooth periodic hill from 0 to ``hills`` m. A non-hydrostatic state has w up to 5 m/s and every interface but
    the ground moved by up to 20 m from balance; a hydrostatic one has w = 0 and is balanced.
    """
    nz, ny, nx = config.shape
    rng = np.random.default_rng(seed)

    def noise(amplitude, shape=config.shape):
        return rng.uniform(-amplitude, amplitude, shape)

    shares = np.full((nz, 1, 1), 1 / nz)
    column = Column(P_TOP, shares)
    mass = shares * (P_GROUND - P_TOP) / planet.g0 * (1 + noise(.02))
    interfaces = P_TOP + np.arange(nz + 1) * (P_GROUND - P_TOP) / nz
    p = (.5 * (interfaces[1:] + interfaces[:-1]))[:, None, None]
    T = 220. + 100. * np.log(p / P_TOP) / np.log(P_GROUND / P_TOP) + noise(3.)
    q = .02 * (1 + noise(.3))
    condensate = rng.uniform(0., 2e-3, config.shape)
    water = (mass * q, mass * condensate)[:species]
    entropy = mass * sigma(T, p, mass, water, planet)

    ground = np.sin(np.pi * np.arange(nx) / nx)**2 + np.sin(np.pi * np.arange(ny) / ny)[:, None]**2
    ground = hills * ground / max(ground.max(), 1.)
    z = balanced_heights(mass, entropy, water, ground, planet, column)
    wind = tuple(noise(8.) for _ in config.geometry.shifts)
    if not config.hydrostatic:
        w = noise(5.)
        z = z + np.concatenate([noise(20.), np.zeros((1, ny, nx))])
    else:
        w = np.zeros(config.shape)
    return DycoreState(wind, mass, entropy, water, z, w), column


def held_source(state, seed=1):
    """Random mass, water, momentum, energy and force on w, the same for every call."""
    rng = np.random.default_rng(seed)

    def noise(amplitude):
        return rng.uniform(-amplitude, amplitude, state.mass.shape)

    water = tuple(noise(2e-5) for _ in state.water)
    return Sources(noise(1e-3), water, tuple(noise(1e-2) for _ in state.wind), noise(100.), noise(1e-2))
