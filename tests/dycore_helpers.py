"""States for the dycore's tests."""

import numpy as np

from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import sigma

P_TOP = 3.7e4       # pressure at the lid, Pa
P_GROUND = 1e5      # pressure at the ground before the noise, Pa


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
    if config.nonhydrostatic:
        w = noise(5.)
        z = z + np.concatenate([noise(20.), np.zeros((1, ny, nx))])
    else:
        w = np.zeros(config.shape)
    return DycoreState(wind, mass, entropy, water, z, w), column


def hill_at_rest(config, planet, height=1000., half_width=1e4, p_top=2e4, T=288.):
    """(state, column): isothermal air at rest over a hill in the middle of a slice; NumPy arrays.

    The layers of a column have equal masses. The pressure at the ground is that of a hydrostatic isothermal
    atmosphere with 1e5 Pa at height 0, so nothing should move.
    """
    nz, ny, nx = config.shape
    length = nx * config.spacing
    x = (np.arange(nx) + .5) * config.spacing
    ground = np.broadcast_to(height / (1 + ((x - .5 * length) / half_width)**2), (ny, nx))
    p_ground = P_GROUND * np.exp(-planet.g0 * ground / (planet.r_dry * T))
    interfaces = p_top + np.linspace(0, 1, nz + 1)[:, None, None] * (p_ground - p_top)
    mass = np.diff(interfaces, axis=0) / planet.g0
    entropy = mass * sigma(T, .5 * (interfaces[1:] + interfaces[:-1]), mass, (), planet)
    column = Column(p_top, np.full((nz, 1, 1), 1 / nz))
    z = balanced_heights(mass, entropy, (), ground, planet, column)
    zero = np.zeros(config.shape)
    return DycoreState(tuple(zero for _ in config.geometry.shifts), mass, entropy, (), z, zero), column
