"""Random states of the hydrostatic model on the sphere and the rate of their energy, shared by its tests."""

import numpy as np

from climt_fv import angular_momentum as am
from climt_fv.dycore.sphere import SphereColumn, SphereConfig, air, from_winds, rows_of, winds
from climt_fv.dycore.thermo import gibbs, per_water
from climt_fv.planet import Planet

PLANET = Planet.earth()


def random_state(levels=6, rows=10, columns=12, *, water=0, seed=0, wind=30., **options):
    """(config, state, column): noise at the grid scale in every field, over random ground, in layers of uneven mass."""
    config, k = SphereConfig(levels, rows, columns, **options), np.random.default_rng(seed)
    shares = (k.random(levels) + .5)[:, None, None]
    shares = shares / shares.sum()
    ground = 1500 * k.random((rows, columns))
    column = SphereColumn(1e4, shares, ground)
    mass = shares * (9e4 / PLANET.g0 * np.exp(-ground / 8000)) * (1 + .05 * k.standard_normal((rows, columns)))
    mass = mass * (1 + .05 * k.standard_normal(config.shape))
    u = wind * k.standard_normal(config.shape)
    v = wind * k.standard_normal((levels, rows - 1, columns))
    T = 260 * (1 + .05 * k.standard_normal(config.shape))
    waters = tuple(mass * .02 * k.random(config.shape) for _ in range(water))
    return config, from_winds(mass, u, v, T, waters, config, PLANET, column), column


def energy_rate(state, rates, config, column):
    """(rate of the total energy, sum of the sizes of its parts), by the chain rule: at balanced heights the energy does
    not change with the heights."""
    at, rows = air(state, PLANET, column), rows_of(config, PLANET)
    u, v = winds(state, config, PLANET)
    M_v = am.v_mass(state.mass * rows.area)
    dM = rates.mass * rows.area
    # d(M a) = R d(M u) + omega R^2 dM and d(M u^2 / 2) = u d(M u) - u^2 / 2 dM
    d_mu = rates.angular_momentum * rows.area / rows.R - PLANET.omega * rows.R * am.u_mass(dM)
    g_dry, *g_water = gibbs(at.T, at.p, PLANET)
    parts = [u * d_mu, -.5 * u**2 * am.u_mass(dM), M_v * v * rates.v, .5 * v**2 * am.v_mass(dM),
             (PLANET.g0 * .5 * (at.z[1:] + at.z[:-1]) + g_dry) * dM, at.T * rates.entropy * rows.area]
    parts += [(g - g_dry) * w * rows.area for g, w in zip(per_water(*g_water, rates.water), rates.water, strict=True)]
    return sum(p.sum() for p in parts), sum(abs(p).sum() for p in parts)
