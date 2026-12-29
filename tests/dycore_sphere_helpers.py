"""Random states of the hydrostatic model on the sphere and the rate of their energy, shared by its tests."""

import numpy as np

from climt_fv import angular_momentum as am
from climt_fv.dycore.sources import Sources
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


def with_water(state, config, column, *shares):
    """``state`` with the waters of these shares of the mass, at the same winds and temperatures."""
    water = tuple(share * state.mass for share in shares)
    return from_winds(state.mass, *winds(state, config, PLANET), air(state, PLANET, column).T, water, config, PLANET,
                      column)


def random_sources(state, seed=1):
    """Sources of either sign in every layer and on every face: 1e-3 kg/m2/s, 1e6 kg/s2, 1 N/m2 and 1000 W/m2."""
    k = np.random.default_rng(seed)

    def noise(size, like):
        return size * k.standard_normal(np.shape(like))

    return Sources(noise(1e-3, state.mass), tuple(noise(1e-3, water) for water in state.water),
                   (noise(1e6, state.mass), noise(1., state.v)), noise(1e3, state.mass), 0.,
                   noise(1e-3, state.tracers) if len(state.tracers) else ())


def over_the_poles(rows, W, levels=4, **options):
    """(config, planet, column, state): air that turns as a solid at W about an axis in the plane of the equator, on a
    planet that does not turn. Exact and steady: the temperature is the same on every pressure surface, so the wind that
    is the same at all heights is balanced if the ground's pressure balances it. Vapour is uniform on the surfaces."""
    config, planet = SphereConfig(levels, rows, **options), PLANET._replace(omega=0.)
    lat, lon = config.latitudes[:, None], config.longitudes[None]
    u = -W * np.sin(lat) * np.cos(lon - np.pi / config.columns)
    v = W * np.sin(lon) * np.ones((rows - 1, 1))
    lapse, T_0 = .0065, 288.
    half = .5 * W**2 * (1 - (np.cos(lat) * np.cos(lon))**2)
    p_s = 1e5 * (1 + lapse * half / planet.g0 / T_0)**(planet.g0 / planet.r_dry / lapse)
    share = np.linspace(0, 1, levels + 1)[:, None, None]
    p_i = 1e4 + share * (p_s - 1e4)
    p, mass = .5 * (p_i[1:] + p_i[:-1]), np.diff(p_i, axis=0) / planet.g0
    q = .015 * (p / 1e5)**3
    T = np.maximum(T_0 * (p / 1e5)**(planet.r_dry * lapse / planet.g0), 210.)
    T = T / (1 + (planet.r_vap / planet.r_dry - 1) * q)
    column = SphereColumn(1e4, np.diff(share, axis=0), 0.)
    wind = [np.broadcast_to(q, (levels, *q.shape)) for q in (u, v)]
    return config, planet, column, from_winds(mass, *wind, T, (q * mass,), config, planet, column)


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
