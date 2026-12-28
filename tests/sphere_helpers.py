"""Random states of shallow water on the sphere, shared by its tests."""

import numpy as np

from climt_fv.planet import Planet
from climt_fv.shallow_water.sphere import SphereConfig, from_winds

PLANET = Planet.earth()


def random_state(rows=10, columns=None, *, seed=0, wind=30., **options):
    """(config, state, ground): noise at the grid scale, with ground below it."""
    config, random = SphereConfig(rows, columns, **options), np.random.default_rng(seed)
    shape = (config.rows, config.columns)
    h = 3000 * (1 + .1 * random.standard_normal(shape))
    u, v = wind * random.standard_normal(shape), wind * random.standard_normal((config.rows - 1, config.columns))
    return config, from_winds(h, u, v, config, PLANET), 500 * random.random(shape)


def closure(*parts):
    """The sum of all parts over the sum of their sizes."""
    return abs(sum(p.sum() for p in parts)) / sum(abs(p).sum() for p in parts)


def hot_jupiter(rows, seed):
    """(config, planet, state): eddies of about 1500 m/s on HD 209458b, those of the prototype's stability runs
    (docs/superpowers/specs/evidence/2026-12-23-horizontal-grids/measure.py)."""
    config, planet = SphereConfig(rows), PLANET._replace(radius=9.44e7, omega=2.06e-5, g0=10.)
    speed, sound = 1500., 2400.

    def waves(x, seed):
        random = np.random.default_rng(seed)
        k = random.standard_normal((6, 3))
        k *= 3 / np.linalg.norm(k, axis=1, keepdims=True)
        phase = x @ k.T + 2 * np.pi * random.random(6)
        return np.sin(phase).sum(-1) / 6**.5, np.cos(phase) @ k / 6**.5

    def points(lat, lon):
        lat, lon = np.meshgrid(lat, lon, indexing="ij")
        x = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
        east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
        return x, east, np.cross(x, east)

    def wind(x):
        stream, potential = waves(x, seed)[1], waves(x, seed + 1000)[1]
        potential = potential - (potential * x).sum(-1, keepdims=True) * x
        return speed / 3 * (np.cross(x, stream) + .1 * potential) + speed * np.cross([0., 0., 1.], x)

    x, *_ = points(config.latitudes, config.longitudes)
    west, east, _ = points(config.latitudes, config.longitudes - np.pi / config.columns)
    edge, _, north = points(config.latitude_edges, config.longitudes)
    tilt = (2 * planet.radius * planet.omega + speed) * speed / sound**2
    h = sound**2 / planet.g0 * (1 + tilt * (1 / 6 - .5 * x[..., 2]**2) + .02 * waves(x, seed + 2000)[0])
    return config, planet, from_winds(h, (wind(west) * east).sum(-1), (wind(edge) * north).sum(-1), config, planet)
