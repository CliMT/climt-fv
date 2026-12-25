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
