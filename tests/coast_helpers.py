"""Land masks for the tests of coasts."""

import numpy as np

TOPOLOGIES = {"closed": (False, False), "channel": (True, False), "periodic": (True, True)}  # periodic in x, in y


def random_coast(shape=(9, 11), wet=0.7, seed=1):
    """Cells that are wet with the probability ``wet``."""
    return np.random.default_rng(seed).random(shape) < wet


def with_land_edge(ny, nx):
    """A mask of (ny + 1, nx + 1) cells whose last row and column are land.

    On a doubly periodic grid it makes a closed basin of ny by nx cells, whose faces are where a bounded grid of that
    size has them: face 0 and face nx both touch the land column."""
    wet = np.zeros((ny + 1, nx + 1), bool)
    wet[:ny, :nx] = True
    return wet
