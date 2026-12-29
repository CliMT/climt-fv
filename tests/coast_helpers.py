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


def embed(a, shape, fill):
    """``a`` in the lower corner of an array of ``shape`` (its last two axes) that is ``fill`` elsewhere."""
    out = np.full((*a.shape[:-2], *shape), float(fill))
    out[..., :a.shape[-2], :a.shape[-1]] = a
    return out


def random_fields(shape, periodic_x, periodic_y, seed=6, layers=2):
    """Normal random numbers on a C grid: h and p at cells, u and U, v and V on faces, q at corners."""
    ny, nx = shape
    nyv, nxu = ny + (not periodic_y), nx + (not periodic_x)
    shapes = {"h": (ny, nx), "p": (ny, nx), "u": (ny, nxu), "U": (ny, nxu), "v": (nyv, nx), "V": (nyv, nx),
              "q": (nyv, nxu)}
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=(layers, *s)) for name, s in shapes.items()}
