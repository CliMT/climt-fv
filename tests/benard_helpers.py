"""Random winds and states for the tests of the Boussinesq box (tests/test_benard_*.py)."""

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.benard import BoussinesqLedger, BoussinesqState, project


def random_wind(shape, seed=0):
    """Standard normal u, v (nz, ny, nx) and w (nz + 1, ny, nx), w 0 on the plates."""
    nz, ny, nx = shape
    rng = np.random.default_rng(seed)
    u, v = rng.standard_normal((2,) + shape)
    w = np.zeros((nz + 1, ny, nx))
    w[1:-1] = rng.standard_normal((nz - 1, ny, nx))
    return u, v, w


def random_state(config, seed=0):
    """A divergence-free random wind and standard normal b; q and the ledger are 0."""
    b = np.random.default_rng(seed + 100).standard_normal(config.shape)
    return BoussinesqState(*project(*random_wind(config.shape, seed), config), b, np.zeros(config.shape),
                           BoussinesqLedger(*np.zeros(len(BoussinesqLedger._fields))))


def on_jax(tree):
    """``tree`` as float64 JAX arrays; skips the test if JAX is missing."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    return tree_map(jax.numpy.asarray, tree)
