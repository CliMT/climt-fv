"""JAX parity, vmap and gradients of FFSL mode 2 and the 1-D sweep."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import flux  # noqa: E402
from climt_fv.grids.cartesian import CartesianGrid  # noqa: E402
from climt_fv.reconstruct import HALO, edge_pairs  # noqa: E402
from climt_fv.transport import ffsl_sweep  # noqa: E402
from tests.helpers import check_vmap, numpy_vs_jax  # noqa: E402

N = 13


def _mode2_args(periodic, seed=0):
    rng = np.random.default_rng(seed)
    q = 1.0 + rng.random(N)
    m = 0.5 + rng.random(N)
    qL, qR = edge_pairs(np.pad(q, HALO, mode="wrap" if periodic else "edge"), "centred4")
    if periodic:
        F = rng.uniform(-3.0, 3.0, N)
    else:
        F = rng.uniform(-0.4, 0.4, N + 1)
        F[[0, -1]] = 0.0
    return q, np.asarray(qL), np.asarray(qR), m, F


@pytest.mark.parametrize("periodic", [True, False])
def test_parity_swept_flux_mass(periodic):
    numpy_vs_jax(flux.swept_flux_mass, _mode2_args(periodic),
                 {"periodic": periodic, "max_whole_cells": 6})


def test_vmap_swept_flux_mass():
    check_vmap(flux.swept_flux_mass, _mode2_args(True), {"periodic": True, "max_whole_cells": 6})


def _sweep_case(periodic, mode, seed=1):
    n = 16
    grid = CartesianGrid((n,), (0.5,), (periodic,))
    rng = np.random.default_rng(seed)
    m = (0.8 + 0.4 * rng.random(n)) * grid.cell_measure
    q = rng.random((2, n))
    k = np.arange(n if periodic else n + 1)
    if mode == 1:
        drive = (1.7 if periodic else 0.0) + 0.8 * np.sin(2 * np.pi * k / n)
    else:
        drive = np.mean(m) * ((1.5 if periodic else 0.0) + 0.6 * np.sin(2 * np.pi * k / n))
    if not periodic:
        drive[[0, -1]] = 0.0
    return grid, m, q, drive


def _sweep_fn(grid, mode, **kw):
    if mode == 1:
        return lambda m, q, c: ffsl_sweep(m, q, grid, -1, courant=c, **kw)
    return lambda m, q, F: ffsl_sweep(m, q, grid, -1, mass_flux=F, max_whole_cells=4, **kw)


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_parity_ffsl_sweep(mode, periodic):
    grid, m, q, drive = _sweep_case(periodic, mode)
    numpy_vs_jax(_sweep_fn(grid, mode), (m, q, drive), {})


@pytest.mark.parametrize("mode", [1, 2])
def test_vmap_ffsl_sweep(mode):
    grid, m, q, drive = _sweep_case(True, mode)
    check_vmap(_sweep_fn(grid, mode), (m, q[0], drive), {})


def _finite(tree):
    return all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(tree))


@pytest.mark.parametrize("limiter", ["positive", "monotone"])
@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_grad_finite_adversarial(mode, periodic, limiter):
    grid, m, q, drive = _sweep_case(periodic, mode)
    w = jnp.asarray(np.random.default_rng(2).random(q.shape))
    f = _sweep_fn(grid, mode, limiter=limiter)

    def loss(m_, q_, d_):
        m1, q1, _ = f(m_, q_, d_)
        return jnp.sum(w * q1) + jnp.sum(m1)

    grad = jax.grad(loss, argnums=(0, 1, 2))
    drives = [np.zeros_like(drive)]  # zero flux / zero Courant number
    if mode == 1 and periodic:
        drives += [np.full_like(drive, 2.0), np.full_like(drive, -1.0)]  # integer Courant numbers
    if mode == 2 and periodic:
        drives.append(np.roll(m, 1))  # exactly one upwind cell's mass at every face (α = 1)
    for d in drives:
        for q_ in (q, np.zeros_like(q)):  # q ≡ 0 as well
            g = grad(jnp.asarray(m), jnp.asarray(q_), jnp.asarray(d))
            assert _finite(g)
