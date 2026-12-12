"""FFSL swept flux from geometric Courant numbers (spec §5.6.2, B4)."""

import numpy as np
import pytest

from climt_fv import flux
from climt_fv.limiters import positive_parabola
from climt_fv.reconstruct import HALO, edge_pairs
from tests.helpers import cell_means
from tests.reference.ffsl import swept_flux_ref

N = 13


def _edges(q, periodic, scheme="centred4"):
    pad = [(0, 0)] * (q.ndim - 1) + [(HALO, HALO)]
    qp = np.pad(q, pad, mode="wrap" if periodic else "edge")
    return edge_pairs(qp, scheme)


def test_matches_reference():
    rng = np.random.default_rng(0)
    q = 1.0 + rng.random(N)
    mu = 0.5 + rng.random(N)
    qL, qR = _edges(q, True)
    c = rng.uniform(-3.7, 3.7, N)
    F = flux.swept_flux_courant(q, qL, qR, c, mu, periodic=True)
    np.testing.assert_allclose(F, swept_flux_ref(q, qL, qR, c, mu, periodic=True), rtol=1e-13)
    qL, qR = _edges(q, False)
    cb = rng.uniform(-1.0, 1.0, N + 1)
    cb[0] = cb[-1] = 0.0
    F = flux.swept_flux_courant(q, qL, qR, cb, mu, periodic=False)
    np.testing.assert_allclose(F, swept_flux_ref(q, qL, qR, cb, mu, periodic=False), rtol=1e-13)


@pytest.mark.parametrize("n", [13, 32])
def test_matches_reference_all_block_levels(n):
    """Periodic |c| up to n − 1, so the whole-cell sums use every dyadic block
    level (blocks of 1, 2, 4, 8 cells for n = 13; up to 16 for n = 32)."""
    rng = np.random.default_rng(10 + n)
    q = 1.0 + rng.random(n)
    mu = 0.5 + rng.random(n)
    qL, qR = _edges(q, True)
    c = rng.uniform(-(n - 1), n - 1, n)
    whole = np.floor(np.abs(c)).astype(int)
    levels = (n - 1).bit_length()
    assert np.bitwise_or.reduce(whole) == 2**levels - 1  # every level is picked somewhere
    F = flux.swept_flux_courant(q, qL, qR, c, mu, periodic=True)
    np.testing.assert_allclose(F, swept_flux_ref(q, qL, qR, c, mu, periodic=True), rtol=1e-13)


def test_matches_reference_on_other_axis():
    rng = np.random.default_rng(1)
    q = 1.0 + rng.random((N, 2))
    mu = np.full((N, 1), 0.7)
    qL, qR = _edges(q.T, True)
    qL, qR = qL.T, qR.T
    c = rng.uniform(-2.5, 2.5, (N, 2))
    F = flux.swept_flux_courant(q, qL, qR, c, mu, axis=0, periodic=True)
    for m in range(2):
        ref = swept_flux_ref(q[:, m], qL[:, m], qR[:, m], c[:, m], mu[:, 0], periodic=True)
        np.testing.assert_allclose(F[:, m], ref, rtol=1e-13)


@pytest.mark.parametrize("c, shift", [(2.0, 2), (-3.0, -3)])
def test_integer_courant_is_exact_shift(c, shift):
    rng = np.random.default_rng(2)
    q = rng.random(N)
    qL, qR = _edges(q, True)
    F = flux.swept_flux_courant(q, qL, qR, np.full(N, c), np.ones(N), periodic=True)
    np.testing.assert_allclose(q - flux.flux_divergence(F, periodic=True), np.roll(q, shift),
                               rtol=0, atol=1e-14)


def _advect_error(n, c):
    edges = np.linspace(0.0, 1.0, n + 1)
    q = cell_means(lambda x: np.sin(2 * np.pi * x), edges)
    cc, mu = np.full(n, c), np.ones(n)
    for _ in range(n):
        qL, qR = _edges(q, True)
        q = q - flux.flux_divergence(flux.swept_flux_courant(q, qL, qR, cc, mu, periodic=True),
                                     periodic=True)
    exact = cell_means(lambda x: np.sin(2 * np.pi * (x - c)), edges)
    return np.mean(np.abs(q - exact))


@pytest.mark.parametrize("c", [0.4, 2.7])
def test_ffsl_convergence(c):
    errs = [_advect_error(n, c) for n in (64, 128, 256)]
    order = np.log2(errs[1] / errs[2])
    assert order >= 2.8, (errs, order)  # measured 3.005 (c=0.4), 3.008 (c=2.7)


def test_zero_courant_zero_flux():
    q = np.random.default_rng(3).random(N)
    qL, qR = _edges(q, True)
    F = flux.swept_flux_courant(q, qL, qR, np.zeros(N), np.ones(N), periodic=True)
    assert np.all(F == 0.0)
    qL, qR = _edges(q, False)
    F = flux.swept_flux_courant(q, qL, qR, np.zeros(N + 1), np.ones(N), periodic=False)
    assert np.all(F == 0.0)


def test_bounded_end_faces_zero():
    q = np.random.default_rng(4).random(N)
    qL, qR = _edges(q, False)
    c = np.full(N + 1, 0.5)
    c[::2] = -0.4
    F = flux.swept_flux_courant(q, qL, qR, c, np.ones(N), periodic=False)
    assert F.shape == (N + 1,)
    assert F[0] == 0.0 and F[-1] == 0.0
    assert np.all(F[1:-1] != 0.0)


def test_check_courant_raises():
    n = 8
    with pytest.raises(ValueError):
        flux.check_courant(np.full(n, float(n)), periodic=True)
    c = np.zeros(n)
    c[4] = 1.2  # c_4 - c_3 = 1.2: divergence empties cell 3
    with pytest.raises(ValueError):
        flux.check_courant(c, periodic=True)
    cb = np.zeros(n + 1)
    cb[3] = 1.0
    with pytest.raises(ValueError):
        flux.check_courant(cb, periodic=False)
    cb = np.zeros(n + 1)
    cb[3], cb[2] = 0.6, -0.5  # cell 2 drained through both faces
    with pytest.raises(ValueError):
        flux.check_courant(cb, periodic=False)
    cb = np.zeros(n + 1)
    cb[0] = 0.1
    with pytest.raises(ValueError):
        flux.check_courant(cb, periodic=False)
    for bad in (np.nan, np.inf):  # NaN passes every comparison above
        with pytest.raises(ValueError, match="finite"):
            flux.check_courant(np.where(np.arange(n) == 3, bad, 0.0), periodic=True)
        with pytest.raises(ValueError, match="finite"):
            flux.check_courant(np.where(np.arange(n + 1) == 3, bad, 0.0), periodic=False)

    # Convergence c_i = 2.5, c_{i+1} = 1.3 does not raise and stays positive and bounded.
    c = np.full(n, 2.5)
    c[4:] = 1.3
    c[0] = 1.9  # smooth the cyclic wrap so it is not a divergence ≥ 1 either
    flux.check_courant(c, periodic=True)
    q = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(n) / n)
    m = np.ones(n)
    qL, qR = _edges(q, True, "upwind1")
    Fm = flux.swept_flux_courant(m, m, m, c, np.ones(n), periodic=True)
    Fmq = flux.swept_flux_courant(q, qL, qR, c, m, periodic=True)
    m_new = m - flux.flux_divergence(Fm, periodic=True)
    q_new = (m * q - flux.flux_divergence(Fmq, periodic=True)) / m_new
    np.testing.assert_allclose(np.sum(m_new * q_new), np.sum(m * q), rtol=1e-14)
    assert np.all(m_new > 0)
    tol = 1e-13 * (q.max() - q.min())
    # measured q_new in [0.5, 1.3975], m_new min 0.4 for initial range [0.5, 1.5]
    assert np.all(q_new >= q.min() - tol) and np.all(q_new <= q.max() + tol)


def test_bounded_courant_near_one():
    rng = np.random.default_rng(5)
    q = 1.0 + rng.random(N)
    mu = 0.5 + rng.random(N)
    qL, qR = positive_parabola(q, *_edges(q, False))
    c = np.zeros(N + 1)
    c[1] = 0.999
    F = flux.swept_flux_courant(q, qL, qR, c, mu, periodic=False)
    qhat = flux.parabola_mean(q[0], qL[0], qR[0], 0.999, True)
    np.testing.assert_allclose(F[1], 0.999 * mu[0] * qhat, rtol=1e-14)
    assert np.all(np.isfinite(F)) and F[0] == 0.0 and F[-1] == 0.0


def test_parabola_mean_limits():
    qbar, qL, qR = 1.3, 0.7, 2.1
    # α = 1 recovers the cell mean from either end; α → 0 the edge value
    assert np.isclose(flux.parabola_mean(qbar, qL, qR, 1.0, True), qbar, rtol=1e-14)
    assert np.isclose(flux.parabola_mean(qbar, qL, qR, 1.0, False), qbar, rtol=1e-14)
    assert flux.parabola_mean(qbar, qL, qR, 0.0, True) == qR
    assert flux.parabola_mean(qbar, qL, qR, 0.0, False) == qL
