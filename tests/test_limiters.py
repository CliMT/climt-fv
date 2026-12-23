import numpy as np

from climt_fv import limiters as L
from climt_fv.reconstruct import HALO, edge_pairs
from tests.reference import limiters as R

rng = np.random.default_rng(0)


def _random_cells(n=400, seed=0):
    g = np.random.default_rng(seed)
    qbar = g.standard_normal(n)
    return qbar, qbar + g.standard_normal(n), qbar + g.standard_normal(n)


def test_matches_reference():
    qbar, qL, qR = _random_cells()
    # measured max rel err 0.0 (all four functions)
    np.testing.assert_allclose(L.parabola_minimum(qbar, qL, qR), R.parabola_minimum_ref(qbar, qL, qR), rtol=1e-13)
    for f, fr in [(L.positive_parabola, R.positive_parabola_ref), (L.ppm_monotone, R.ppm_monotone_ref)]:
        for a, b in zip(f(qbar, qL, qR), fr(qbar, qL, qR)):
            np.testing.assert_allclose(a, b, rtol=1e-13)  # measured 0.0
    q = rng.standard_normal(40 + 2 * HALO)
    eL, eR = edge_pairs(q, "upwind5")
    eL, eR = eL + 0.3 * rng.standard_normal(40), eR + 0.3 * rng.standard_normal(40)
    for a, b in zip(L.clip_edges_to_neighbours(q, eL, eR), R.clip_edges_to_neighbours_ref(q, eL, eR)):
        np.testing.assert_allclose(a, b, rtol=1e-13)  # measured 0.0


def test_positive_parabola_properties():
    g = np.random.default_rng(1)
    qbar = np.abs(g.standard_normal(2000))
    qL, qR = qbar + g.standard_normal(2000), qbar + g.standard_normal(2000)
    before = L.parabola_minimum(qbar, qL, qR)
    nL, nR = L.positive_parabola(qbar, qL, qR)
    after = L.parabola_minimum(qbar, nL, nR)
    assert np.all(after >= -1e-15 * qbar.max())  # measured min -2.4e-16 * max(qbar)
    keep = before >= 0
    assert keep.any() and (~keep).any()
    assert np.array_equal(nL[keep], qL[keep]) and np.array_equal(nR[keep], qR[keep])


def test_zero_cell_stays_zero():
    qbar, qL, qR = np.zeros(2), np.array([0.0, -1.0]), np.array([0.0, 1.0])
    nL, nR = L.positive_parabola(qbar, qL, qR)
    assert np.array_equal(nL, [0.0, 0.0]) and np.array_equal(nR, [0.0, 0.0])


def test_ppm_monotone_no_new_extrema():
    g = np.random.default_rng(2)
    n = 300
    q = np.concatenate([(g.random(n // 2) > 0.5).astype(float), g.standard_normal(n - n // 2)])
    q = np.pad(q, HALO, mode="edge")
    qL, qR = L.apply_limiter(q, *edge_pairs(q, "upwind5"), "monotone")
    qbar = q[HALO:-HALO]
    xi = np.linspace(0.0, 1.0, 101)[:, None]
    dq, q6 = qR - qL, 6 * (qbar - 0.5 * (qL + qR))
    par = qL + xi * (dq + q6 * (1 - xi))
    lo = np.minimum(np.minimum(q[HALO - 1 : -HALO - 1], qbar), q[HALO + 1 : len(q) - HALO + 1])
    hi = np.maximum(np.maximum(q[HALO - 1 : -HALO - 1], qbar), q[HALO + 1 : len(q) - HALO + 1])
    assert np.all(par >= lo - 1e-14) and np.all(par <= hi + 1e-14)  # measured max overshoot 1.1e-16


def test_extremum_flattened():
    q = np.pad(np.array([0.0, 1.0, 3.0, 1.0, 0.0]), HALO, mode="edge")
    qL, qR = L.apply_limiter(q, *edge_pairs(q, "upwind5"), "monotone")
    assert qL[2] == qR[2] == 3.0


def test_smooth_monotone_untouched():
    q = np.linspace(0.0, 1.0, 20 + 2 * HALO)
    eL, eR = edge_pairs(q, "upwind5")
    qbar = q[HALO:-HALO]
    nL, nR = L.apply_limiter(q, eL, eR, "monotone")
    np.testing.assert_allclose(nL, eL, rtol=1e-14)  # measured max rel change 0.0
    np.testing.assert_allclose(nR, eR, rtol=1e-14)  # measured max rel change 0.0
    assert np.array_equal(L.apply_limiter(q, eL, eR, None)[0], eL) and qbar.size == 20
