import numpy as np
import pytest

from climt_fv import limiters as L
from climt_fv.flux import flux_divergence, swept_flux_courant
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


def _limited(q, limiter="colella_sekora"):
    return L.apply_limiter(q, *edge_pairs(q, "centred4"), limiter)


def _periodic(q):
    return np.concatenate([q[-HALO:], q, q[:HALO]])


ROWS = {
    "noise": np.random.default_rng(3).standard_normal(40 + 2 * HALO),
    "blocks": np.repeat(np.random.default_rng(4).random(10 + 2 * HALO), 4)[3 * HALO: 40 + 5 * HALO],
    "sine": np.sin(2 * np.pi * np.arange(40 + 2 * HALO) / 13),
}


@pytest.mark.parametrize("row", ROWS)
def test_colella_sekora_matches_reference(row):
    q = ROWS[row]
    eL, eR = edge_pairs(q, "centred4")
    limited = L.colella_sekora(q, eL, eR)
    assert not np.allclose(limited, (eL, eR), atol=1e-6)         # the row makes the limiter act
    for a, b in zip(limited, R.colella_sekora_ref(q, eL, eR)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)


def test_colella_sekora_along_another_axis():
    q = np.random.default_rng(5).standard_normal((40 + 2 * HALO, 3))
    eL, eR = edge_pairs(q, "centred4", axis=0)
    limited = L.apply_limiter(q, eL, eR, "colella_sekora", axis=0)
    for i in range(3):
        for a, b in zip(limited, _limited(q[:, i])):
            assert np.array_equal(a[:, i], b)


def test_colella_sekora_leaves_a_smooth_peak_alone():
    q = _periodic(np.cos(2 * np.pi * np.arange(32) / 32))
    np.testing.assert_allclose(_limited(q), edge_pairs(q, "centred4"), rtol=0, atol=1e-15)
    assert not np.allclose(_limited(q, "monotone"), edge_pairs(q, "centred4"), rtol=0, atol=1e-3)


def test_colella_sekora_treats_linear_functions_alike():
    q = ROWS["noise"]
    np.testing.assert_allclose(_limited(3 - 2 * q), 3 - 2 * np.stack(_limited(q)), rtol=0, atol=1e-13)


@pytest.mark.parametrize("left", (0., 1.))
def test_colella_sekora_beside_a_jump(left):
    q = np.pad(np.repeat([left, 1 - left], 8), HALO, mode="edge")
    qL, qR = _limited(q)
    assert np.array_equal(qL, q[HALO:-HALO]) and np.array_equal(qR, q[HALO:-HALO])


def test_colella_sekora_is_third_order_at_a_peak():
    def error(n):
        x = 2 * np.pi * np.arange(n + 1) / n
        start = q = -np.diff(np.cos(x)) / np.diff(x)
        for _ in range(2 * n):                                   # once around at Courant number 0.5
            flux = swept_flux_courant(q, *_limited(_periodic(q)), np.full(n, .5), 1., periodic=True)
            q = q - flux_divergence(flux, periodic=True)
        return np.max(abs(q - start))

    order = np.log2([error(32) / error(64), error(64) / error(128)])
    assert np.all(order > 2.8)                                   # measured 3.12, 3.06


def test_positive_for_the_smallest_values():
    """The square of 2.6e-200 underflows, so the parabola's fall below 0 would go unseen; such a cell becomes flat."""
    qbar, edge = np.array([0.2e-200, 1e-140]), np.array([1.5e-200, 7.5e-140])
    qL, qR = L.positive_parabola(qbar, edge, edge)
    assert qL[0] == qR[0] == qbar[0] and qL[1] == qR[1] > qbar[1]
    assert (R.parabola_minimum_ref(qbar, qL, qR) >= -1e-15 * qbar).all()


def test_no_tracers_with_a_limiter_each():
    q = np.zeros((0, 4 + 2 * HALO))
    edges = np.zeros((0, 4))
    assert [e.shape for e in L.apply_limiter(q, edges, edges, ())] == [(0, 4), (0, 4)]
