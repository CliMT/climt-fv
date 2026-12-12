import numpy as np
import pytest

from climt_fv.reconstruct import HALO, _weno3_pair, edge_pairs
from tests.helpers import cell_means
from tests.reference.recon import edge_pairs_ref, weno_ref

VARIANTS = [("weno5js", {"eps": 1e-6}), ("weno5z", {"p": 1}), ("weno5z", {"p": 2})]


def _periodic(q):
    return np.concatenate([q[-HALO:], q, q[:HALO]])


def test_matches_reference():
    rng = np.random.default_rng(0)
    q = np.concatenate([rng.standard_normal(15), np.zeros(5), np.ones(6), np.linspace(0, 1, 6)])
    for scheme, kw in VARIANTS:
        got = edge_pairs(q, scheme, **kw)
        ref = edge_pairs_ref(q, scheme, **kw)
        np.testing.assert_allclose(got[0], ref[0], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(got[1], ref[1], rtol=1e-13, atol=1e-15)


def test_weno3_matches_reference():
    q = np.random.default_rng(5).standard_normal(26)
    for kind, kw in [("js", {"eps": 1e-6, "p": 2}), ("z", {"eps": 1e-40, "p": 1}), ("z", {"eps": 1e-40, "p": 2})]:
        got = _weno3_pair(q, axis=-1, kind=kind, **kw)
        ref = weno_ref(q, kind, kw["eps"], kw["p"], order=3)
        np.testing.assert_allclose(got[0], ref[0], rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(got[1], ref[1], rtol=1e-13, atol=1e-15)


def _orders(F, scheme, kw, Ns=(64, 128, 256)):
    errs = []
    for N in Ns:
        edges = np.linspace(0.0, 1.0, N + 1)
        q = cell_means(F, edges)
        qL, qR = edge_pairs(_periodic(q), scheme, **kw)
        errs.append(max(np.max(np.abs(qR - F(edges[1:]))), np.max(np.abs(qL - F(edges[:-1])))))
    return [np.log2(errs[k] / errs[k + 1]) for k in range(len(errs) - 1)]


@pytest.mark.parametrize("scheme,kw", [("weno5js", {"eps": 1e-6}), ("weno5z", {})])
def test_convergence_smooth(scheme, kw):
    orders = _orders(lambda x: np.sin(2 * np.pi * x), scheme, kw)
    assert min(orders) >= 4.8, orders  # measured: js 5.00, 5.00; z 5.00, 5.00


def test_critical_point_order():
    # Henrick et al. (2005) test function, rescaled to period 1.
    def F(x):
        return np.sin(2 * np.pi * x - np.sin(2 * np.pi * x) / np.pi)

    oz = _orders(F, "weno5z", {"p": 2})
    assert min(oz) >= 4.5, oz  # measured 4.98, 5.00; js eps=1e-6: 4.54, 4.66
    print("weno5js eps=1e-6 critical-point orders:", _orders(F, "weno5js", {"eps": 1e-6}))


def test_equal_betas_reproduce_upwind5():
    q = np.linspace(-2.0, 5.0, 20)
    got, want = edge_pairs(q, "weno5z"), edge_pairs(q, "upwind5")
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=0, atol=1e-14 * np.max(np.abs(q)))


def test_weno3_linear_weights_are_upwind3():
    q = np.linspace(-2.0, 5.0, 20)
    want = edge_pairs(q, "upwind3")
    for kind, eps in [("js", 1e-6), ("z", 1e-40)]:
        got = _weno3_pair(q, axis=-1, kind=kind, eps=eps, p=2)
        for g, w in zip(got, want):
            np.testing.assert_allclose(g, w, rtol=0, atol=1e-14 * np.max(np.abs(q)))


def test_weno5z_is_scale_invariant():
    q = np.repeat(np.random.default_rng(2).integers(0, 4, 8).astype(float), 4)
    for p in (1, 2):
        a = edge_pairs(1e-5 * q, "weno5z", p=p)
        b = edge_pairs(q, "weno5z", p=p)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, 1e-5 * y, rtol=1e-12, atol=1e-30)


def test_weno5js_requires_eps():
    with pytest.raises(ValueError):
        edge_pairs(np.zeros(12), "weno5js")


def test_weno5z_rejects_bad_p():
    with pytest.raises(ValueError):
        edge_pairs(np.zeros(12), "weno5z", p=3)


@pytest.mark.parametrize("value", [0.0, 3.0])
def test_zero_and_constant_fields_finite(value):
    q = np.full(20, value)
    outs = [edge_pairs(q, s, **kw) for s, kw in VARIANTS]
    outs += [_weno3_pair(q, axis=-1, kind=k, eps=e, p=2) for k, e in [("js", 1e-6), ("z", 1e-40)]]
    for pair in outs:
        for x in pair:
            assert np.all(np.isfinite(x))
            assert np.all(x == value)
