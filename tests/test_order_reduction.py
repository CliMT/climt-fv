import numpy as np
import pytest

from climt_fv.reconstruct import HALO, _weno3_pair, edge_pairs
from climt_fv.stencil import open_cells_from_closed
from tests.helpers import cell_means

ALL = [
    ("upwind1", {}), ("upwind3", {}), ("upwind5", {}),
    ("centred2", {}), ("centred4", {}), ("centred6", {}),
    ("weno5js", {"eps": 1e-6}), ("weno5z", {"p": 1}), ("weno5z", {"p": 2}),
]
IDS = ["u1", "u3", "u5", "c2", "c4", "c6", "js", "z1", "z2"]


def _walled(n):
    closed = np.zeros(n + 1, bool)
    closed[[0, -1]] = True
    return open_cells_from_closed(closed, periodic=False)


def _periodic_open(n):
    return open_cells_from_closed(np.zeros(n, bool), periodic=True)


def _q(n, seed=0, shape=(3,)):
    return np.random.default_rng(seed).standard_normal(shape + (n + 2 * HALO,))


def test_selection_table():
    n = 8
    q = _q(n)
    oc = _walled(n)
    # upwind5: per-cell orders 1/3/5/5/5/5/3/1
    orders = ["upwind1", "upwind3", "upwind5", "upwind5", "upwind5", "upwind5", "upwind3", "upwind1"]
    got = edge_pairs(q, "upwind5", open_cells=oc)
    for i, s in enumerate(orders):
        ref = edge_pairs(q, s)
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(g[..., i], r[..., i])
    # weno5z: upwind1 / weno3 / weno5
    got = edge_pairs(q, "weno5z", open_cells=oc)
    w5 = edge_pairs(q, "weno5z")
    w3 = _weno3_pair(q, axis=-1, kind="z", eps=1e-40, p=2)
    u1 = edge_pairs(q, "upwind1")
    refs = [u1, w3, w5, w5, w5, w5, w3, u1]
    for i, ref in enumerate(refs):
        for g, r in zip(got, ref):
            np.testing.assert_array_equal(g[..., i], r[..., i])
    # centred6: face orders [closed,2,4,6,6,6,4,2,closed]
    qL, qR = edge_pairs(q, "centred6", open_cells=oc)
    face_orders = [None, 2, 4, 6, 6, 6, 4, 2, None]
    for k, o in enumerate(face_orders):
        if o is None:
            continue
        fL, fR = edge_pairs(q, f"centred{o}")
        np.testing.assert_array_equal(qL[..., k], fL[..., k])
        np.testing.assert_array_equal(qR[..., k - 1], fR[..., k - 1])
    interior = q[..., HALO:-HALO]
    np.testing.assert_array_equal(qL[..., 0], interior[..., 0])
    np.testing.assert_array_equal(qR[..., -1], interior[..., -1])


@pytest.mark.parametrize("scheme,kw", ALL, ids=IDS)
def test_periodic_all_open_is_unchanged(scheme, kw):
    n = 11
    q = _q(n, seed=2)
    a = edge_pairs(q, scheme, open_cells=_periodic_open(n), **kw)
    b = edge_pairs(q, scheme, **kw)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("scheme", ["upwind3", "centred2", "centred4"])
def test_open_cells_never_promote(scheme):
    n = 11
    q = _q(n, seed=3)
    a = edge_pairs(q, scheme, open_cells=_periodic_open(n))
    b = edge_pairs(q, scheme)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def test_centred_sides_agree():
    n = 8
    q = _q(n, seed=4)
    qL, qR = edge_pairs(q, "centred6", open_cells=_walled(n))
    np.testing.assert_array_equal(qR[..., :-1], qL[..., 1:])


@pytest.mark.parametrize("scheme,kw", ALL, ids=IDS)
def test_halo_values_do_not_leak(scheme, kw):
    n = 9
    q = _q(n, seed=5)
    oc = _walled(n)
    q0, q1 = q.copy(), q.copy()
    q0[..., :HALO] = 0.0
    q0[..., -HALO:] = 0.0
    q1[..., :HALO] = 1e6
    q1[..., -HALO:] = 1e6
    a = edge_pairs(q0, scheme, open_cells=oc, **kw)
    b = edge_pairs(q1, scheme, open_cells=oc, **kw)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


def _channel_errors(scheme, N):
    edges = np.linspace(0.0, 1.0, N + 1)
    F = lambda x: np.cos(3 * x) + x**2  # noqa: E731
    qbar = cell_means(F, edges)
    q = np.pad(qbar, HALO, mode="edge")
    qL, qR = edge_pairs(q, scheme, open_cells=_walled(N))
    assert np.all(np.isfinite(qL)) and np.all(np.isfinite(qR))
    sl = slice(3, N - 3)
    eL = np.abs(qL[sl] - F(edges[:-1][sl])).max()
    eR = np.abs(qR[sl] - F(edges[1:][sl])).max()
    return max(eL, eR)


@pytest.mark.parametrize("scheme,nominal", [("upwind5", 5), ("centred6", 6), ("weno5z", 5)])
def test_channel_convergence(scheme, nominal):
    errs = [_channel_errors(scheme, N) for N in (64, 128, 256)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    # measured min order: upwind5 5.00, centred6 5.99, weno5z 5.00
    assert orders.min() >= nominal - 0.1, orders
