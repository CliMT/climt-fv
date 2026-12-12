import numpy as np
import pytest

from climt_fv import reconstruct
from climt_fv.reconstruct import HALO, edge_pairs
from tests.helpers import cell_means
from tests.reference.recon import edge_pairs_ref

LIN = {"upwind1": 1, "upwind3": 3, "upwind5": 5, "centred2": 2, "centred4": 4, "centred6": 6}


def test_halo():
    assert reconstruct.HALO == 3


@pytest.mark.parametrize("scheme", LIN)
def test_matches_reference(scheme):
    rng = np.random.default_rng(0)
    q = rng.standard_normal((4, 17 + 6))
    qL, qR = edge_pairs(q, scheme)
    assert qL.shape == qR.shape == (4, 17)
    for r in range(4):
        rl, rr = edge_pairs_ref(q[r], scheme)
        np.testing.assert_allclose(qL[r], rl, rtol=1e-13)
        np.testing.assert_allclose(qR[r], rr, rtol=1e-13)
    tL, tR = edge_pairs(q.T, scheme, axis=0)
    np.testing.assert_allclose(tL.T, qL, rtol=1e-13)
    np.testing.assert_allclose(tR.T, qR, rtol=1e-13)


@pytest.mark.parametrize("scheme", LIN)
def test_constant_field_reproduced(scheme):
    q = np.full((3, 10 + 6), 2.5)
    qL, qR = edge_pairs(q, scheme)
    np.testing.assert_allclose(qL, 2.5, rtol=1e-15, atol=0)
    np.testing.assert_allclose(qR, 2.5, rtol=1e-15, atol=0)


@pytest.mark.parametrize("scheme", ["centred2", "centred4", "centred6"])
def test_centred_edges_are_shared(scheme):
    q = np.random.default_rng(1).standard_normal((2, 12 + 6))
    qL, qR = edge_pairs(q, scheme)
    np.testing.assert_array_equal(qR[..., :-1], qL[..., 1:])


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        edge_pairs(np.zeros(10), "upwind7")


def _errors(scheme, N):
    edges = np.linspace(0.0, 1.0, N + 1)
    qbar = cell_means(lambda x: np.sin(2 * np.pi * x), edges)
    q = np.pad(qbar, HALO, mode="wrap")
    qL, qR = edge_pairs(q, scheme)
    exact = np.sin(2 * np.pi * edges)
    return max(np.max(np.abs(qR - exact[1:])), np.max(np.abs(qL - exact[:-1])))


@pytest.mark.parametrize("scheme,order", LIN.items())
def test_convergence_order(scheme, order):
    e = [_errors(scheme, N) for N in (64, 128, 256)]
    rates = np.log2(np.array(e[:-1]) / np.array(e[1:]))
    # measured: upwind1 1.0, upwind3 3.0, upwind5 5.0, centred2 2.0, centred4 4.0, centred6 6.0
    assert np.all(rates >= order - 0.1), rates


def test_ws2002_identity():
    q = np.random.default_rng(2).standard_normal(20 + 6)
    n = q.size - 2 * HALO
    uL, uR = edge_pairs(q, "upwind5")
    cL, cR = edge_pairs(q, "centred6")
    atol = 1e-14 * np.max(np.abs(q))
    # interior faces k = 1 .. n-1, padded index of cell k is HALO + k
    for k in range(1, n):
        j = HALO + k
        d = (q[j + 2] - 5 * q[j + 1] + 10 * q[j] - 10 * q[j - 1] + 5 * q[j - 2] - q[j - 3]) / 60
        face6 = cL[k]
        np.testing.assert_allclose(uR[k - 1], face6 - d, rtol=0, atol=atol)  # M > 0
        np.testing.assert_allclose(uL[k], face6 + d, rtol=0, atol=atol)  # M < 0
