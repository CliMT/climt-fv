import numpy as np
import pytest

from climt_fv import reconstruct, stable_jump
from climt_fv.reconstruct import HALO, edge_pairs
from climt_fv.stencil import open_cells_from_closed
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


def jumps(q):
    """The plain differences on the faces along the last axis of a periodic axis."""
    return q - np.roll(q, 1, axis=-1)


def padded(q):
    return np.pad(q, [(0, 0)] * (q.ndim - 1) + [(HALO, HALO)], mode="wrap")


@pytest.mark.parametrize("periodic", (True, False))
def test_the_stable_jump_has_the_sign_of_the_plain_one_and_is_no_larger(periodic):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 5, 12))
    is_open = rng.random((5, 12)) < 0.8
    if not periodic:
        is_open[:, [0, -1]] = False
    J = stable_jump(x, is_open, axis=-1)
    assert np.all(J * x >= 0) and np.all(abs(J) <= abs(x)) and np.any(J != 0)
    np.testing.assert_array_equal(stable_jump(x.swapaxes(-1, -2), is_open.T, axis=-2), J.swapaxes(-1, -2))


def test_the_stable_jump_is_of_fifth_order():
    largest = []
    for n in (32, 64, 128):
        x = jumps(np.sin(2 * np.pi * np.arange(n) / n))
        J = stable_jump(x, True, axis=-1)
        unclipped = (J != 0) & (J != x)
        largest.append(abs(J[unclipped]).max())
    for coarse, fine in zip(largest, largest[1:]):
        assert 0.9 * 32 < coarse / fine < 1.1 * 32


def test_the_stable_jump_of_grid_noise():
    x = jumps((-1.0) ** np.arange(8))
    np.testing.assert_allclose(stable_jump(x, True, axis=-1), 16 / 30 * x, rtol=1e-15)


def test_nothing_beyond_a_closed_face_counts():
    rng = np.random.default_rng(3)
    n = 16
    closed = np.zeros(n, bool)
    closed[[4, 11]] = True                          # cells 4 to 10 lie beyond
    oc = open_cells_from_closed(closed, periodic=True)
    q = rng.standard_normal(n)
    changed = q.copy()
    changed[4:11] += 10.0 * rng.standard_normal(7)
    here = np.r_[11:16, 0:4]
    faces = np.r_[12:16, 0:4]
    J = [stable_jump(jumps(a), ~closed, axis=-1) for a in (q, changed)]
    np.testing.assert_array_equal(J[0][faces], J[1][faces])
    pairs = [edge_pairs(padded(a), "stable2", open_cells=oc) for a in (q, changed)]
    for a, b in zip(*pairs):
        np.testing.assert_array_equal(a[here], b[here])
    assert pairs[0][0][11] == q[11] and pairs[0][1][3] == q[3]     # on a closed face the value is the cell's


@pytest.mark.parametrize("n", (1, 2, 3, 4, 9))
def test_stable2_is_the_mean_less_half_the_stable_jump(n):
    q = np.random.default_rng(n).standard_normal((2, n))
    J = stable_jump(jumps(q), True, axis=-1)
    mean = 0.5 * (q + np.roll(q, 1, axis=-1))       # on the lower face of each cell
    for given in ({}, {"open_cells": open_cells_from_closed(np.zeros(n, bool), periodic=True)}):
        qL, qR = edge_pairs(padded(q), "stable2", **given)
        np.testing.assert_allclose(qL, mean + 0.5 * J, atol=1e-14)
        np.testing.assert_allclose(qR, np.roll(mean - 0.5 * J, -1, axis=-1), atol=1e-14)


def test_stable2_between_walls():
    """One wall at each end, and a channel one cell wide."""
    rng = np.random.default_rng(5)
    for n in (1, 2, 5):
        closed = np.zeros(n + 1, bool)
        closed[[0, -1]] = True
        q = rng.standard_normal(n)
        oc = open_cells_from_closed(closed, periodic=False)
        qL, qR = edge_pairs(np.pad(q, HALO, mode="edge"), "stable2", open_cells=oc)
        assert qL[0] == q[0] and qR[-1] == q[-1]
        x = np.r_[0.0, np.diff(q), 0.0]
        J = stable_jump(x, ~closed, axis=-1)
        np.testing.assert_allclose(qR[:-1], 0.5 * (q[:-1] + q[1:]) - 0.5 * J[1:-1], atol=1e-14)
        np.testing.assert_allclose(qL[1:], 0.5 * (q[:-1] + q[1:]) + 0.5 * J[1:-1], atol=1e-14)
