"""Vertical FFSL sweep and the 3-D split step (spec §5.6.2 mode 2, §5.7.2, §5.7.3; E2)."""

import numpy as np
import pytest

from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.grids.latlon import LatLonGrid
from climt_fv.transport import split_sweeps, vertical_ffsl


def _flux_from_courant(m, c):
    """Mass flux (per step) on the n+1 faces of a column with masses m whose
    departure point in index space is k − c_k: the mass between the departure
    point and face k, signed like c. End faces are 0."""
    n = m.size
    S = np.concatenate([[0.0], np.cumsum(m)])

    def P(x):  # mass below the index-space position x in [0, n]
        i = np.minimum(np.floor(x).astype(int), n - 1)
        return S[i] + (x - i) * m[i]

    k = np.arange(n + 1)
    F = P(k.astype(float)) - P(k - c)
    F[[0, -1]] = 0.0
    return F


def _column_case(seed, n=20):
    """Random masses and a divergent index-space Courant profile
    c_k = ±cmax·sin(2πk/n), cmax in [2.2, 2.5]: 0 at both walls and with
    |c_{k+1} − c_k| ≤ 2.5·2π/20 < 1, so departure points stay ordered."""
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.5, 2.0, n)
    k = np.arange(n + 1)
    c = rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 2.5) * np.sin(2 * np.pi * k / n)
    c[[0, -1]] = 0.0
    return m, _flux_from_courant(m, c), c


def test_vertical_uniform_q():
    """E2: random positive column masses, divergent fluxes with |c| up to 2.5,
    max_whole_cells=3: q ≡ 0.7 stays uniform and Σ mass is conserved."""
    grid = CartesianGrid((20,), (1.0,), (False,))
    for seed in range(20):
        m, F, c = _column_case(seed)
        assert np.abs(c).max() > 2.0
        for limiter in (None, "positive", "monotone"):
            m1, q1 = vertical_ffsl(m, np.full(20, 0.7), grid, F, axis=-1, limiter=limiter,
                                   max_whole_cells=3)
            # measured: max |q − 0.7| = 1.2e-15, mass rel. err 3.3e-16
            np.testing.assert_allclose(q1, 0.7, rtol=0, atol=1e-13)
            np.testing.assert_allclose(m1.sum(), m.sum(), rtol=1e-13)
            assert np.all(m1 > 0)


def test_vertical_bounds_and_positivity():
    grid = CartesianGrid((20,), (1.0,), (False,))
    q0 = np.where((np.arange(20) > 5) & (np.arange(20) < 12), 1.0, 0.0)
    for seed in range(20):
        m, F, _ = _column_case(seed)
        _, qm = vertical_ffsl(m, q0, grid, F, axis=-1, limiter="monotone", max_whole_cells=3)
        assert qm.min() >= -1e-14 and qm.max() <= 1 + 1e-14
        _, qp = vertical_ffsl(m, q0, grid, F, axis=-1, limiter="positive", max_whole_cells=3)
        assert qp.min() >= 0.0


def test_vertical_whole_cell_bound_checked():
    grid = CartesianGrid((20,), (1.0,), (False,))
    m = np.ones(20)
    # c rises with slope 0.7 to 3.5 on faces 5…15 (3 whole cells), then falls
    c = np.minimum(0.7 * np.arange(21), 3.5)
    c = np.minimum(c, c[::-1])
    F = _flux_from_courant(m, c)
    with pytest.raises(ValueError):
        vertical_ffsl(m, np.ones(20), grid, F, axis=-1, max_whole_cells=1)
    vertical_ffsl(m, np.ones(20), grid, F, axis=-1, max_whole_cells=3)  # fine


def _sphere_case(nlev=8, seed=0):
    rng = np.random.default_rng(seed)
    grid = LatLonGrid.from_sampling("gl", 16, nlev=nlev)
    nlat, nlon = grid.nlat, grid.nlon
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (nlev, nlat, nlon))
    cx = rng.uniform(-1.5, 1.5, (nlev, nlat, 1)) + rng.uniform(-0.05, 0.05, (nlev, nlat, nlon))
    cy = rng.uniform(-0.2, 0.2, (nlev, nlat + 1, nlon))
    cy[:, [0, -1]] = 0.0
    mmin = np.minimum(m[1:], m[:-1])
    W = np.zeros((nlev + 1, nlat, nlon))
    W[1:-1] = 0.2 * mmin * rng.uniform(-1, 1, mmin.shape)
    return grid, m, cx, cy, W


@pytest.mark.parametrize("reverse", [False, True])
def test_3d_uniform_q_and_conservation(reverse):
    grid, m, cx, cy, W = _sphere_case()
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 1, m.shape)
    m1, qu = split_sweeps(m, np.full(m.shape, 0.7), grid, courant_x=cx, courant_y=cy,
                          vertical_mass_flux=W, reverse=reverse)
    # measured: max |q − 0.7| = 4.4e-16, mass rel. err 0
    np.testing.assert_allclose(qu, 0.7, rtol=0, atol=1e-13)
    np.testing.assert_allclose(m1.sum(), m.sum(), rtol=1e-13)
    m2, q2 = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                          vertical_mass_flux=W, reverse=reverse)
    np.testing.assert_allclose((m2 * q2).sum(), (m * q).sum(), rtol=1e-13)
    assert q2.min() >= 0.0


def test_gfs_like_shapes():
    nlev = 8
    grid, _, cx, cy, _ = _sphere_case(nlev)
    rng = np.random.default_rng(2)
    eta = np.linspace(0, 1, nlev + 1)
    a = 2e4 * eta * (1 - eta)  # hybrid coefficients, Pa
    b = eta**2
    ps = 1e5 + 2e3 * rng.uniform(-1, 1, (grid.nlat, grid.nlon))
    p_half = a[:, None, None] + b[:, None, None] * ps
    dp = np.diff(p_half, axis=0)
    assert np.all(dp > 0)
    m = grid.mass_from_dp(dp)
    W = np.zeros((nlev + 1,) + m.shape[1:])
    W[1:-1] = 0.2 * np.minimum(m[1:], m[:-1]) * rng.uniform(-1, 1, W[1:-1].shape)
    q = rng.uniform(0, 1e-2, (3,) + m.shape)
    for reverse in (False, True):
        m1, q1 = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                              vertical_mass_flux=W, reverse=reverse)
        assert m1.shape == m.shape and q1.shape == q.shape
        assert np.all(np.isfinite(m1)) and np.all(np.isfinite(q1))


def test_3d_vertical_wiring():
    """The z-sweep in split_sweeps is the explicit chain x → y → z (reverse
    z → y → x), it moves a non-uniform q (the two orders differ), and a 3-D
    vertical_ffsl equals the 1-D column sweep applied column by column."""
    from climt_fv.flux import check_mass_flux
    from climt_fv.transport import ffsl_sweep

    grid, m, cx, cy, _ = _sphere_case(seed=3)
    rng = np.random.default_rng(4)
    q = rng.uniform(0, 1, m.shape)
    # vertical flux 0.4·min of adjacent masses after the x and y sweeps
    mxy, _, _ = ffsl_sweep(m, q, grid, -1, courant=cx)
    mxy, _, _ = ffsl_sweep(mxy, q, grid, -2, courant=cy)
    mmin = np.minimum(np.minimum(mxy[1:], mxy[:-1]), np.minimum(m[1:], m[:-1]))
    W = np.zeros((m.shape[0] + 1,) + m.shape[1:])
    W[1:-1] = 0.4 * mmin * rng.uniform(-1, 1, mmin.shape)
    check_mass_flux(mxy, W, axis=-3, periodic=False, max_whole_cells=1)
    check_mass_flux(m, W, axis=-3, periodic=False, max_whole_cells=1)

    # (i) explicit chains
    a, b, _ = ffsl_sweep(m, q, grid, -1, courant=cx)
    a, b, _ = ffsl_sweep(a, b, grid, -2, courant=cy)
    a, b = vertical_ffsl(a, b, grid, W)
    mf, qf = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, vertical_mass_flux=W)
    np.testing.assert_array_equal(mf, a)
    np.testing.assert_array_equal(qf, b)
    a, b = vertical_ffsl(m, q, grid, W)
    a, b, _ = ffsl_sweep(a, b, grid, -2, courant=cy)
    a, b, _ = ffsl_sweep(a, b, grid, -1, courant=cx)
    mr, qr = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, vertical_mass_flux=W,
                          reverse=True)
    np.testing.assert_array_equal(mr, a)
    np.testing.assert_array_equal(qr, b)
    assert np.all(mf > 0) and np.all(mr > 0)

    # (ii) the orders differ, and the z-sweep moves q
    q2d = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy)[1]
    assert np.abs(qf - qr).max() > 1e-3  # measured: 0.33
    assert np.abs(qf - q2d).max() > 1e-2  # measured: 0.28

    # (iii) z-only 3-D sweep == 1-D column sweep per column
    m3, q3 = vertical_ffsl(m, q, grid, W)
    col = CartesianGrid((m.shape[0],), (1.0,), (False,))
    for j in range(0, m.shape[1], 5):
        for i in range(0, m.shape[2], 7):
            mc, qc = vertical_ffsl(m[:, j, i], q[:, j, i], col, W[:, j, i], axis=-1)
            np.testing.assert_allclose(m3[:, j, i], mc, rtol=1e-14)
            np.testing.assert_allclose(q3[:, j, i], qc, rtol=1e-14)
