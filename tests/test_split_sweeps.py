"""Mass-consistent split sweeps in 2-D (spec §5.7.2; tests C4, E1, E2, E3, F3)."""

import numpy as np
import pytest

from climt_fv import flux
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.grids.latlon import LatLonGrid
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import edge_pairs
from climt_fv.transport import ffsl_sweep, split_sweeps, two_field_update


def _polar_case(U, seed, amp=0.15):
    """Discretely non-divergent Courant numbers next to a wall, built from a
    corner streamfunction exactly as in
    docs/superpowers/specs/evidence/2026-12-12-2d-positivity/lr_polar.py.

    psi lives on the corners (row edges jc = 0 … J, column faces i); it is 0 on
    both walls. c_x = psi[jc+1] − psi[jc] on x-faces and
    c_y = −(psi[:, i+1] − psi[:, i]) on y-faces, so div_x c_x + div_y c_y = 0
    exactly. The top row (j = J − 1) has c_x = U(1 + amp·sin(…)).
    Returns (c_x (J, N), c_y (J+1, N), q (J, N) random 0/1)."""
    rng = np.random.default_rng(seed)
    N, J = 16, 6
    psi = np.zeros((J + 1, N))
    prof = np.linspace(0, 1, J + 1)
    for jc in range(1, J):
        psi[jc] = -U * prof[jc] * (J - 1) / J * (
            1 + amp * np.sin(2 * np.pi * (np.arange(N) / N + rng.uniform())))
    psi[J - 1] = -U * (1 + amp * np.sin(2 * np.pi * (np.arange(N) / N + 0.3)))
    cx = psi[1:] - psi[:-1]
    cy = -(np.roll(psi, -1, 1) - psi)
    cy[0] = 0
    cy[J] = 0
    q = (rng.uniform(size=(J, N)) < 0.3).astype(float)
    return cx, cy, q


@pytest.mark.parametrize("U, top", [(1.5, (1.25, 1.75)), (2.5, (2.1, 2.9))])
@pytest.mark.parametrize("reverse", [False, True])
def test_polar_row_regression(U, top, reverse):
    """C4, the reason split sweeps were chosen (spec §4.4): a sharp 0/1 field next
    to a closed wall in discretely non-divergent flow with top-row zonal Courant
    numbers 1.3–1.7 (U = 1.5) and 2.1–2.9 (U = 2.5). Lin–Rood gives q from −0.11
    to 1.11 here; split sweeps must keep q in [0, 1] after every step, in both
    sweep orders. Four steps per seed, alternating the order, mass ≡ 1 at the
    start."""
    grid = CartesianGrid((6, 16), (1.0, 1.0), (False, True))
    lo, hi = np.inf, -np.inf
    neg = 0.0
    for seed in range(50):
        cx, cy, q0 = _polar_case(U, seed)
        assert np.abs(flux.flux_divergence(cx, axis=-1, periodic=True)
                      + flux.flux_divergence(cy, axis=-2, periodic=False)).max() < 1e-12
        assert top[0] < cx[-1].min() and cx[-1].max() < top[1]
        for limiter in ("monotone", "positive"):
            m, q = np.ones((6, 16)), q0
            for step in range(4):
                m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                                    reverse=reverse ^ bool(step % 2), limiter=limiter)
                if limiter == "monotone":
                    lo, hi = min(lo, q.min()), max(hi, q.max())
                    assert q.min() >= -1e-13 and q.max() <= 1.0 + 1e-13
                else:
                    neg = min(neg, q.min())
                    assert q.min() >= -1e-14
                assert m.min() > 0
    # measured (both U, both orders): monotone q in [−1.4e-16, 1 + 4.4e-16];
    # positive min q = −2.4e-16. Top-row c_x 1.28–1.72 (U = 1.5), 2.13–2.87 (U = 2.5).
    assert lo >= -1e-13 and hi <= 1.0 + 1e-13
    assert neg >= -1e-14


def _ordered_courant(rng, shape_x, shape_y, base):
    """Random divergent Courant numbers with ordered departure points: periodic
    x rows with |c_{k+1} − c_k| ≤ 0.6, bounded y with |c| ≤ 0.45 and walls 0."""
    cx = base[:, None] + rng.uniform(-0.3, 0.3, shape_x)
    cy = rng.uniform(-0.45, 0.45, shape_y)
    cy[0] = 0.0
    cy[-1] = 0.0
    return cx, cy


def _gl16(**kw):
    return LatLonGrid.from_sampling("gl", 16, **kw)


@pytest.mark.parametrize("kind", ["cartesian", "latlon"])
@pytest.mark.parametrize("reverse", [False, True])
def test_uniform_q_divergent_2d(kind, reverse):
    """E2: q ≡ 0.7 stays 0.7 to 1e-13 under random divergent flow and random
    positive mass, on a 2-D Cartesian grid and on lat-lon (gl L = 16)."""
    rng = np.random.default_rng(3)
    if kind == "cartesian":
        grid = CartesianGrid((12, 17), (2.0, 1.0), (False, True))
        nlat, nlon = 12, 17
    else:
        grid = _gl16()
        nlat, nlon = grid.nlat, grid.nlon
    base = rng.uniform(-3.0, 3.0, nlat)
    m = grid.cell_measure * rng.uniform(0.5, 1.5, (nlat, nlon))
    q = np.full((nlat, nlon), 0.7)
    for step in range(2):
        cx, cy = _ordered_courant(rng, (nlat, nlon), (nlat + 1, nlon), base)
        m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                            reverse=reverse ^ bool(step % 2))
        # measured: max |q − 0.7|/0.7 = 8.7e-15 (Cartesian), 5.8e-15 (lat-lon)
        np.testing.assert_allclose(q, 0.7, rtol=1e-13, atol=0)


def _random_winds(grid, rng, dt_target=0.4):
    """Random smooth, divergent cell-centre winds (m/s) on a lat-lon grid,
    their face Courant numbers, and dt (s) giving max |c_y| = ``dt_target``."""
    lon = grid.lon[None, :]
    lat = grid.lat[:, None]
    u = 20 * np.cos(lat) + sum(rng.uniform(2, 6) * np.cos(k * lon + rng.uniform(0, 6))
                                * np.cos(lat) ** k * np.sin((k + 1) * lat + rng.uniform(0, 6))
                                for k in (1, 2))
    v = sum(rng.uniform(2, 6) * np.sin(k * lon + rng.uniform(0, 6))
            * np.cos(lat) * np.cos(k * lat + rng.uniform(0, 6)) for k in (1, 2, 3))
    u_x, v_y = grid.faces_from_centres(u, v)
    dt = dt_target / np.abs(grid.courant_y(v_y, 1.0)).max()
    return grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)


@pytest.mark.parametrize("limiter", [None, "positive", "monotone"])
def test_conservation_latlon(limiter):
    """E1: Σ mass·q is conserved to rtol 1e-13 over 20 steps of random winds,
    alternating the sweep order (gl L = 16, poles closed). Air mass too."""
    grid = _gl16()
    rng = np.random.default_rng(11)
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (grid.nlat, grid.nlon))
    q = rng.uniform(0.0, 1.0, (grid.nlat, grid.nlon))
    total_q, total_m = np.sum(m * q), np.sum(m)
    for step in range(20):
        cx, cy = _random_winds(grid, rng)
        m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(step % 2),
                            limiter=limiter)
    # measured (max |c_x| 1.93; mass falls to 0.44 of its start): relative drift
    # ≤ 1.1e-16 (tracer) and 0 (air)
    np.testing.assert_allclose(np.sum(m * q), total_q, rtol=1e-13)
    np.testing.assert_allclose(np.sum(m), total_m, rtol=1e-13)


@pytest.mark.parametrize("reverse", [False, True])
def test_multiple_tracers(reverse):
    """q with a leading tracer axis (3, nlat, nlon) gives the three single-tracer
    results, and the returned mass keeps mass's shape."""
    grid = _gl16()
    rng = np.random.default_rng(5)
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (grid.nlat, grid.nlon))
    q = rng.uniform(0.0, 1.0, (3, grid.nlat, grid.nlon))
    cx, cy = _random_winds(grid, rng)
    mb, qb = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=reverse)
    assert mb.shape == m.shape
    for t in range(3):
        ms, qs = split_sweeps(m, q[t], grid, courant_x=cx, courant_y=cy, reverse=reverse)
        np.testing.assert_array_equal(qb[t], qs)
        np.testing.assert_array_equal(mb, ms)


@pytest.mark.parametrize("limiter", [None, "positive", "monotone"])
def test_row_order_independent(limiter):
    """The same physical problem on north-first and south-first rows gives
    results mirrored in latitude, to 1e-13 (Review Focus 3)."""
    out = {}
    for north_first in (True, False):
        grid = _gl16(north_first=north_first)
        lat, lon = grid.lat[:, None], grid.lon[None, :]
        u = 20 * np.cos(lat) + 8 * np.sin(2 * lon) * np.cos(lat) * np.sin(lat)
        v = 6 * np.sin(lon) * np.cos(lat) + 3 * np.cos(2 * lon) * np.sin(2 * lat)
        u_x, v_y = grid.faces_from_centres(u, v)
        dt = 50000.0  # max |c_x| 1.35, max |c_y| 0.34
        cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)
        m = grid.cell_measure * (1.0 + 0.2 * np.cos(lon) * np.cos(lat))
        q = np.where(np.sin(3 * lon) * np.cos(2 * lat) > 0.2, 1.0, 0.0) + 0.1 * np.sin(lat)
        for step in range(3):
            m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                                reverse=bool(step % 2), limiter=limiter)
        out[north_first] = (m, q)
    mn, qn = out[True]
    ms, qs = out[False]
    # measured: max |q mismatch| 1.1e-15, max relative mass mismatch 8.9e-16
    np.testing.assert_allclose(qs[::-1], qn, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ms[::-1], mn, rtol=1e-13)


def test_latlon_polar_faces_closed():
    """F3/E3: the meridional sweep on a gl L = 16 grid carries exactly zero
    air-mass flux through both poles, and the polar rows use the reduced orders
    of grid.open_cells(-2): centred4 drops to q̄ at the pole face and to centred2
    at the next face. The sweep's result equals a hand-built one with reduced
    edges and differs from one with unreduced edges."""
    grid = _gl16()
    rng = np.random.default_rng(2)
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (grid.nlat, grid.nlon))
    q = rng.uniform(0.0, 1.0, (grid.nlat, grid.nlon))
    _, cy = _random_winds(grid, rng)
    assert np.all(cy[0] == 0.0) and np.all(cy[-1] == 0.0)
    m_new, q_new, Fm = ffsl_sweep(m, q, grid, -2, courant=cy, limiter=None)
    assert np.all(Fm[0] == 0.0) and np.all(Fm[grid.nlat] == 0.0)

    qp = grid.pad(q, -2)
    reduced = edge_pairs(qp, "centred4", axis=-2, open_cells=grid.open_cells(-2))
    full = edge_pairs(qp, "centred4", axis=-2)
    qL, qR = reduced
    for pole, inner in ((0, 1), (-1, -2)):
        lo_edge, hi_edge = (qL, qR) if pole == 0 else (qR, qL)
        np.testing.assert_array_equal(lo_edge[pole], q[pole])  # closed face: q̄
        np.testing.assert_allclose(hi_edge[pole], 0.5 * (q[pole] + q[inner]), rtol=1e-15)
        assert np.all(reduced[0][pole] != full[0][pole]) or np.all(reduced[1][pole] != full[1][pole])

    def by_hand(edges):
        Fq = flux.swept_flux_mass(q, *apply_limiter(qp, *edges, None, axis=-2), m, Fm,
                                  axis=-2, periodic=False, max_whole_cells=0)
        return two_field_update(m, m * q, Fm, Fq, axis=-2, periodic=False)

    m_hand, _, q_hand = by_hand(reduced)
    np.testing.assert_allclose(q_new, q_hand, rtol=1e-14)
    np.testing.assert_array_equal(m_new, m_hand)
    _, _, q_full = by_hand(full)
    polar = [0, 1, grid.nlat - 2, grid.nlat - 1]
    assert np.all(np.abs(q_full[polar] - q_new[polar]).max(axis=-1) > 1e-6)


def test_order_and_checks():
    """x then y by default, y then x with reverse=True; and on NumPy each sweep
    runs check_courant, so crossed departure points raise."""
    grid = CartesianGrid((8, 12), (1.0, 1.0), (False, True))
    rng = np.random.default_rng(9)
    m = rng.uniform(0.8, 1.2, (8, 12))
    q = rng.uniform(0.0, 1.0, (8, 12))
    cx, cy = _ordered_courant(rng, (8, 12), (9, 12), rng.uniform(-2, 2, 8))
    for reverse, axes in ((False, (-1, -2)), (True, (-2, -1))):
        mm, qq = m, q
        for axis in axes:
            mm, qq, _ = ffsl_sweep(mm, qq, grid, axis, courant=cx if axis == -1 else cy)
        got = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=reverse)
        np.testing.assert_array_equal(got[0], mm)
        np.testing.assert_array_equal(got[1], qq)
    bad = cx.copy()
    bad[3, 5] = bad[3, 4] + 1.2  # c_{k+1} − c_k ≥ 1 in row 3
    with pytest.raises(ValueError):
        split_sweeps(m, q, grid, courant_x=bad, courant_y=cy)


@pytest.mark.parametrize("kind", ["cartesian", "latlon"])
@pytest.mark.parametrize("reverse", [False, True])
def test_batch_axis_on_mass_and_q_only(kind, reverse):
    """Leading axes are batch dims (spec §5.2): mass and q of shape (2, nlat, nlon)
    with Courant numbers of shape (nlat, nlon) give the two per-level results."""
    rng = np.random.default_rng(13)
    if kind == "cartesian":
        grid = CartesianGrid((8, 13), (1.0, 2.0), (False, True))
        nlat, nlon = 8, 13
    else:
        grid = _gl16()
        nlat, nlon = grid.nlat, grid.nlon
    m = grid.cell_measure * rng.uniform(0.8, 1.2, (2, nlat, nlon))
    q = rng.uniform(0.0, 1.0, (2, nlat, nlon))
    cx, cy = _ordered_courant(rng, (nlat, nlon), (nlat + 1, nlon), rng.uniform(-2.5, 2.5, nlat))
    mb, qb = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=reverse)
    assert mb.shape == m.shape and qb.shape == q.shape
    for lev in range(2):
        ms, qs = split_sweeps(m[lev], q[lev], grid, courant_x=cx, courant_y=cy, reverse=reverse)
        np.testing.assert_array_equal(mb[lev], ms)
        np.testing.assert_array_equal(qb[lev], qs)
