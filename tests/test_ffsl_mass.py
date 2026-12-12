"""FFSL mode 2 (tracer flux from a mass flux), the two-field update and the
1-D sweep (spec §5.6.2, §5.7.2; tests C2, D1, E1, E2, E3)."""

import numpy as np
import pytest

from climt_fv import flux
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.limiters import apply_limiter, positive_parabola
from climt_fv.reconstruct import HALO, edge_pairs
from climt_fv.transport import ffsl_sweep, two_field_update
from tests.reference.ffsl import swept_flux_mass_ref, swept_flux_ref

N = 13


def _edges(q, periodic, scheme="centred4"):
    pad = [(0, 0)] * (q.ndim - 1) + [(HALO, HALO)]
    qp = np.pad(q, pad, mode="wrap" if periodic else "edge")
    return edge_pairs(qp, scheme)


def _bounded_flux(m, rng, reach=4.0):
    """Random face mass fluxes of either sign on a walled row, each within the
    mass between the face and the wall it sweeps towards."""
    n = len(m)
    S = np.concatenate([[0.0], np.cumsum(m)])
    F = np.zeros(n + 1)
    for k in range(1, n):
        if rng.random() < 0.5:
            F[k] = rng.random() * min(reach, S[k])
        else:
            F[k] = -rng.random() * min(reach, S[n] - S[k])
    return F


def test_matches_reference():
    rng = np.random.default_rng(0)
    q = 1.0 + rng.random(N)
    m = 0.5 + rng.random(N)
    qL, qR = _edges(q, True)
    F = rng.uniform(-4.0, 4.0, N)
    for M in (6, 12):
        got = flux.swept_flux_mass(q, qL, qR, m, F, periodic=True, max_whole_cells=M)
        ref = swept_flux_mass_ref(q, qL, qR, m, F, periodic=True, max_whole_cells=M)
        np.testing.assert_allclose(got, ref, rtol=1e-13)
    w = rng.integers(0, 4, N)
    got = flux.swept_flux_mass(q, qL, qR, m, F, periodic=True, whole_cells=w)
    ref = swept_flux_mass_ref(q, qL, qR, m, F, periodic=True, whole_cells=w)
    np.testing.assert_allclose(got, ref, rtol=1e-13)

    qL, qR = _edges(q, False)
    Fb = _bounded_flux(m, rng)
    Fb[1], Fb[N - 1] = m[0], -m[-1]  # exactly the mass up to the wall
    for M in (2, 6):
        got = flux.swept_flux_mass(q, qL, qR, m, Fb, periodic=False, max_whole_cells=M)
        ref = swept_flux_mass_ref(q, qL, qR, m, Fb, periodic=False, max_whole_cells=M)
        np.testing.assert_allclose(got, ref, rtol=1e-13)
        assert got[0] == 0.0 and got[-1] == 0.0


def _whole_counts(m, F, periodic):
    """Whole cells each face sweeps: upwind cells added one at a time while
    their summed mass stays below |F|, at most n − 1 (periodic) or the cells
    to the wall less one (bounded)."""
    n = len(m)
    out = []
    for k, f in enumerate(F):
        pos = f >= 0
        cap = n - 1 if periodic else max((k if pos else n - k) - 1, 0)
        j, cum, w = (k - 1 if pos else k), 0.0, 0
        while w < cap and cum + m[j % n] < abs(f):
            cum += m[j % n]
            w += 1
            j += -1 if pos else 1
        out.append(w)
    return np.array(out)


@pytest.mark.parametrize("n", [13, 32])
def test_matches_reference_all_block_levels(n):
    """max_whole_cells = n − 1 with fluxes reaching most of the row, so the
    whole-cell sums use every dyadic block level, periodic and bounded."""
    rng = np.random.default_rng(20 + n)
    q = 1.0 + rng.random(n)
    m = 0.5 + rng.random(n)
    levels = (n - 1).bit_length()

    qL, qR = _edges(q, True)
    F = rng.uniform(-0.97, 0.97, n) * np.sum(m)
    assert np.bitwise_or.reduce(_whole_counts(m, F, True)) == 2**levels - 1
    got = flux.swept_flux_mass(q, qL, qR, m, F, periodic=True, max_whole_cells=n - 1)
    ref = swept_flux_mass_ref(q, qL, qR, m, F, periodic=True, max_whole_cells=n - 1)
    np.testing.assert_allclose(got, ref, rtol=1e-13)

    qL, qR = _edges(q, False)
    Fb = _bounded_flux(m, rng, reach=np.inf)
    # bounded rows reach at most n − 2 whole cells, which still sets the top level's bit
    assert np.bitwise_or.reduce(_whole_counts(m, Fb, False)) == 2**levels - 1
    got = flux.swept_flux_mass(q, qL, qR, m, Fb, periodic=False, max_whole_cells=n - 1)
    ref = swept_flux_mass_ref(q, qL, qR, m, Fb, periodic=False, max_whole_cells=n - 1)
    np.testing.assert_allclose(got, ref, rtol=1e-13)
    assert got[0] == 0.0 and got[-1] == 0.0


def test_wall_cap_with_many_whole_cells():
    """The bounded wall cap with max_whole_cells (n − 1) at least the cells to
    the wall: a flux of nextafter(m_0, inf) at face 1 and fluxes equal to the
    whole mass up to each wall (9 cells, so block level 3) take exactly the
    cells up to the wall and nothing beyond it."""
    n = 13
    rng = np.random.default_rng(8)
    q = 1.0 + rng.random(n)
    m = 0.5 + rng.random(n)
    qL, qR = _edges(q, False)
    F = np.zeros(n + 1)
    F[1] = np.nextafter(m[0], np.inf)  # one ulp beyond the left wall
    F[9] = np.sum(m[:9])               # every cell left of face 9
    F[4] = -np.sum(m[4:])              # every cell right of face 4
    got = flux.swept_flux_mass(q, qL, qR, m, F, periodic=False, max_whole_cells=n - 1)
    np.testing.assert_allclose(got[1], m[0] * q[0], rtol=1e-14)
    np.testing.assert_allclose(got[9], np.sum(m[:9] * q[:9]), rtol=1e-14)
    np.testing.assert_allclose(got[4], -np.sum(m[4:] * q[4:]), rtol=1e-14)
    ref = swept_flux_mass_ref(q, qL, qR, m, F, periodic=False, max_whole_cells=n - 1)
    np.testing.assert_allclose(got, ref, rtol=1e-13)


def test_matches_reference_on_other_axis():
    rng = np.random.default_rng(1)
    q = 1.0 + rng.random((N, 2))
    m = 0.5 + rng.random((N, 2))
    qL, qR = _edges(q.T, True)
    qL, qR = qL.T, qR.T
    F = rng.uniform(-3.0, 3.0, (N, 2))
    got = flux.swept_flux_mass(q, qL, qR, m, F, axis=0, periodic=True, max_whole_cells=8)
    for j in range(2):
        ref = swept_flux_mass_ref(q[:, j], qL[:, j], qR[:, j], m[:, j], F[:, j], periodic=True,
                                  max_whole_cells=8)
        np.testing.assert_allclose(got[:, j], ref, rtol=1e-13)


def test_mode1_mode2_whole_cells_agree():
    rng = np.random.default_rng(2)
    dp = 0.5 + rng.random((4, N))
    mu = 2.0
    c = rng.uniform(-3.5, 3.5, (4, N))
    dL, dR = positive_parabola(dp, *_edges(dp, True))
    Fm = flux.swept_flux_courant(dp, dL, dR, c, mu, periodic=True)
    q = rng.random((4, N))
    qL, qR = _edges(q, True)
    m = dp * mu
    searched = flux.swept_flux_mass(q, qL, qR, m, Fm, periodic=True, max_whole_cells=4)
    given = flux.swept_flux_mass(q, qL, qR, m, Fm, periodic=True,
                                 whole_cells=np.floor(np.abs(c)).astype(int))
    np.testing.assert_allclose(searched, given, rtol=1e-13)


# --- flows used by the sweep tests -------------------------------------------------------

def _grid(n, periodic, dx=0.5):
    return CartesianGrid((n,), (dx,), (periodic,))


def _random_mass(n, grid, seed):
    return (0.8 + 0.4 * np.random.default_rng(seed).random(n)) * grid.cell_measure


def _divergent_courant(n, periodic):
    k = np.arange(n if periodic else n + 1)
    if periodic:
        return 1.2 + 0.8 * np.sin(2 * np.pi * k / n)
    c = 0.9 * np.sin(2 * np.pi * k / n)
    c[[0, -1]] = 0.0  # walls
    return c


def _divergent_mass_flux(n, periodic, mbar):
    k = np.arange(n if periodic else n + 1)
    if periodic:
        return mbar * (1.5 + 0.8 * np.sin(2 * np.pi * k / n))
    F = 2.5 * mbar * np.sin(np.pi * k / n) ** 2
    F[[0, -1]] = 0.0
    return F


@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_uniform_q_divergent(mode, periodic):
    n = 24
    grid = _grid(n, periodic)
    m = _random_mass(n, grid, seed=3)
    q = np.full(n, 0.7)
    if mode == 1:
        kw = {"courant": _divergent_courant(n, periodic)}
    else:
        kw = {"mass_flux": _divergent_mass_flux(n, periodic, np.mean(m)), "max_whole_cells": 3}
    for step in range(3):
        if mode == 2:  # reverse a fixed mass flux every step so it never drains a cell dry
            kw["mass_flux"] = -kw["mass_flux"]
        m_new, q, Fm = ffsl_sweep(m, q, grid, -1, **kw)
        assert np.any(np.abs(flux.flux_divergence(Fm, periodic=periodic)) > 0.1 * m.min())
        m = m_new
    # measured max |q/0.7 − 1|: 4.4e-16 / 3.3e-16 (mode 1 periodic / bounded), 6.7e-16 (mode 2)
    np.testing.assert_allclose(q, 0.7, rtol=1e-13, atol=0)


def _jiang_shu(x):
    """Gaussian and square wave of Jiang & Shu (1996), example 2, on [-1, 1]."""
    z, delta = -0.7, 0.005
    beta = np.log(2.0) / (36 * delta**2)

    def G(z_):
        return np.exp(-beta * (x - z_) ** 2)

    gauss = (G(z - delta) + G(z + delta) + 4 * G(z)) / 6
    q = np.where((x >= -0.8) & (x <= -0.6), gauss, 0.0)
    return np.where((x >= -0.4) & (x <= -0.2), 1.0, q)


@pytest.mark.parametrize("c", [0.3, 0.9, 2.6])
def test_bounds_and_positivity(c):
    n = 100
    grid = _grid(n, True, dx=2.0 / n)
    x = -1.0 + (np.arange(n) + 0.5) * 2.0 / n
    xf = -1.0 + np.arange(n) * 2.0 / n
    q0 = _jiang_shu(x)
    lo, hi = q0.min(), q0.max()
    rng = hi - lo
    flows = {"constant": np.full(n, c), "divergent": c * (1.0 + 0.3 * np.sin(np.pi * xf))}
    for name, cf in flows.items():
        for limiter in ("monotone", "positive"):
            m, q = np.full(n, grid.cell_measure), q0.copy()
            qmin, qmax = np.inf, -np.inf
            for _ in range(200):
                m, q, _ = ffsl_sweep(m, q, grid, -1, courant=cf, limiter=limiter)
                qmin, qmax = min(qmin, q.min()), max(qmax, q.max())
                if limiter == "monotone":
                    assert q.min() >= lo - 1e-13 * rng and q.max() <= hi + 1e-13 * rng, (name, q.min(), q.max())
                else:
                    assert q.min() >= -1e-14 * q.max(), (name, q.min(), q.max())
            assert np.all(m > 0)
    # measured over 200 steps, n = 100: monotone q in [-2.7e-18, 1] for every c and flow;
    # positive min q / max q >= -2.5e-18 (c = 2.6), exactly 0 for c = 0.3, 0.9


def test_whole_cell_sums_relative_to_window():
    """Whole-cell sums are dyadic block sums, not prefix-sum differences, so
    their error is relative to the window, not to the row's running total:
    a window of q ~ 1e-6 on a long row of q ~ 1 still matches the scalar
    loop to rtol 1e-13 (prefix sums measured: rtol 4e-8)."""
    n = 1001
    rng = np.random.default_rng(11)
    q = 1.0 + rng.random(n)
    q[495:515] = 1e-6 * (1.0 + rng.random(20))
    m = 0.5 + rng.random(n)
    qL, qR = _edges(q, True)
    F = np.full(n, 0.5)
    F[507] = m[504] + m[505] + m[506] + 0.4 * m[503]  # cells 504–506 whole, part of 503
    F[502] = -(m[502] + m[503] + m[504] + 0.3 * m[505])  # cells 502–504 whole, part of 505
    got = flux.swept_flux_mass(q, qL, qR, m, F, periodic=True, max_whole_cells=4)
    ref = swept_flux_mass_ref(q, qL, qR, m, F, periodic=True, max_whole_cells=4)
    np.testing.assert_allclose(got[[502, 507]], np.asarray(ref)[[502, 507]], rtol=1e-13)
    c = np.zeros(n)
    c[507], c[502] = 3.4, -3.3
    got = flux.swept_flux_courant(q, qL, qR, c, m, periodic=True)
    ref = swept_flux_ref(q, qL, qR, c, m, periodic=True)
    np.testing.assert_allclose(got[[502, 507]], np.asarray(ref)[[502, 507]], rtol=1e-13)


@pytest.mark.parametrize("c", [2.0, 2.6])
def test_positivity_independent_of_row_length(c):
    # Prefix-sum differences in both kernels measured -1.4e-14 (c = 2.0) and -2.4e-14 (c = 2.6) here,
    # growing with n; Task 9's prefix sum with block sums here: -6.3e-12 (n = 400, c = 2, 200 steps).
    n = 400
    grid = _grid(n, True, dx=2.0 / n)
    q = _jiang_shu(-1.0 + (np.arange(n) + 0.5) * 2.0 / n)
    m = np.full(n, grid.cell_measure)
    worst = 0.0
    for _ in range(60):
        m, q, _ = ffsl_sweep(m, q, grid, -1, courant=np.full(n, c))
        worst = min(worst, q.min() / q.max())
    assert worst >= -1e-14  # measured -1.7e-19 (c = 2.0), -1.6e-19 (c = 2.6)


def test_conservation_1d():
    n = 24
    for periodic, kw in [
        (True, {"courant": _divergent_courant(n, True) + 1.1}),
        (False, {"courant": _divergent_courant(n, False)}),
        (True, {"mass_flux": None, "max_whole_cells": 4}),
        (False, {"mass_flux": None, "max_whole_cells": 3}),
    ]:
        grid = _grid(n, periodic)
        m = _random_mass(n, grid, seed=4)
        q = np.random.default_rng(5).random(n)
        if "mass_flux" in kw:
            kw = dict(kw, mass_flux=_divergent_mass_flux(n, periodic, np.mean(m)))
        m0, mq0 = np.sum(m), np.sum(m * q)
        for _ in range(3):
            if "mass_flux" in kw:  # reversed every step, as in test_uniform_q_divergent
                kw["mass_flux"] = -kw["mass_flux"]
            m, q, _ = ffsl_sweep(m, q, grid, -1, **kw)
        # measured relative drift after 3 steps: 0.0 (mass and tracer mass, all four cases)
        np.testing.assert_allclose(np.sum(m), m0, rtol=1e-13)
        np.testing.assert_allclose(np.sum(m * q), mq0, rtol=1e-13)


def _closed_case():
    """Walled row, mass fluxes up to 2.5 mean cells (≤ 3 whole cells), both directions."""
    n = 24
    grid = _grid(n, False)
    m = _random_mass(n, grid, seed=6)
    F = _divergent_mass_flux(n, False, np.mean(m))
    q = np.where((np.arange(n) % 8) < 4, 1.0, 0.0)
    return n, grid, m, F, q


def test_bounded_closed_ends():
    n, grid, m, F, q = _closed_case()
    for sign in (1.0, -1.0):
        Fs = sign * F
        assert np.abs(Fs).max() > 2.0 * m.max()  # measured 2.08: more than two whole cells mid-row
        m_new, q_new, Fm = ffsl_sweep(m, q, grid, -1, mass_flux=Fs, max_whole_cells=3)
        assert Fm[0] == 0.0 and Fm[-1] == 0.0
        qp = grid.pad(q, -1)
        qL, qR = apply_limiter(qp, *edge_pairs(qp, "centred4", open_cells=grid.open_cells(-1)), "positive")
        Fq = flux.swept_flux_mass(q, qL, qR, m, Fs, periodic=False, max_whole_cells=3)
        assert Fq[0] == 0.0 and Fq[-1] == 0.0
        np.testing.assert_allclose(np.sum(m_new), np.sum(m), rtol=1e-13)
        # measured relative drift: 0.0 (mass), <= 2.2e-16 (tracer mass)
        np.testing.assert_allclose(np.sum(m_new * q_new), np.sum(m * q), rtol=1e-13)
        assert np.all(m_new > 0)
        assert q_new.min() >= -1e-14 * q_new.max()  # measured min q_new: -1.7e-16 (+), 0.0 (−)


def test_check_mass_flux_raises():
    n, grid, m, F, q = _closed_case()
    flux.check_mass_flux(m, F, periodic=False, max_whole_cells=3)  # the valid case passes
    with pytest.raises(ValueError, match="whole cells"):
        flux.check_mass_flux(m, F, periodic=False, max_whole_cells=1)
    bad = np.zeros(n + 1)
    bad[4], bad[5] = -0.6 * m[4], 0.6 * m[4]  # cell 4 drained through both faces
    with pytest.raises(ValueError, match="cross"):
        flux.check_mass_flux(m, bad, periodic=False, max_whole_cells=3)
    m0 = m.copy()
    m0[7] = 0.0
    with pytest.raises(ValueError, match="mass"):
        flux.check_mass_flux(m0, np.zeros(n + 1), periodic=False, max_whole_cells=3)
    end = np.zeros(n + 1)
    end[0] = 1e-3
    with pytest.raises(ValueError, match="end"):
        flux.check_mass_flux(m, end, periodic=False, max_whole_cells=3)
    out = np.zeros(n + 1)
    out[2] = 1.01 * (m[0] + m[1])
    with pytest.raises(ValueError, match="leaves"):
        flux.check_mass_flux(m, out, periodic=False, max_whole_cells=3)
    # periodic: crossing across the seam, and a flux of the whole row's mass
    mp = m[:n]
    Fp = np.zeros(n)
    Fp[0] = 0.7 * mp[-1]    # face 0 (between cells n-1 and 0) carries cell n-1 forward
    Fp[-1] = -0.7 * mp[-1]  # face n-1 carries it backward: drained through both faces
    with pytest.raises(ValueError, match="cross"):
        flux.check_mass_flux(mp, Fp, periodic=True, max_whole_cells=n)
    with pytest.raises(ValueError, match="row"):
        flux.check_mass_flux(mp, np.full(n, np.sum(mp)), periodic=True, max_whole_cells=n)
    # non-finite values pass every comparison above
    for bad in (np.nan, np.inf):
        Fn = F.copy()
        Fn[3] = bad
        with pytest.raises(ValueError, match="finite"):
            flux.check_mass_flux(m, Fn, periodic=False, max_whole_cells=3)
        mn = m.copy()
        mn[3] = bad
        with pytest.raises(ValueError, match="finite"):
            flux.check_mass_flux(mn, F, periodic=False, max_whole_cells=3)


def test_bounded_flux_equal_to_wall_mass():
    n = 9
    grid = _grid(n, False)
    rng = np.random.default_rng(7)
    m = 0.5 + rng.random(n)
    q = 0.3 + rng.random(n)
    F = np.zeros(n + 1)
    F[1] = m[0]                 # exactly the mass between face 1 and the left wall
    F[n - 1] = -m[-1]           # exactly the mass between face n-1 and the right wall
    F[3] = m[0] + m[1] + m[2]   # three cells to the wall: one partial + two whole at most

    def tracer_flux(halo):
        qp = grid.pad(q, -1)
        if halo is not None:
            qp[:HALO] = halo
            qp[-HALO:] = halo
        qL, qR = apply_limiter(qp, *edge_pairs(qp, "centred4", open_cells=grid.open_cells(-1)), "positive")
        return flux.swept_flux_mass(q, qL, qR, m, F, periodic=False, max_whole_cells=2)

    Fq = tracer_flux(None)
    assert np.all(np.isfinite(Fq))
    np.testing.assert_allclose(Fq[1], m[0] * q[0], rtol=1e-14)
    np.testing.assert_allclose(Fq[n - 1], -m[-1] * q[-1], rtol=1e-14)
    np.testing.assert_allclose(Fq[3], np.sum(m[:3] * q[:3]), rtol=1e-14)
    np.testing.assert_array_equal(tracer_flux(1e6), Fq)


def test_sweep_checks_on_numpy():
    n = 8
    grid = _grid(n, True)
    m = np.full(n, grid.cell_measure)
    q = np.linspace(0.1, 0.9, n)
    c = np.zeros(n)
    c[4] = 1.2  # c_4 - c_3 = 1.2: divergence empties cell 3
    with pytest.raises(ValueError):
        ffsl_sweep(m, q, grid, -1, courant=c)
    ffsl_sweep(m, q, grid, -1, courant=c, check=False)
    F = np.full(n, 2.5 * grid.cell_measure)
    with pytest.raises(ValueError, match="whole cells"):
        ffsl_sweep(m, q, grid, -1, mass_flux=F, max_whole_cells=1)
    ffsl_sweep(m, q, grid, -1, mass_flux=F, max_whole_cells=1, check=False)
    with pytest.raises(ValueError):
        ffsl_sweep(m, q, grid, -1)
    with pytest.raises(ValueError):
        ffsl_sweep(m, q, grid, -1, courant=c, mass_flux=F)


@pytest.mark.parametrize("periodic, mode", [(True, 1), (True, 2), (False, 1), (False, 2)])
def test_multiple_tracers_broadcast(periodic, mode):
    n = 16
    grid = _grid(n, periodic)
    m = _random_mass(n, grid, seed=8)
    q = np.random.default_rng(9).random((3, n))
    if mode == 1:
        kw = {"courant": _divergent_courant(n, periodic)}
    else:
        kw = {"mass_flux": _divergent_mass_flux(n, periodic, np.mean(m)), "max_whole_cells": 4}
    m_new, q_new, Fm = ffsl_sweep(m, q, grid, -1, **kw)
    assert m_new.shape == (n,) and q_new.shape == (3, n)
    for t in range(3):
        m1, q1, F1 = ffsl_sweep(m, q[t], grid, -1, **kw)
        np.testing.assert_array_equal(q_new[t], q1)
        np.testing.assert_array_equal(m_new, m1)
        np.testing.assert_array_equal(Fm, F1)


def test_two_field_update():
    rng = np.random.default_rng(10)
    m = 1.0 + rng.random(N)
    mq = m * rng.random((2, N))
    Fm = rng.uniform(-0.3, 0.3, N + 1)
    Fq = rng.uniform(-0.3, 0.3, (2, N + 1))
    m1, mq1, q1 = two_field_update(m, mq, Fm, Fq, periodic=False)
    assert m1.shape == (N,) and mq1.shape == (2, N)
    np.testing.assert_array_equal(m1, m - (Fm[1:] - Fm[:-1]))
    np.testing.assert_array_equal(mq1, mq - (Fq[:, 1:] - Fq[:, :-1]))
    np.testing.assert_array_equal(q1, mq1 / m1)
