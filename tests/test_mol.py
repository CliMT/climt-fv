import math

import numpy as np
import pytest

from climt_fv.flux import flux_divergence, upwind_flux
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.integrate import ssp_rk3, ws_rk3
from climt_fv.transport import mol_tendency
from tests.helpers import cell_means

LIN = {"upwind1": 1, "upwind3": 3, "upwind5": 5, "centred2": 2, "centred4": 4, "centred6": 6}
rng = np.random.default_rng(7)


def test_upwind_flux_selects_upwind_edge():
    n = 6
    qL, qR = rng.standard_normal(n), rng.standard_normal(n)
    M = np.array([1.0, -2.0, 3.0, -1.0, 0.5, -0.5])
    F = upwind_flux(qL, qR, M, periodic=True)
    for k in range(n):
        exp = M[k] * (qR[k - 1] if M[k] > 0 else qL[k])
        assert F[k] == exp
    Mb = np.array([5.0, 1.0, -2.0, 3.0, -1.0, 0.5, -7.0])
    Fb = upwind_flux(qL, qR, Mb, periodic=False)
    for k in range(1, n):
        assert Fb[k] == Mb[k] * (qR[k - 1] if Mb[k] > 0 else qL[k])


def test_bounded_end_faces_zero():
    qL, qR = rng.standard_normal((4, 8)), rng.standard_normal((4, 8))
    M = rng.standard_normal((4, 9)) * 1e3
    F = upwind_flux(qL, qR, M, axis=-1, periodic=False)
    assert np.all(F[:, 0] == 0.0) and np.all(F[:, -1] == 0.0)
    F0 = upwind_flux(qL.T, qR.T, M.T, axis=0, periodic=False)
    np.testing.assert_array_equal(F0, F.T)


def _setup_2d():
    grid = CartesianGrid((12, 10), (1.0, 1.0), (True, False))
    q = 1.0 + rng.random((12, 10))
    mass = np.ones((12, 10))
    My = rng.standard_normal(grid.face_shape(-2)) * 0.2
    Mx = rng.standard_normal(grid.face_shape(-1)) * 0.2
    Mx[:, 0] = 0.0
    Mx[:, -1] = 0.0
    return grid, q * mass, mass, (My, Mx)


@pytest.mark.parametrize("integrator", [ssp_rk3, ws_rk3])
def test_step_flux_consistent(integrator):
    grid, tm, mass, Ms = _setup_2d()

    def rhs(s):
        return mol_tendency(s, mass, Ms, grid, axes=(-2, -1), scheme="upwind5", limiter="monotone")

    dt = 0.5
    new, sf = integrator(tm, rhs, dt)
    div = flux_divergence(sf[0], axis=-2, periodic=True) + flux_divergence(sf[1], axis=-1, periodic=False)
    np.testing.assert_allclose(new, tm - dt * div, rtol=1e-13)


@pytest.mark.parametrize("integrator", [ssp_rk3, ws_rk3])
def test_tree_state(integrator):
    def rhs(s):
        return {"a": -s["a"], "b": 2.0 * s["b"]}, (s["a"],)

    new, sf = integrator({"a": np.ones(3), "b": np.ones(2)}, rhs, 0.1)
    np.testing.assert_allclose(new["a"], 1 - 0.1 + 0.01 / 2 - 0.001 / 6, rtol=1e-14)
    np.testing.assert_allclose(new["b"], 1 + 0.2 + 0.04 / 2 + 0.008 / 6, rtol=1e-14)
    assert isinstance(sf, tuple)


def _periodic_1d(N, scheme, courant, limiter=None):
    grid = CartesianGrid((N,), (1.0 / N,), (True,))
    mass = np.ones(N)
    M = np.full(N, 1.0)  # u = 1, unit mass per cell; dt in units where dx = 1/N
    dt = courant / N

    def rhs(s):
        t, f = mol_tendency(s, mass, (M,), grid, axes=(-1,), scheme=scheme, limiter=limiter)
        return t * N, f  # divide by cell width 1/N (mass = density·dx with density 1)

    return rhs, dt


@pytest.mark.parametrize("integrator", [ssp_rk3, ws_rk3])
def test_rk3_stability_limit(integrator):
    q0 = np.random.default_rng(1).standard_normal(64)
    rhs, dt = _periodic_1d(64, "upwind5", 1.40)
    q = q0.copy()
    for _ in range(500):
        new, _ = integrator(q, rhs, dt)
        assert np.linalg.norm(new) <= np.linalg.norm(q) * (1 + 1e-12)
        q = new
    rhs, dt = _periodic_1d(64, "upwind5", 1.47)
    q = q0.copy()
    for _ in range(500):
        q, _ = integrator(q, rhs, dt)
    assert np.linalg.norm(q) > 10 * np.linalg.norm(q0)  # limit 1.43 (spec §4.3)


@pytest.mark.parametrize("scheme,order", LIN.items())
def test_mol_convergence(scheme, order):
    errs = []
    for N in (64, 128, 256):
        c0 = 0.5 if order <= 3 else (0.1 if order <= 5 else 0.05)
        C = c0 * (64 / N) ** (max(order, 3) / 3 - 1)
        steps = math.ceil(N / C)
        edges = np.linspace(0, 1, N + 1)
        q0 = cell_means(lambda x: np.sin(2 * np.pi * x), edges)
        rhs, _ = _periodic_1d(N, scheme, C)
        dt = 1.0 / steps
        q = q0.copy()
        for _ in range(steps):
            q, _ = ssp_rk3(q, rhs, dt)
        errs.append(np.mean(np.abs(q - q0)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    # measured L1 orders (64->128, 128->256): upwind1 0.89/0.95, upwind3 3.00/3.00,
    # upwind5 5.00/5.00, centred2 2.00/2.00, centred4 4.00/4.00, centred6 6.00/5.94
    assert np.all(orders >= order - 0.2), orders


def _tv(q):
    return np.sum(np.abs(np.roll(q, -1) - q))


def test_tvd_upwind1():
    N = 50
    q = np.where((np.arange(N) >= 10) & (np.arange(N) < 25), 1.0, 0.0)
    rhs, dt = _periodic_1d(N, "upwind1", 0.8)
    for _ in range(100):
        new, _ = ssp_rk3(q, rhs, dt)
        assert _tv(new) <= _tv(q) * (1 + 1e-13)
        q = new


@pytest.mark.parametrize("integrator", [ssp_rk3, ws_rk3])
def test_conservation_2d(integrator):
    grid, tm, mass, Ms = _setup_2d()

    def rhs(s):
        return mol_tendency(s, mass, Ms, grid, axes=(-2, -1), scheme="weno5z", limiter="positive")

    total = tm.sum()
    for _ in range(50):
        tm, _ = integrator(tm, rhs, 0.5)
    np.testing.assert_allclose(tm.sum(), total, rtol=1e-13)
