"""C-grid operators of the shallow-water core (NumPy)."""

import numpy as np
import pytest

from climt_fv.shallow_water import SWParams, SWState, geometry
from climt_fv.shallow_water.operators import (
    bernoulli,
    corner_vorticity,
    divergence,
    h_at_q,
    h_at_u,
    h_at_v,
    mass_fluxes,
    potential_vorticity,
    pv_flux,
    viscous,
)


def _basin(**kw):
    # dx = 1e5 m, dy = 1.5e5 m: a dx/dy swap fails the tests
    kw = {"nx": 12, "ny": 9, "Lx": 1.2e6, "Ly": 1.35e6, **kw}
    return SWParams(**kw)


def _periodic(**kw):
    # dx = 1e5 m, dy = 1.5e5 m
    kw = {"nx": 16, "ny": 12, "Lx": 1.6e6, "Ly": 1.8e6, "periodic_x": True,
          "periodic_y": True, "beta": 0.0, **kw}
    return SWParams(**kw)


def _random_state(p, seed=0, walls_zero=True):
    """Random u, v ~ 0.1 m/s and h = H(1 + 0.1·noise); wall faces zeroed."""
    rng = np.random.default_rng(seed)
    g = geometry(p)
    u = 0.1 * rng.standard_normal((p.ny, g.x_f.size))
    v = 0.1 * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1.0 + 0.1 * rng.standard_normal((p.ny, p.nx)))
    if walls_zero:
        u = np.where(g.wall_u[None, :], 0.0, u)
        v = np.where(g.wall_v[:, None], 0.0, v)
    return SWState(u, v, h), g


# ---------------------------------------------------------------- averages


def test_h_averages_on_walls_use_existing_cells():
    p = _basin()
    s, _ = _random_state(p)
    h = s.h
    hu, hv, hq = h_at_u(h, p), h_at_v(h, p), h_at_q(h, p)
    assert hu.shape == (p.ny, p.nx + 1) and hv.shape == (p.ny + 1, p.nx)
    assert hq.shape == (p.ny + 1, p.nx + 1)
    np.testing.assert_allclose(hu[:, 0], h[:, 0], rtol=1e-15)
    np.testing.assert_allclose(hu[:, -1], h[:, -1], rtol=1e-15)
    np.testing.assert_allclose(hu[:, 3], 0.5 * (h[:, 2] + h[:, 3]), rtol=1e-15)
    np.testing.assert_allclose(hv[0], h[0], rtol=1e-15)
    np.testing.assert_allclose(hv[-1], h[-1], rtol=1e-15)
    np.testing.assert_allclose(hv[4], 0.5 * (h[3] + h[4]), rtol=1e-15)
    assert hq[0, 0] == pytest.approx(h[0, 0], rel=1e-15)
    assert hq[-1, -1] == pytest.approx(h[-1, -1], rel=1e-15)
    assert hq[0, 5] == pytest.approx(0.5 * (h[0, 4] + h[0, 5]), rel=1e-15)
    assert hq[3, 0] == pytest.approx(0.5 * (h[2, 0] + h[3, 0]), rel=1e-15)
    assert hq[3, 5] == pytest.approx(0.25 * (h[2, 4] + h[2, 5] + h[3, 4] + h[3, 5]), rel=1e-15)


def test_h_at_q_periodic_wraps():
    p = _periodic()
    s, _ = _random_state(p)
    h = s.h
    hq = h_at_q(h, p)
    assert hq.shape == (p.ny, p.nx)
    assert hq[0, 0] == pytest.approx(0.25 * (h[-1, -1] + h[-1, 0] + h[0, -1] + h[0, 0]), rel=1e-15)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_mass_fluxes(nonlinear):
    p = _basin(nonlinear=nonlinear)
    s, _ = _random_state(p)
    U, V = mass_fluxes(s, p)
    hu = h_at_u(s.h, p) if nonlinear else p.H
    hv = h_at_v(s.h, p) if nonlinear else p.H
    np.testing.assert_allclose(U, hu * s.u, rtol=1e-15)
    np.testing.assert_allclose(V, hv * s.v, rtol=1e-15)


# ---------------------------------------------------------------- divergence


def test_divergence_of_uniform_flux_periodic_is_zero():
    p = _periodic()
    g = geometry(p)
    U = np.full((p.ny, p.nx), 3.7)
    V = np.full((p.ny, p.nx), -1.3)
    D = divergence(U, V, p, g)
    assert D.shape == (p.ny, p.nx)
    assert np.max(np.abs(D)) == 0.0


def test_divergence_closed_basin_sums_to_zero():
    """Σ D dx dy = 0 for wall-zeroed fluxes; measured 3e-17 of Σ|D| dx dy."""
    p = _basin()
    s, g = _random_state(p)
    U, V = mass_fluxes(s, p)
    D = divergence(U, V, p, g)
    assert D.shape == (p.ny, p.nx)
    total = np.sum(D) * g.dx * g.dy
    scale = np.sum(np.abs(D)) * g.dx * g.dy
    assert abs(total) <= 1e-12 * scale


# ---------------------------------------------------------------- vorticity


def test_corner_vorticity_solid_body():
    p = _periodic()
    g = geometry(p)
    Om = 1.0e-5
    x0, y0 = 0.37 * p.Lx, 0.61 * p.Ly
    u = -Om * (g.y_c[:, None] - y0) * np.ones((1, g.x_f.size))
    v = Om * (g.x_c[None, :] - x0) * np.ones((g.y_f.size, 1))
    z = corner_vorticity(u, v, p, g)
    assert z.shape == (p.ny, p.nx)
    # corners on the periodic seam see the jump of the non-periodic field
    np.testing.assert_allclose(z[1:, 1:], 2 * Om, rtol=1e-12)


@pytest.mark.parametrize("wall", ["west", "east", "south", "north"])
@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
def test_no_slip_wall_vorticity(wall, walls):
    """Tangential speed 1 on the faces next to one wall, 0 elsewhere.

    No-slip mirrors the tangential velocity with opposite sign across the
    wall: west ∂v/∂x = 2v/dx, east −2v/dx, south ∂u/∂y = 2u/dy, north
    −2u/dy, so ζ = ∂v/∂x − ∂u/∂y = 2/dx, −2/dx, −2/dy, +2/dy. Free-slip: 0."""
    p = _basin(walls=walls)
    g = geometry(p)
    u = np.zeros((p.ny, p.nx + 1))
    v = np.zeros((p.ny + 1, p.nx))
    if wall == "west":
        v[1:-1, 0] = 1.0
        sl, want = (slice(1, -1), 0), 2 / g.dx
    elif wall == "east":
        v[1:-1, -1] = 1.0
        sl, want = (slice(1, -1), -1), -2 / g.dx
    elif wall == "south":
        u[0, 1:-1] = 1.0
        sl, want = (0, slice(1, -1)), -2 / g.dy
    else:
        u[-1, 1:-1] = 1.0
        sl, want = (-1, slice(1, -1)), 2 / g.dy
    z = corner_vorticity(u, v, p, g)
    assert z.shape == (p.ny + 1, p.nx + 1)
    if walls == "free-slip":
        want = 0.0
        # every wall corner is exactly 0
        assert np.all(z[0] == 0) and np.all(z[-1] == 0)
        assert np.all(z[:, 0] == 0) and np.all(z[:, -1] == 0)
    np.testing.assert_allclose(z[sl], want, rtol=1e-14, atol=0)


def test_no_slip_wall_vorticity_other_term_from_faces():
    """On the west wall the ∂u/∂y term comes from face values as inside."""
    p = _basin(walls="no-slip")
    g = geometry(p)
    rng = np.random.default_rng(3)
    u = rng.standard_normal((p.ny, p.nx + 1))  # wall faces deliberately nonzero
    v = np.zeros((p.ny + 1, p.nx))
    z = corner_vorticity(u, v, p, g)
    np.testing.assert_allclose(z[1:-1, 0], -(u[1:, 0] - u[:-1, 0]) / g.dy, rtol=1e-14)


# ---------------------------------------------------------------- potential vorticity


def test_potential_vorticity_linear_and_rest():
    p = _basin(nonlinear=False)
    s, g = _random_state(p)
    q = potential_vorticity(s, p, g)
    assert q.shape == (p.ny + 1, p.nx + 1)
    np.testing.assert_allclose(q, np.broadcast_to(g.f_q / p.H, q.shape), rtol=1e-15)
    pn = _basin(nonlinear=True)
    rest = SWState(np.zeros_like(s.u), np.zeros_like(s.v), np.full_like(s.h, pn.H))
    np.testing.assert_allclose(potential_vorticity(rest, pn, g),
                               np.broadcast_to(g.f_q / pn.H, q.shape), rtol=1e-15)
    qn = potential_vorticity(s, pn, g)
    z = corner_vorticity(s.u, s.v, pn, g)
    np.testing.assert_allclose(qn, (g.f_q + z) / h_at_q(s.h, pn), rtol=1e-15)


# ---------------------------------------------------------------- PV flux


@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_energy_pv_flux_does_no_work(nonlinear, walls):
    """Sadourny's (1975) energy scheme, eq. (3): Σ U·Cu + Σ V·Cv = 0 in a closed basin.

    The enstrophy scheme is checked to do nonzero work on the same fields,
    so the identity is a property of the scheme, not of the test.
    Measured (12 × 9, dx = 1e5, dy = 1.5e5 m, 2026-12-13): energy
    |work|/Σ|U·Cu| = 1.3e-17 linear, 3.6e-17 nonlinear; enstrophy scheme
    2.4e-3 to 3.4e-3."""
    p = _basin(nonlinear=nonlinear, walls=walls)
    s, g = _random_state(p, seed=1)
    U, V = mass_fluxes(s, p)
    q = potential_vorticity(s, p, g)
    Cu, Cv = pv_flux(q, U, V, p)
    assert Cu.shape == s.u.shape and Cv.shape == s.v.shape
    work = (np.sum(U * Cu) + np.sum(V * Cv)) * g.dx * g.dy
    scale = np.sum(np.abs(U * Cu)) * g.dx * g.dy
    assert abs(work) <= 1e-12 * scale
    pe = _basin(nonlinear=nonlinear, walls=walls, pv_scheme="enstrophy")
    Cu_e, Cv_e = pv_flux(q, U, V, pe)
    work_e = (np.sum(U * Cu_e) + np.sum(V * Cv_e)) * g.dx * g.dy
    assert abs(work_e) > 1e-6 * scale


def test_pv_flux_is_zero_on_wall_faces():
    p = _basin(nonlinear=True)
    s, g = _random_state(p, seed=2)
    U, V = mass_fluxes(s, p)
    q = potential_vorticity(s, p, g)
    for scheme in ("energy", "enstrophy"):
        Cu, Cv = pv_flux(q, U, V, _basin(nonlinear=True, pv_scheme=scheme))
        assert np.all(Cu[:, [0, -1]] == 0) and np.all(Cv[[0, -1], :] == 0)


def test_enstrophy_pv_flux_conserves_potential_enstrophy():
    """Doubly periodic, nonlinear: d/dt Σ h_q q²/2 = 0 for the enstrophy scheme.

    With h_q q = f + ζ and f fixed, d/dt(h_q q²/2) = q ∂ζ/∂t − (q²/2) ∂h_q/∂t,
    ∂ζ/∂t = δx(Cv) − δy(Cu) at corners (the Bernoulli gradient is curl-free)
    and ∂h_q/∂t = −(four-point average of the divergence). Summing by parts
    makes the two sums equal for q̄ᵡ·δx q = δx(q²/2); the energy scheme is
    checked to break it, so the test can fail. Measured (16 × 12,
    2026-12-13): enstrophy scheme 9e-18 of Σ|terms|, energy scheme 1.3e-4."""
    p = _periodic(nonlinear=True, pv_scheme="enstrophy", f0=1e-4)
    s, g = _random_state(p, seed=4)
    U, V = mass_fluxes(s, p)
    q = potential_vorticity(s, p, g)
    hq_t = -h_at_q(divergence(U, V, p, g), p)

    def dZdt(pp):
        Cu, Cv = pv_flux(q, U, V, pp)
        zeta_t = (Cv - np.roll(Cv, 1, axis=-1)) / g.dx - (Cu - np.roll(Cu, 1, axis=-2)) / g.dy
        a, b = q * zeta_t, 0.5 * q**2 * hq_t
        return np.sum(a - b), np.sum(np.abs(a)) + np.sum(np.abs(b))

    rate, scale = dZdt(p)
    assert abs(rate) <= 1e-12 * scale
    rate_e, _ = dZdt(_periodic(nonlinear=True, pv_scheme="energy", f0=1e-4))
    assert abs(rate_e) > 1e-6 * scale


def test_fplane_coriolis_fourier_factor():
    """Linear f-plane, u = 0, v = cos(k x_c + l y_f): the four-point average
    of V to u-faces gives Cu = f₀ cos(kΔx/2) cos(lΔy/2) cos(k x_f + l y_c)
    (q = f₀/H and V = H v, so H cancels). Measured max error 2e-15·f₀."""
    p = _periodic(nonlinear=False)
    g = geometry(p)
    kx, ky = 2 * np.pi * 3 / p.Lx, 2 * np.pi * 2 / p.Ly
    u = np.zeros((p.ny, p.nx))
    v = np.cos(kx * g.x_c[None, :] + ky * g.y_f[:, None])
    s = SWState(u, v, np.full((p.ny, p.nx), p.H))
    U, V = mass_fluxes(s, p)
    q = potential_vorticity(s, p, g)
    want = p.f0 * np.cos(kx * g.dx / 2) * np.cos(ky * g.dy / 2) * np.cos(
        kx * g.x_f[None, :] + ky * g.y_c[:, None])
    for scheme in ("energy", "enstrophy"):
        Cu, Cv = pv_flux(q, U, V, _periodic(nonlinear=False, pv_scheme=scheme))
        np.testing.assert_allclose(Cu, want, rtol=0, atol=1e-12 * p.f0)
        assert np.max(np.abs(Cv)) == 0.0


def test_fplane_coriolis_signs():
    """du/dt = +f v and dv/dt = −f u for uniform flow on an f-plane."""
    p = _periodic(nonlinear=False)
    g = geometry(p)
    s = SWState(np.full((p.ny, p.nx), 0.3), np.full((p.ny, p.nx), -0.2),
                np.full((p.ny, p.nx), p.H))
    U, V = mass_fluxes(s, p)
    Cu, Cv = pv_flux(potential_vorticity(s, p, g), U, V, p)
    np.testing.assert_allclose(Cu, p.f0 * -0.2, rtol=1e-14)
    np.testing.assert_allclose(Cv, -p.f0 * 0.3, rtol=1e-14)


# ---------------------------------------------------------------- viscosity, Bernoulli


@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
def test_viscous_exact_for_quadratics(walls):
    """u = a x² + b y², v = 0: Vu = 2A(a + b) on interior faces.
    Measured relative error 3e-14 (both wall rules)."""
    p = _basin(walls=walls, A=2.0e4)
    g = geometry(p)
    a, b = 3.0e-13, -1.7e-13
    u = a * g.x_f[None, :] ** 2 + b * g.y_c[:, None] ** 2
    v = np.zeros((p.ny + 1, p.nx))
    Vu, Vv = viscous(u, v, p, g)
    assert Vu.shape == u.shape and Vv.shape == v.shape
    want = 2 * p.A * (a + b)
    # u-faces whose corners and neighbouring cells are all interior
    np.testing.assert_allclose(Vu[1:-1, 1:-1], want, rtol=1e-10)
    assert np.all(Vu[:, [0, -1]] == 0) and np.all(Vv[[0, -1], :] == 0)


def test_viscous_exact_for_quadratics_v():
    p = _basin(A=2.0e4)
    g = geometry(p)
    a, b = 3.0e-13, -1.7e-13
    u = np.zeros((p.ny, p.nx + 1))
    v = a * g.x_c[None, :] ** 2 + b * g.y_f[:, None] ** 2
    _, Vv = viscous(u, v, p, g)
    np.testing.assert_allclose(Vv[1:-1, 1:-1], 2 * p.A * (a + b), rtol=1e-10)


def _five_point(a, axis_wall_normal, s, dn, dt):
    """5-point Laplacian of a face field whose wall faces are 0.

    ``axis_wall_normal`` is the axis along which the field is a normal
    velocity (its wall faces are rows/columns 0 and −1, held at 0); along
    the other axis the field is tangential to the walls and takes the ghost
    s·a beyond each wall (s = −1 no-slip, +1 free-slip). ``dn`` and ``dt``
    are the spacings along the normal and tangential axes."""
    t_axis = -2 if axis_wall_normal == -1 else -1
    a_t = np.moveaxis(a, t_axis, -1)
    ext = np.concatenate([s * a_t[..., :1], a_t, s * a_t[..., -1:]], axis=-1)
    lap_t = np.moveaxis((ext[..., 2:] - 2 * ext[..., 1:-1] + ext[..., :-2]) / dt**2, -1, t_axis)
    a_n = np.moveaxis(a, axis_wall_normal, -1)
    inner = (a_n[..., 2:] - 2 * a_n[..., 1:-1] + a_n[..., :-2]) / dn**2
    zero = np.zeros_like(a_n[..., :1])
    lap_n = np.moveaxis(np.concatenate([zero, inner, zero], axis=-1), -1, axis_wall_normal)
    lap = np.moveaxis(lap_t + lap_n, axis_wall_normal, -1).copy()
    lap[..., [0, -1]] = 0.0  # wall faces
    return np.moveaxis(lap, -1, axis_wall_normal)


@pytest.mark.parametrize("walls", ["no-slip", "free-slip"])
def test_viscous_matches_five_point_laplacian_on_all_faces(walls):
    """Random u and v together, closed basin, dx ≠ dy: on every face,
    including those next to a wall, Vu = A∇²u and Vv = A∇²v with the 5-point
    Laplacian. The tangential velocity takes an odd ghost beyond the wall
    (no-slip, ζ = ±2u_t/Δ) or an even one (free-slip, ζ = 0); the cross
    terms of ∇D − k×∇ζ cancel on wall corners because the normal velocity
    on walls is 0. Wall faces return 0. Measured (12 × 9, 2026-12-13):
    max error / max|A∇²| ≤ 2.2e-16 (both wall rules); with the wrong
    ghost sign 0.2–0.5, with dx and dy swapped 0.2–0.3."""
    p = _basin(walls=walls, A=2.0e4)
    s, g = _random_state(p, seed=6)
    assert g.dx != g.dy
    sign = -1.0 if walls == "no-slip" else 1.0
    Vu, Vv = viscous(s.u, s.v, p, g)
    want_u = p.A * _five_point(s.u, -1, sign, g.dx, g.dy)
    want_v = p.A * _five_point(s.v, -2, sign, g.dy, g.dx)
    np.testing.assert_allclose(Vu, want_u, rtol=0, atol=1e-13 * np.max(np.abs(want_u)))
    np.testing.assert_allclose(Vv, want_v, rtol=0, atol=1e-13 * np.max(np.abs(want_v)))


def test_bernoulli_linear_drops_kinetic():
    p = _basin(nonlinear=False)
    s, _ = _random_state(p)
    np.testing.assert_allclose(bernoulli(s, p), p.gprime * s.h, rtol=1e-15)
    pn = _basin(nonlinear=True)
    Bn = bernoulli(s, pn)
    ke = 0.25 * (s.u[:, :-1] ** 2 + s.u[:, 1:] ** 2 + s.v[:-1] ** 2 + s.v[1:] ** 2)
    np.testing.assert_allclose(Bn, pn.gprime * s.h + ke, rtol=1e-14)
