"""Courant numbers from midpoint departure points (spec §5.6.2).

The swept length of a face is the distance to its departure point under the
wind along the sweep. With w varying along the axis the face-wind value w·Δt
is off by ½·w·(∂w/∂s)·Δt² per step; the midpoint rule is off by O(Δt³).
"""

import numpy as np
import pytest

from climt_fv.grids._departure import midpoint_courant
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.grids.latlon import LatLonGrid


def test_uniform_wind_is_w_dt():
    w = np.full((3, 8), 2.5)
    np.testing.assert_allclose(midpoint_courant(w, 0.4, periodic=True), 1.0, rtol=1e-15)
    c = midpoint_courant(np.full((3, 9), -2.5), 0.4, periodic=False)
    np.testing.assert_array_equal(c[:, [0, -1]], 0.0)
    np.testing.assert_allclose(c[:, 1:-1], -1.0, rtol=1e-15)
    # along a leading axis
    c = midpoint_courant(np.full((9, 3), 2.5), 0.4, axis=0, periodic=False)
    np.testing.assert_array_equal(c[[0, -1]], 0.0)
    np.testing.assert_allclose(c[1:-1], 1.0, rtol=1e-15)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_linear_wind_third_order_per_step(sign):
    """Where w is linear, w(s) = w_0 + g·s, the departure distance from face k
    is (w_k/g)(1 − e^{−g·Δt}) = w_k·Δt(1 − ½gΔt + g²Δt²/6 − …). The wind
    between faces is a cubic, exact for a linear w, so the result is the
    midpoint rule's w_k·Δt(1 − ½gΔt): its error is w_k·g²·Δt³/6."""
    n = 33
    k = np.arange(n)
    g = sign * 0.02
    w = sign * (1.0 + 0.02 * k)
    errs = []
    for dt in (0.4, 0.2, 0.1):
        c = midpoint_courant(w, dt, periodic=False)[1:-1]
        wk = w[1:-1]
        exact = wk / g * (1 - np.exp(-g * dt))
        np.testing.assert_allclose(c, wk * dt * (1 - 0.5 * g * dt), rtol=1e-13)
        errs.append(np.max(np.abs(c - exact)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 2.9), orders


def _midpoint_true_wind(w_of, n, dt):
    """The midpoint rule with the true wind w_of(s) (cells per unit time):
    c_k = Δt·w(k − ½Δt·w_k). ``midpoint_courant`` differs from this only by
    its interpolation of the wind between faces."""
    k = np.arange(n, dtype=float)
    return dt * w_of(k - 0.5 * dt * w_of(k))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_midpoint_wind_interpolation_converges(sign):
    """At a fixed Courant number (Δt ∝ Δs, max |c| = 0.6), c converges to the
    midpoint rule with the true wind at 4th order or better.

    A straight line between the faces errs at the midpoint by
    ½·a(1 − a)·Δs²·∂²w/∂s², a = ½Δt·|w|/Δs: in cells that is ¼·Δt²·W·∂²W/∂x²
    (W the physical wind), O(Δt²) per step at a fixed grid, so the air mass
    of a split step drifts at O(Δt) in time (with a coefficient ∝ Δs). The
    cubic through the four faces around the midpoint errs by
    ≈ a·Δs⁴·∂⁴w/∂s⁴/12. Measured max |c − reference|, n = 32/64/128/256:
    linear 1.5e-3, 3.8e-4, 9.4e-5, 2.4e-5 (order 2.0); cubic 4.1e-5, 2.6e-6,
    1.6e-7, 1.0e-8 (order 4.0)."""
    errs = []
    for n in (32, 64, 128, 256):
        def w_of(s):
            x = 2 * np.pi * s / n
            return sign * n * (1.0 + 0.4 * np.sin(x) + 0.2 * np.cos(2 * x))
        dt = 0.6 / np.abs(w_of(np.arange(n))).max()
        c = midpoint_courant(w_of(np.arange(n)), dt, periodic=True)
        errs.append(np.max(np.abs(c - _midpoint_true_wind(w_of, n, dt))))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 3.8), (errs, orders)


def test_large_courant_wraps_periodic_row():
    """c ≈ 6 on 16 cells: the midpoint is three cells upstream and wraps. The
    reference is RK4 on the smooth wind, so this checks the indexing of the
    wrapped stencil, not the order: measured error 0.046 cells, face-wind 0.20."""
    n, dt = 16, 2.0
    k = np.arange(n, dtype=float)
    w = 3.0 + 0.1 * np.sin(2 * np.pi * k / n)
    c = midpoint_courant(w, dt, periodic=True)

    def wind(s):
        return 3.0 + 0.1 * np.sin(2 * np.pi * s / n)

    s = k.copy()  # RK4, 400 sub-steps, on the smooth wind
    h = dt / 400
    for _ in range(400):
        k1 = wind(s)
        k2 = wind(s - 0.5 * h * k1)
        k3 = wind(s - 0.5 * h * k2)
        k4 = wind(s - h * k3)
        s = s - h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    ref = k - s
    assert np.max(np.abs(c - ref)) < 0.06
    assert np.max(np.abs(w * dt - ref)) > 0.15


def test_bounded_midpoint_stays_on_axis():
    """Near a wall the cubic's four faces shift to stay on the axis; walls
    stay at 0."""
    w = np.array([0.0, 4.0, 4.0, 4.0, 0.0])
    c = midpoint_courant(w, 0.2, periodic=False)
    assert c[0] == 0.0 and c[-1] == 0.0
    # face 1: midpoint 1 − 0.4 = 0.6; the cubic through faces 0..3 (winds
    # 0, 4, 4, 4) there is 4 − 4·(1 − 0.6)(2 − 0.6)(3 − 0.6)/6 = 3.104
    assert c[1] == pytest.approx(0.2 * 3.104)
    # face 3: midpoint 2.6, the same cubic shifted (faces 1..4, winds 4, 4, 4, 0):
    # 4 − 4·(2.6 − 1)(2.6 − 2)(2.6 − 3)/(−6) = 4.256
    assert c[3] == pytest.approx(0.2 * 4.256)


def test_cartesian_courant_uses_departure_points():
    g = CartesianGrid((16,), (2.0,), (True,))
    u = 6.0 + np.sin(2 * np.pi * np.arange(16) / 16)
    np.testing.assert_allclose(g.courant(u, 0.3, -1), midpoint_courant(u / 2.0, 0.3, periodic=True))


def _v_stencils(g):
    """Each y-face's three faces for v's quadratic in latitude: k − 1, k, k + 1,
    shifted so that no polar face is used (v_y there is 0, not the cross-polar
    wind's limit): 1, 2, 3 for face 1 and n − 3, n − 2, n − 1 for face n − 1."""
    lo = np.clip(np.arange(g.nlat + 1) - 1, 1, g.nlat - 3)
    return (lo, lo + 1, lo + 2)


def _v_quadratic(g, v, faces, x, j):
    e = g.lat_edges
    out = 0.0
    for i in range(3):
        w = 1.0
        for t in range(3):
            if t != i:
                w = w * (x - e[faces[t]]) / (e[faces[i]] - e[faces[t]])
        out = out + w * v[faces[i], j]
    return out


def _swept_to_courant(g, phi_d):
    """c = (σ_face − σ_d)/Δσ_upwind in index direction, 0 on the polar faces."""
    e = g.lat_edges[:, None]
    swept = g._sign * (np.sin(e) - np.sin(phi_d))
    dsig = np.abs(np.diff(np.sin(g.lat_edges)))
    kk = np.arange(g.nlat + 1)[:, None]
    up = np.where(swept >= 0, np.clip(kk - 1, 0, g.nlat - 1), np.clip(kk, 0, g.nlat - 1))
    c = swept / dsig[up]
    c[[0, -1]] = 0.0
    return c


def _rk4_departure(f, phi0, dt, n=400):
    """φ_d from dφ/dt = f(φ), integrated back over Δt with RK4 in n steps."""
    p, h = phi0.copy(), -dt / n
    for _ in range(n):
        k1 = f(p)
        k2 = f(p + 0.5 * h * k1)
        k3 = f(p + 0.5 * h * k2)
        k4 = f(p + h * k3)
        p = p + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return p


@pytest.mark.parametrize("north_first", [True, False])
def test_latlon_courant_y_third_order_per_step(north_first):
    """Meridional: dφ/dt = v/a with v between faces the quadratic in latitude
    through three faces (``_v_stencils``); the swept area in σ = sin φ is
    exact, c = (σ_face − σ_d)/Δσ_upwind in index direction. Reference: RK4
    with 400 sub-steps on the same interpolated v (the midpoint rule's own
    error)."""
    g = LatLonGrid.from_sampling("gl", 16, north_first=north_first)
    a = g.radius
    phi = g.lat_edges[:, None]
    lon = g.lon[None, :]
    v = 30.0 * np.cos(phi) * np.sin(lon) + 10.0 * np.sin(2 * phi)  # northward, m/s
    faces = _v_stencils(g)
    cols = np.arange(g.nlon)[None, :]
    errs = []
    for dt in (3600.0, 1800.0, 900.0):
        c = g.courant_y(v, dt)
        assert np.all(c[[0, -1]] == 0.0)
        ref = _swept_to_courant(g, _rk4_departure(
            lambda p: _v_quadratic(g, v, [f[:, None] for f in faces], p, cols) / a, phi + 0 * lon, dt))
        assert np.max(np.abs(c)) < 1.0
        errs.append(np.max(np.abs(c - ref)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 2.7), (errs, orders)


def _polar_test_wind(lon, phi):
    """Northward wind with a part that vanishes at the poles (as LSPT2012's
    deformational flow, eq. 19), a cross-polar part and a zonally uniform part
    that grows away from the poles: m/s."""
    return 30.0 * np.sin(2 * lon) * np.cos(phi) + 15.0 * np.sin(lon) + 10.0 * np.sin(2 * phi)


@pytest.mark.parametrize("sampling", ["gl", "mw", "mwss", "dh"])
def test_latlon_courant_y_converges_at_polar_faces(sampling):
    """At a fixed Courant number (Δt ∝ Δφ, max |c_y| = 0.5), c_y converges to
    the exact swept area of the 1-D trajectory dφ/dt = v(λ, φ)/a along the
    column at 2nd order at every y-face, the faces next to the poles included.

    Near a pole, in colatitude x, the polar cell's Δσ ≈ x₁²/2 is O(Δφ²), not
    O(Δφ), so a departure error of O(Δt³) is first order in c there unless
    it is multiplied by something O(x). Taking the midpoint rule on
    dσ/dt = v·cos φ/a leaves an error ∝ Δt³·(v/a)²·∂²(v cos φ)/∂φ²/a, whose
    part −2·(∂v/∂φ)·sin φ does not vanish at the pole: with a cross-polar
    wind v_p and ∂v/∂φ ≠ 0 (both in ``_polar_test_wind``) face 1 converged at
    order 1.0, 0.82 (L = 64→128→256, gl), largest of all faces. Taking it on
    dφ/dt = v/a and the swept area as sin φ_f − sin φ_d multiplies the
    departure error by cos φ ≈ x: order 2.

    Measured max |c − exact| over all faces, L = 64/128/256: midpoint on the
    rate (quadratic in latitude) gl 1.33e-4, 6.64e-5, 3.75e-5, all on face 1;
    on φ gl 2.6e-5, 6.3e-6, 1.6e-6 (orders 2.06, 2.03; face 1 alone 1.64,
    1.84), mw and mwss 1.76, 1.89, dh 2.04, 2.02."""
    errs = []
    for L in (64, 128, 256):
        g = LatLonGrid.from_sampling(sampling, L)
        lon, e = g.lon[None, :], g.lat_edges[:, None]
        v = _polar_test_wind(lon, e)
        dt = 0.5 / np.abs(g.courant_y(v, 1.0)).max()
        exact = _swept_to_courant(g, _rk4_departure(lambda p: _polar_test_wind(lon, p) / g.radius,
                                                    e + 0 * lon, dt))
        errs.append(np.abs(g.courant_y(v, dt) - exact).max())
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 1.5), (errs, orders)
    assert errs[-1] < 5e-6, errs


def test_latlon_courant_y_keeps_its_digits_in_slow_winds():
    """At 1e-6 m/s the swept area is v·Δt·cos φ/a to 1e-10 of itself. Taken as a difference of two sines it was off by
    4e-6 of itself, and NumPy and JAX then disagreed next to the pole."""
    g = LatLonGrid.from_sampling("gl", 32)
    v, dt = 1e-6, 600.0
    c = g.courant_y(np.full((g.nlat + 1, 1), v), dt)[1:-1, 0]
    dsig = np.abs(np.diff(np.sin(g.lat_edges)))
    upwind = dsig[1:] if g._sign * v < 0 else dsig[:-1]
    np.testing.assert_allclose(c, g._sign * v * dt / g.radius * np.cos(g.lat_edges[1:-1]) / upwind, rtol=1e-8)


@pytest.mark.parametrize("north_first", [True, False])
def test_latlon_courant_y_where_the_wind_turns_before_it_arrives(north_first):
    """The swept area is over the area of the cell it was swept from, also where the wind at the midpoint of the way
    blows against the wind at the face."""
    lat = -90 + (np.arange(16) + 0.5) * 180 / 16
    g = LatLonGrid.from_latitudes(lat[::-1] if north_first else lat, 1, radius=1.0)
    faces = np.zeros(17)
    faces[[1, 2, 3]] = 0.05, 0.85, -0.8                                         # from the south pole
    v = (faces[::-1] if north_first else faces)[:, None]
    dt, e = 0.4, g.lat_edges
    k = 15 if north_first else 1
    stencil = [15, 14, 13] if north_first else [1, 2, 3]
    turned = dt * _v_quadratic(g, v, stencil, e[k] - 0.5 * dt * v[k, 0], 0)
    assert turned * v[k, 0] < 0
    phi_d = np.broadcast_to(e[:, None], v.shape).copy()
    phi_d[k] = e[k] - turned
    np.testing.assert_allclose(g.courant_y(v, dt)[k], _swept_to_courant(g, phi_d)[k], rtol=1e-12)
