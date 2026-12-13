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
    """On a cell where w is linear, w(s) = w_k + g·(s − k), the departure
    distance is (w_k/g)(1 − e^{−g·Δt}) = w_k·Δt(1 − ½gΔt + g²Δt²/6 − …). The
    midpoint rule gives w_k·Δt(1 − ½gΔt): its error is w_k·g²·Δt³/6."""
    n = 32
    k = np.arange(n)
    w = sign * (1.0 + 0.4 * np.sin(2 * np.pi * k / n))
    errs = []
    for dt in (0.4, 0.2, 0.1):
        c = midpoint_courant(w, dt, periodic=True)
        # the upwind neighbour face: k−1 for w > 0, k+1 for w < 0
        g = sign * (w - np.roll(w, int(sign)))  # dw/ds on the upwind cell
        exact = np.where(g == 0, w * dt, w / np.where(g == 0, 1, g) * (1 - np.exp(-g * dt)))
        np.testing.assert_allclose(c, w * dt * (1 - 0.5 * g * dt), rtol=1e-13)
        errs.append(np.max(np.abs(c - exact)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 2.9), orders


def test_large_courant_wraps_periodic_row():
    """c ≈ 6 on 16 cells: the midpoint is three cells upstream and wraps. The
    path crosses several kinks of the piecewise-linear wind, so this checks the
    indexing, not the order: measured error 0.047 cells, face-wind 0.20."""
    n, dt = 16, 2.0
    k = np.arange(n, dtype=float)
    w = 3.0 + 0.1 * np.sin(2 * np.pi * k / n)
    c = midpoint_courant(w, dt, periodic=True)

    def wind(s):
        return np.interp(s, k, w, period=n)

    s = k.copy()  # RK4, 400 sub-steps, on the same piecewise-linear wind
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
    """Near a wall the midpoint is clipped to the axis; walls stay at 0."""
    w = np.array([0.0, 4.0, 4.0, 4.0, 0.0])
    c = midpoint_courant(w, 0.2, periodic=False)
    assert c[0] == 0.0 and c[-1] == 0.0
    # face 1: midpoint 1 − 0.4 = 0.6, w there 0.4·0 + 0.6·4 = 2.4
    assert c[1] == pytest.approx(0.2 * 2.4)
    np.testing.assert_allclose(c[2:4], 0.8)


def test_cartesian_courant_uses_departure_points():
    g = CartesianGrid((16,), (2.0,), (True,))
    u = 6.0 + np.sin(2 * np.pi * np.arange(16) / 16)
    np.testing.assert_allclose(g.courant(u, 0.3, -1), midpoint_courant(u / 2.0, 0.3, periodic=True))


@pytest.mark.parametrize("north_first", [True, False])
def test_latlon_courant_y_third_order_per_step(north_first):
    """Meridional: σ = sin φ, dσ/dt = v·cos φ/a with the face rates linear in
    latitude; c = (σ_face − σ_d)/Δσ_upwind in index direction. Reference: RK4
    with 400 sub-steps on the same interpolated rate."""
    g = LatLonGrid.from_sampling("gl", 16, north_first=north_first)
    a = g.radius
    phi = g.lat_edges[:, None]
    lon = g.lon[None, :]
    v = 30.0 * np.cos(phi) * np.sin(lon) + 10.0 * np.sin(2 * phi)  # northward, m/s
    rate = v * np.cos(phi) / a
    order = np.argsort(g.lat_edges)
    pe = g.lat_edges[order]

    def rate_at(sig, j):
        return np.interp(np.arcsin(np.clip(sig, -1, 1)), pe, rate[order, j])

    dsig = np.abs(np.diff(np.sin(g.lat_edges)))
    errs = []
    for dt in (3600.0, 1800.0, 900.0):
        c = g.courant_y(v, dt)
        assert np.all(c[[0, -1]] == 0.0)
        ref = np.zeros_like(c)
        for j in range(g.nlon):
            s0 = np.sin(g.lat_edges)
            s = s0.copy()
            h = dt / 400
            for _ in range(400):
                k1 = rate_at(s, j)
                k2 = rate_at(s - 0.5 * h * k1, j)
                k3 = rate_at(s - 0.5 * h * k2, j)
                k4 = rate_at(s - h * k3, j)
                s = s - h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            w = g._sign * (s0 - s)  # swept σ, index direction
            kk = np.arange(g.nlat + 1)
            up = np.where(w >= 0, np.clip(kk - 1, 0, g.nlat - 1), np.clip(kk, 0, g.nlat - 1))
            ref[:, j] = w / dsig[up]
        ref[[0, -1]] = 0.0
        assert np.max(np.abs(c)) < 1.0
        errs.append(np.max(np.abs(c - ref)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(orders > 2.7), (errs, orders)
