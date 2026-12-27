"""climt_fv.lcs.domain: modes, degree-based basins (book App. C) and winds in degrees."""

import math

import numpy as np
import pytest

from climt_fv.lcs import (BETA_EQ, BOOK_SPONGE, MODE1, OMEGA, RE, SMOOTH_SPONGE, Domain, Mode,
                          h_from_p, p_from_h, sea_level)
from climt_fv.lcs.domain import G
from climt_fv.shallow_water import SWPhys, geometry

DEG = RE * math.pi / 180.0


def test_extended_domain():
    d = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "beta", open_west=True, open_east=True)
    p = d.params(MODE1)
    assert p.Lx == pytest.approx((100.0 - 40.0 + 40.0) * DEG, rel=1e-14)
    assert p.Ly == pytest.approx(30.0 * DEG, rel=1e-14)
    assert p.nx == (100 - 40 + 40) / 0.25 and p.ny == 30 / 0.25
    assert sorted(s.side for s in p.sponges) == ["east", "west"]
    assert all(s.ramps == BOOK_SPONGE[1] for s in p.sponges)
    assert d.lon_c[0] == 40.0 + 0.125
    assert d.lon_c.size == 240 and d.lat_c.size == 120
    assert d.lon_u[0] == 40.0 and d.lon_u[-1] == pytest.approx(100.0) and d.lon_u.size == 241
    assert d.lat_v.size == 121
    # The crop slices pick the interior out of the extended fields.
    g = geometry(p)
    x_c = g.x_c[d.crop_c[1]]
    np.testing.assert_allclose(x_c, d.x_of(d.lon_c), rtol=1e-13)
    np.testing.assert_allclose(g.x_f[d.crop_u[1]], d.x_of(d.lon_u), rtol=1e-13)
    np.testing.assert_allclose(g.y_c[d.crop_c[0]], d.y_of(d.lat_c), rtol=1e-13)
    assert np.zeros((p.ny, p.nx))[d.crop_c].shape == (120, 240)
    assert np.zeros((p.ny + 1, p.nx))[d.crop_v].shape == (121, 240)
    assert np.zeros((p.ny, p.nx + 1))[d.crop_u].shape == (120, 241)
    # The sponges are confined to the extensions: zero on the interior.
    assert np.all(g.sponge_h[0, d.crop_c[1]] == 0.0)


def test_smooth_sponge_and_one_open_side():
    d = Domain(40.0, 100.0, -10.0, 20.0, 0.5, "f", open_east=True, sponge="smooth")
    p = d.params(MODE1)
    assert p.Lx == pytest.approx((60.0 + SMOOTH_SPONGE[0]) * DEG, rel=1e-14)
    assert [s.side for s in p.sponges] == ["east"]
    assert d.lon_c[0] == 40.25 and d.crop_c[1].start == 0


def test_closed_and_periodic():
    d = Domain(0.0, 30.0, -5.0, 5.0, 0.5, "f", lat0=30.0)
    p = d.params(MODE1)
    assert p.sponges == () and not p.periodic_x and p.nx == 60
    dp = Domain(0.0, 30.0, -5.0, 5.0, 0.5, "f", lat0=30.0, periodic_x=True)
    pp = dp.params(MODE1)
    assert pp.periodic_x and dp.lon_u.size == 60
    with pytest.raises(ValueError, match="periodic"):
        Domain(0.0, 30.0, -5.0, 5.0, 0.5, "f", periodic_x=True, open_west=True)


def test_equatorial_coriolis():
    d = Domain(40.0, 100.0, -20.0, 20.0, 0.25, "equatorial", periodic_x=True)
    p = d.params(MODE1)
    g = geometry(p)
    j = int(np.argmin(np.abs(d.lat_v)))
    assert d.lat_v[j] == 0.0
    assert g.f_v[d.crop_v[0]][j, 0] == 0.0
    assert p.f0 == 0.0 and p.beta == BETA_EQ
    assert BETA_EQ == pytest.approx(2.29e-11, rel=2e-3)


def test_equator_misaligned_raises():
    with pytest.raises(ValueError, match="equator"):
        Domain(40.0, 100.0, -20.1, 19.9, 0.25, "equatorial")


def test_grid_misaligned_raises():
    with pytest.raises(ValueError, match="whole number"):
        Domain(40.0, 100.1, -20.0, 20.0, 0.25, "equatorial")


def test_beta_plane_reference():
    d = Domain(40.0, 100.0, 10.0, 40.0, 0.25, "beta")
    p = d.params(MODE1)
    g = geometry(p)
    th0 = 25.0
    j = int(np.argmin(np.abs(d.lat_v - th0)))
    assert d.lat_v[j] == th0
    f_row = g.f_v[d.crop_v[0]][j, 0]
    assert f_row == pytest.approx(2 * OMEGA * math.sin(math.radians(th0)), rel=1e-14)
    assert p.beta == pytest.approx(2 * OMEGA * math.cos(math.radians(th0)) / RE, rel=1e-14)
    # f-plane at an explicit latitude.
    pf = Domain(40.0, 100.0, 10.0, 40.0, 0.25, "f", lat0=30.0).params(MODE1)
    assert pf.beta == 0.0 and pf.f0 == pytest.approx(OMEGA, rel=1e-14)


def test_wind_in_degrees():
    d = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "beta", open_west=True)
    w = d.wind("x", lon_m=60.0, dlon=20.0, lat_m=0.0, dlat=10.0, lat_plateau=2.0,
               time="sin", period_days=90.0)
    assert w.x_m == d.x_of(60.0) and w.dx == pytest.approx(20.0 * DEG, rel=1e-14)
    assert w.y_m == d.y_of(0.0) and w.dy == pytest.approx(10.0 * DEG, rel=1e-14)
    assert w.y_plateau == pytest.approx(2.0 * DEG, rel=1e-14)
    assert w.period == 90.0 * 86400.0 and w.tau0 == 0.15
    assert d.x_of(40.0) == pytest.approx(20.0 * DEG, rel=1e-14)
    assert d.y_of(-10.0) == 0.0
    u = d.wind("y")
    assert u.x_m is None and u.y_m is None and u.component == "y"
    # The spec goes into params.
    p = d.params(MODE1, winds=(w,))
    assert p.winds == (w,) and p.wind == "none"


def test_wind_patch_warnings():
    # Equatorial β, so that the resolution check (R₀ is 12 cells at 0.25°) stays quiet; on a
    # mid-latitude β-plane up to 20°N, c/|f| at the poleward edge is only 1.9 cells.
    d = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "equatorial", open_west=True, open_east=True)
    # The book sponge on an open west side warns on its own (gate 3); the
    # wind checks are what is left after that warning.
    base = d.regime_warnings(MODE1)
    assert len(base) == 1 and "smooth" in base[0]

    def wind_msgs(w):
        return [m for m in d.regime_warnings(MODE1, winds=(w,)) if m not in base]

    inside = d.wind("x", lon_m=70.0, dlon=20.0, lat_m=5.0, dlat=10.0)
    assert wind_msgs(inside) == []
    into = d.wind("x", lon_m=105.0, dlon=20.0)  # 95–115°E; sponge from 106.5°E
    msgs = wind_msgs(into)
    assert len(msgs) == 1 and "sponge" in msgs[0]
    flat = d.wind("x", lon_m=70.0, dlon=20.0, x_flat="west")
    assert any("sponge" in m for m in wind_msgs(flat))
    out_x = d.wind("x", lon_m=130.0, dlon=10.0)
    assert any("outside" in m for m in wind_msgs(out_x))
    out_y = d.wind("y", lon_m=70.0, dlon=10.0, lat_m=40.0, dlat=10.0)
    msgs = wind_msgs(out_y)
    assert len(msgs) == 1 and "outside" in msgs[0]
    # A closed basin has no sponge to reach.
    closed = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "equatorial")
    assert closed.regime_warnings(MODE1, winds=(d.wind("x"),)) == []


def test_mode_phys():
    m = Mode(2.65, 278.6, 2.6e-8, 2.6e-8)
    ph = m.phys(500.0)
    assert isinstance(ph, SWPhys)
    assert ph == (2.65**2 / 278.6, 278.6, 2.6e-8 / 2.65**2, 2.6e-8 / 2.65**2, 500.0)
    assert MODE1 == Mode(2.65, 1 / 3.59e-3)
    with pytest.raises(ValueError):
        Mode(0.0, 278.6)
    with pytest.raises(ValueError):
        Mode(2.65, 278.6, A=-1.0)


def test_params_from_mode():
    m = Mode(2.65, 278.6, 2.6e-8, 1.3e-8)
    p = Domain(0.0, 30.0, -5.0, 5.0, 0.5, "f", lat0=30.0).params(m, nu_h=500.0)
    assert p.phys() == m.phys(500.0)
    assert not p.nonlinear and p.walls == "no-slip" and p.wind == "none"


def test_p_h_roundtrip():
    m = MODE1
    h = m.H + np.array([-3.0, 0.0, 7.5])
    p = p_from_h(h, m)
    gprime = m.c**2 / m.H
    np.testing.assert_allclose(gprime * (h - m.H), p, rtol=1e-15)
    np.testing.assert_allclose(h_from_p(p, m), h, rtol=1e-15)
    np.testing.assert_allclose(sea_level(p), p / G, rtol=1e-15)


def test_book_sponge_west_warning():
    """The book sponge reflects 8.4% of a 45-day Rossby packet at an open
    west side (gate 3, 0.25°), above the 5% target: regime_warnings points
    to the smooth sponge. An open east side (Kelvin waves, 0.01%) and the
    smooth sponge on the west (1.2%) stay quiet."""
    west = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "equatorial", open_west=True)
    msgs = west.regime_warnings(MODE1)
    assert len(msgs) == 1 and "sponge='smooth'" in msgs[0]
    east = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "equatorial", open_east=True)
    assert east.regime_warnings(MODE1) == []
    smooth = Domain(40.0, 100.0, -10.0, 20.0, 0.25, "equatorial", open_west=True, sponge="smooth")
    assert smooth.regime_warnings(MODE1) == []


def test_a_basin_without_open_sides_needs_no_sponge_width():
    """L_d (20°) must be a whole number of cells only where there is a sponge."""
    d = Domain(0.0, 30.0, 0.0, 9.0, 3.0, "beta")
    assert (d.nx, d.ny) == (10, 3) and d.crop_c == (slice(0, 3), slice(0, 10))
    with pytest.raises(ValueError, match="sponge width"):
        Domain(0.0, 30.0, 0.0, 9.0, 3.0, "beta", open_east=True)


def test_a_patch_across_the_seam_of_a_cyclic_basin():
    """It blows on both sides of the seam, and does not lie outside, wherever its longitude is counted from."""
    d = Domain(0.0, 360.0, -10.0, 10.0, 1.0, "equatorial", periodic_x=True)
    east, west = (geometry(d.params(MODE1, winds=(d.wind("x", lon_m=lon, dlon=20.0),))).tau_terms[0][1][0]
                  for lon in (358.0, -2.0))
    np.testing.assert_allclose(east, west, atol=1e-14)
    np.testing.assert_allclose(east[[354, 358, 2]], [0.15 * 0.5 * (1 + math.cos(0.4 * math.pi)), 0.15,
                                                     0.15 * 0.5 * (1 + math.cos(0.4 * math.pi))])
    outside = [m for m in d.regime_warnings(MODE1, winds=(d.wind("x", lon_m=-15.0, dlon=20.0),)) if "outside" in m]
    assert outside == []
