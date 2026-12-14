"""SWParams, SWState and C-grid geometry for the shallow-water core."""

import math

import numpy as np
import pytest

from climt_fv.shallow_water import SWParams, geometry, rest_state


@pytest.mark.parametrize(
    "px, py", [(False, False), (True, False), (True, True)]
)
def test_shapes_all_topologies(px, py):
    p = SWParams(nx=12, ny=8, periodic_x=px, periodic_y=py, beta=0.0 if py else 2e-11)
    s = rest_state(p)
    nxu = 12 + (0 if px else 1)
    nyv = 8 + (0 if py else 1)
    assert s.u.shape == (8, nxu)
    assert s.v.shape == (nyv, 12)
    assert s.h.shape == (8, 12)
    assert s.h.dtype == np.float64
    assert np.all(s.u == 0) and np.all(s.v == 0) and np.all(s.h == p.H)
    g = geometry(p)
    assert g.grid.face_shape(-1) == s.u.shape
    assert g.grid.face_shape(-2) == s.v.shape
    assert g.x_f.shape == (nxu,) and g.y_f.shape == (nyv,)
    assert g.f_u.shape == (8, 1) and g.f_v.shape == (nyv, 1) and g.f_q.shape == (nyv, 1)
    assert g.tau_u.shape == (8, 1)
    assert g.wall_u.shape == (nxu,) and g.wall_v.shape == (nyv,)
    assert g.wall_u.dtype == bool
    assert g.wall_u[0] == (not px) and g.wall_u[-1] == (not px)
    assert g.wall_v[0] == (not py) and g.wall_v[-1] == (not py)
    assert not g.wall_u[1:-1].any() and not g.wall_v[1:-1].any()


def test_coordinates_and_f():
    p = SWParams(nx=12, ny=8)
    g = geometry(p)
    assert g.x_f[0] == 0
    assert g.x_f[-1] == pytest.approx(p.Lx)
    assert g.y_f[-1] == pytest.approx(p.Ly)
    np.testing.assert_allclose(g.x_c, (np.arange(12) + 0.5) * g.dx)
    np.testing.assert_allclose(g.y_c, (np.arange(8) + 0.5) * g.dy)
    np.testing.assert_allclose(g.f_v[:, 0], p.f0 + p.beta * (g.y_f - p.Ly / 2))
    np.testing.assert_allclose(g.f_q[:, 0], p.f0 + p.beta * (g.y_f - p.Ly / 2))
    np.testing.assert_allclose(g.f_u[:, 0], p.f0 + p.beta * (g.y_c - p.Ly / 2))


def test_wind_profiles():
    for wind, k in [("single", 1), ("double", 2)]:
        p = SWParams(nx=12, ny=8, wind=wind)
        g = geometry(p)
        np.testing.assert_allclose(
            g.tau_u[:, 0], -p.tau0 * np.cos(k * math.pi * g.y_c / p.Ly)
        )
    g = geometry(SWParams(nx=12, ny=8, wind="none"))
    assert np.all(g.tau_u == 0)


def test_non_square():
    p = SWParams(nx=30, ny=20, Lx=3e6, Ly=1e6)
    g = geometry(p)
    s = rest_state(p)
    assert g.dx == pytest.approx(1e5)
    assert g.dy == pytest.approx(5e4)
    assert s.u.shape == (20, 31)
    assert s.v.shape == (21, 30)
    assert g.x_c.shape == (30,) and g.x_f.shape == (31,)
    assert g.y_c.shape == (20,) and g.y_f.shape == (21,)
    assert g.x_f[-1] == pytest.approx(3e6)
    assert g.y_f[-1] == pytest.approx(1e6)
    np.testing.assert_allclose(g.x_c, (np.arange(30) + 0.5) * g.dx)
    np.testing.assert_allclose(g.y_c, (np.arange(20) + 0.5) * g.dy)
    assert g.tau_u.shape == (20, 1)
    assert g.f_u.shape == (20, 1)
    assert g.f_v.shape == (21, 1)
    assert g.wall_u.shape == (31,)
    assert g.wall_v.shape == (21,)


@pytest.mark.parametrize(
    "kw",
    [
        {"wind": "triple"},
        {"walls": "slippery"},
        {"pv_scheme": "foo"},
        {"H": 0.0},
        {"gprime": -1.0},
        {"Lx": 0.0},
        {"Ly": -1.0},
        {"rho0": 0.0},
        {"rho0": -1025.0},
        {"rho0": float("nan")},
        {"nx": 3},
        {"ny": 3},
        {"r": -1e-6},
        {"A": -1.0},
        {"r": float("nan")},
        {"A": float("nan")},
        {"nx": 12.5},
        {"ny": 8.0},
        {"periodic_y": True, "beta": 2e-11},
    ],
)
def test_invalid_params(kw):
    with pytest.raises(ValueError):
        SWParams(**kw)


def test_params_hashable():
    assert hash(SWParams()) == hash(SWParams())
