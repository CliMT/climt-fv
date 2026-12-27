"""Traced physical scalars (SWPhys) and the run snapshot hook (NumPy)."""

import dataclasses

import numpy as np
import pytest

from climt_fv.shallow_water import (
    SWParams,
    SWPhys,
    SWState,
    geometry,
    max_stable_dt,
    run,
    tendency,
)


def _random_state(p, seed=0):
    rng = np.random.default_rng(seed)
    g = geometry(p)
    u = 0.1 * rng.standard_normal((p.ny, g.x_f.size))
    v = 0.1 * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1.0 + 0.1 * rng.standard_normal((p.ny, p.nx)))
    u = np.where(g.wall_u[None, :], 0.0, u)
    v = np.where(g.wall_v[:, None], 0.0, v)
    return SWState(u, v, h)


def _pair(nonlinear):
    pa = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6, nonlinear=nonlinear)
    pb = dataclasses.replace(pa, gprime=0.031, H=420.0, r=3.5e-6, A=1.3e4)
    return pa, pb


def _rel(a, b):
    return max(float(np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300))
               for x, y in zip(a[:3], b[:3]))


def test_phys_fields():
    p = SWParams()
    ph = p.phys()
    assert isinstance(ph, SWPhys)
    assert ph == SWPhys(gprime=p.gprime, H=p.H, r=p.r, gamma_h=0.0, A=p.A)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_phys_default_matches_params(nonlinear):
    p, _ = _pair(nonlinear)
    s = _random_state(p)
    a, _ = tendency(s, p)
    b, _ = tendency(s, p, phys=p.phys())
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_phys_overrides_params(nonlinear):
    """tendency(s, pa, phys=pb.phys()) equals tendency(s, pb): measured max
    relative difference 0 (linear and nonlinear); bar 1e-14."""
    pa, pb = _pair(nonlinear)
    s = _random_state(pb)
    got, flux_got = tendency(s, pa, phys=pb.phys())
    ref, flux_ref = tendency(s, pb)
    assert _rel(got, ref) < 1e-14
    assert _rel(flux_got, flux_ref) < 1e-14


def test_max_stable_dt_phys():
    pa, pb = _pair(False)
    assert max_stable_dt(pa, phys=pb.phys()) == max_stable_dt(pb)


def test_run_phys_matches_params():
    pa, pb = _pair(False)
    s = _random_state(pb)
    dt = min(max_stable_dt(pa), max_stable_dt(pb))
    got = run(s, pa, dt, 12, phys=pb.phys())
    ref = run(s, pb, dt, 12)
    assert _rel(got.state, ref.state) < 1e-14


def test_run_phys_dt_check_uses_phys():
    """The dt stability check sees phys, not p: a dt that is stable for p
    but not for phys is refused."""
    pa = SWParams(nx=14, ny=11, Lx=1.4e6, Ly=1.65e6)
    pb = dataclasses.replace(pa, H=4.0 * pa.H)
    dt = max_stable_dt(pa)
    assert dt > max_stable_dt(pb, safety=1.0)
    with pytest.raises(ValueError, match="stability limit"):
        run(_random_state(pa), pa, dt, 2, phys=pb.phys())


def test_snapshot_hook():
    p, _ = _pair(False)
    s = _random_state(p)
    dt = max_stable_dt(p)
    full = run(s, p, dt, 20, save_every=5, check_every=7)
    cut = run(s, p, dt, 20, save_every=5, check_every=7, snapshot=lambda st: st.h[:, 0])
    assert cut.snapshots.shape == (4, p.ny)
    np.testing.assert_array_equal(cut.snapshots, full.snapshots.h[:, :, 0])
    np.testing.assert_array_equal(cut.state.h, full.state.h)


def test_snapshot_hook_no_saves():
    p, _ = _pair(False)
    s = _random_state(p)
    res = run(s, p, max_stable_dt(p), 3, save_every=5, snapshot=lambda st: st.h[:, 0])
    assert res.snapshots.shape == (0, p.ny)


@pytest.mark.parametrize("name, value", [("H", -5.0), ("gprime", 0.0), ("r", -1e-6), ("A", -1.0), ("gamma_h", -1e-9),
                                         ("H", float("nan")), ("r", float("nan"))])
def test_run_refuses_what_the_params_refuse(name, value):
    p = SWParams(nx=8, ny=8)
    with pytest.raises(ValueError, match=f"phys.{name}"):
        run(_random_state(p), p, 100.0, 2, phys=p.phys()._replace(**{name: value}))
