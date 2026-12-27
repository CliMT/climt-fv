"""climt_fv.lcs.driver: per-mode time steps that land on the frame times,
the book frame reducer, and the memory and cost guards (NumPy path)."""

import math

import numpy as np
import pytest

from climt_fv.lcs import MODE1, Domain, Mode, driver, h_from_p, waves
from climt_fv.lcs.driver import ModeRun, book_frame, estimate, run_mode, run_modes
from climt_fv.shallow_water import SWState, geometry, max_stable_dt, rest_state, run

DAY = 86400.0
MODE2 = Mode(1.67, 400.0, 2.6e-8, 2.6e-8)


def _domain():
    # 20 × 20 cells of 0.5°; beta-plane at 0°N ± 5°.
    return Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta")


def _bump(domain, mode):
    p = domain.params(mode)
    g = geometry(p)
    x0, y0 = domain.x_of(5.0), domain.y_of(0.0)
    r = np.hypot(g.x_c[None, :] - x0, g.y_c[:, None] - y0)
    R = 2.0e5
    pres = np.where(r < R, 0.5 * 0.5 * (1 + np.cos(np.pi * r / R)), 0.0)  # p₀ = 0.5 m² s⁻²
    s = rest_state(p, phys=mode.phys(0.0))
    return SWState(s.u, s.v, h_from_p(pres, mode))


def _identity(s):
    return s


def test_two_modes_match_separate_runs():
    """Each mode run through the shared p and its own phys equals a direct
    run with that mode's own params: measured max difference 0 (bit-identical);
    bar 1e-13 relative."""
    d = _domain()
    modes = [MODE1, MODE2]
    init = [_bump(d, m) for m in modes]
    res = run_modes(d, modes, init, frame_interval=DAY, n_frames=3, snapshot=_identity,
                    backend="numpy")
    for m, s0, frames, dt, k in zip(modes, init, res.frames, res.dt, res.steps_per_frame):
        want = run(s0, d.params(m), dt, 3 * k, save_every=k, check_every=k).snapshots
        for got_f, want_f in zip(frames, want):
            np.testing.assert_allclose(got_f, want_f, rtol=1e-13, atol=1e-13 * m.H)


def test_tracers_are_refused():
    """A mode's wind is only a part of the wind that carries a tracer."""
    d = _domain()
    s = _bump(d, MODE1)
    with pytest.raises(ValueError, match="tracers"):
        run_modes(d, [MODE1], [s._replace(tracers=s.h[None])], frame_interval=DAY, n_frames=1, backend="numpy")


def test_frames_align():
    d = _domain()
    modes = [MODE1, MODE2]
    res = run_modes(d, modes, frame_interval=0.5 * DAY, n_frames=4, backend="numpy")
    assert isinstance(res, ModeRun)
    np.testing.assert_allclose(res.t, 0.5 * DAY * np.arange(1, 5), rtol=0, atol=0)
    p = d.params(modes[0])
    for m, dt, k in zip(modes, res.dt, res.steps_per_frame):
        assert dt * k == pytest.approx(0.5 * DAY, rel=1e-12)
        limit = max_stable_dt(p, 0.9, m.phys(0.0))
        assert dt <= limit * (1 + 1e-12)
        assert k == math.ceil(0.5 * DAY / limit)
    # The slower mode gets the longer step.
    assert res.dt[1] > res.dt[0]
    # Book frames: cropped float32 p, d, u, v, one per frame.
    f = res.frames[0]
    assert set(f) == {"p", "d", "u", "v"}
    assert f["p"].dtype == np.float32
    assert f["p"].shape == (4, d.ny, d.nx_interior)
    assert f["u"].shape == (4, d.ny, d.nx_interior + 1)
    assert f["v"].shape == (4, d.ny + 1, d.nx_interior)
    # At rest with no wind, everything stays 0.
    assert np.all(f["p"] == 0.0)


def test_book_frame_crops_and_scales():
    d = Domain(0.0, 10.0, -5.0, 5.0, 0.5, "f", lat0=20.0, open_east=True)
    s = _bump(d, MODE1)
    fr = book_frame(d, MODE1)(s)
    pres = (s.h - MODE1.H) * MODE1.c**2 / MODE1.H
    np.testing.assert_allclose(fr["p"], pres[d.crop_c].astype(np.float32))
    np.testing.assert_allclose(fr["d"], (pres / 9.81)[d.crop_c].astype(np.float32), rtol=1e-6)
    assert fr["u"].shape == s.u[d.crop_u].shape and fr["v"].shape == s.v[d.crop_v].shape


def test_run_mode_single():
    d = _domain()
    s0 = _bump(d, MODE1)
    one = run_mode(d, MODE1, s0, frame_interval=DAY, n_frames=2, backend="numpy")
    both = run_modes(d, [MODE1], [s0], frame_interval=DAY, n_frames=2, backend="numpy")
    np.testing.assert_array_equal(one.frames[0]["p"], both.frames[0]["p"])
    assert np.abs(one.frames[0]["p"]).max() > 0


def test_estimate():
    d = _domain()
    est = estimate(d, [MODE1, MODE2], 0.0, DAY, 10)
    p = d.params(MODE1)
    ks = [math.ceil(DAY / max_stable_dt(p, 0.9, m.phys(0.0))) for m in (MODE1, MODE2)]
    assert est["steps"] == [10 * k for k in ks]
    assert est["cell_steps"] == sum(est["steps"]) * d.nx * d.ny
    per_frame = 4 * (2 * d.ny * d.nx_interior + d.ny * (d.nx_interior + 1)
                     + (d.ny + 1) * d.nx_interior)
    assert est["frame_bytes"] == 2 * 10 * per_frame
    # A custom reducer is measured on a rest state.
    est1 = estimate(d, [MODE1], 0.0, DAY, 10, snapshot=lambda s: s.h[:, 0])
    assert est1["frame_bytes"] == 10 * d.ny * 8


def test_memory_guard(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("run must not be called")

    monkeypatch.setattr(driver, "run", boom)
    d = _domain()
    with pytest.raises(ValueError, match="GB"):
        run_modes(d, [MODE1], frame_interval=DAY, n_frames=100, backend="numpy",
                  memory_limit=1e4)


def test_cost_warning(monkeypatch):
    monkeypatch.setattr(driver, "CELL_STEPS_BUDGET", 1.0)
    d = _domain()
    with pytest.warns(UserWarning, match="cell-steps"):
        run_modes(d, [MODE1], frame_interval=DAY, n_frames=1, backend="numpy")


def test_bad_arguments():
    d = _domain()
    with pytest.raises(ValueError, match="backend"):
        run_modes(d, [MODE1], frame_interval=DAY, n_frames=1, backend="torch")
    with pytest.raises(ValueError, match="initial"):
        run_modes(d, [MODE1, MODE2], [None], frame_interval=DAY, n_frames=1, backend="numpy")
    with pytest.raises(ValueError, match="mode"):
        run_modes(d, [], frame_interval=DAY, n_frames=1, backend="numpy")
    # An initial state built on another grid (here: another res) is refused
    # before stepping, naming the field and both shapes.
    other = Domain(d.lon_w, d.lon_e, d.lat_s, d.lat_n, 2 * d.res, d.coriolis)
    wrong = rest_state(other.params(MODE1), phys=MODE1.phys(0.0))
    with pytest.raises(ValueError, match="grid needs"):
        run_modes(d, [MODE1], [wrong], frame_interval=DAY, n_frames=1, backend="numpy")


def test_a_slow_mode_may_have_a_negative_h():
    """A mode's h only stands for its pressure, h = H(1 + g·d/c²). At c = 0.6 m/s a sea level of −6 cm makes it
    negative, and the linear run is as good as any: it is that of a wave ten times smaller, times ten."""
    d = Domain(0.0, 60.0, -10.0, 10.0, 1.0, "equatorial", periodic_x=True)
    m = Mode(0.6, 250.0)
    large, small = (waves.yanai_packet(d, m, d0=d0) for d0 in (0.10, 0.01))
    assert large.h.min() < 0 < small.h.min()
    a, b = (run_mode(d, m, s, frame_interval=DAY, n_frames=2, snapshot=_identity, backend="numpy").frames[0]
            for s in (large, small))
    np.testing.assert_allclose(a.v, 10 * b.v, rtol=1e-9, atol=1e-12)


def test_no_tracers_as_none():
    d = _domain()
    s = _bump(d, MODE1)
    kw = dict(frame_interval=DAY, n_frames=1, backend="numpy")
    a = run_mode(d, MODE1, s, **kw)
    b = run_modes(d, [MODE1], [(s.u, s.v, s.h, None)], **kw)
    assert np.array_equal(a.frames[0]["p"], b.frames[0]["p"])
    with pytest.raises(ValueError, match="tracers"):
        run_modes(d, [MODE1], [(s.u, s.v, s.h, 0.0)], **kw)
    with pytest.raises(ValueError, match="n_frames"):
        run_modes(d, [MODE1], frame_interval=DAY, n_frames=True, backend="numpy")
