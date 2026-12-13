"""The 2-D case library, the time-step rule, the runner and the results file
(spec 2026-12-13 §5.2, §5.6).

Equation numbers are those of Lauritzen, Skamarock, Prather and Taylor (2012),
GMD 5, 887-901 (LSPT2012).
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from validation.cases import lauritzen2012 as lz
from validation.run import Run2D, append_result, results_path, run_2d, steps_per_period

DATA = Path(__file__).resolve().parent / "data"
DL32 = 360.0 / 63  # the equatorial Δλ of the L = 32 GL grid, 2L − 1 = 63 longitudes


def test_steps_rule():
    """Spec §5.2: published steps win; otherwise CN held, Δt ∝ Δλ from 1.5°."""
    assert steps_per_period(1.5, 0.2) == 2400
    assert steps_per_period(0.75, 0.2) == 7200
    assert steps_per_period(1.0, 1.2) == 720
    assert steps_per_period(0.25, 0.8) == 4320
    with pytest.raises(ValueError, match="CN"):
        steps_per_period(1.0, 0.5)


def test_gl_map():
    """Global Constraints' resolution map; every L is the GL grid nearest that Δλ."""
    assert lz.GL_L == {2.0: 90, 1.5: 120, 1.25: 144, 1.0: 180, 0.75: 240, 0.5: 360,
                       0.25: 720, 0.125: 1440}
    for dl, L in lz.GL_L.items():
        assert abs(360 / (2 * L - 1) - dl) <= 0.5 * (360 / (2 * L - 3) - 360 / (2 * L + 1))


def test_moved_cases_unchanged():
    """The case functions moved out of tests/test_sphere_transport.py give the
    arrays they gave before the move, on the L = 16 GL grid. The reference file
    was written at 245b99d by calling that file's functions:
    gaussian_hills, cosine_bells (b = 0.1 and b = 0), slotted_cylinders,
    _gaussian_hill(λ, θ, 3π/2, 0), and both flows' (u, v) at t = 0 and 0.3 T
    with R = the grid radius."""
    ref = np.load(DATA / "lauritzen2012_L16.npz")
    grid = LatLonGrid.from_sampling("gl", 16)
    lon, lat = lz.cell_centres(grid)
    got = {
        "gaussian_hills": lz.gaussian_hills(lon, lat),
        "cosine_bells": lz.cosine_bells(lon, lat),
        "cosine_bells_b0": lz.cosine_bells(lon, lat, b=0.0),
        "slotted_cylinders": lz.slotted_cylinders(lon, lat),
        "gaussian_hill_3pi2": lz.gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0),
    }
    for name, w in (("nondivergent", lz.nondivergent_winds), ("divergent", lz.divergent_winds)):
        for t in (0.0, 0.3):
            got[f"{name}_u_t{t}"], got[f"{name}_v_t{t}"] = w(lon, lat, t * lz.PERIOD, grid.radius)
    assert sorted(got) == sorted(ref.files)
    for name, value in got.items():
        np.testing.assert_allclose(value, ref[name], rtol=1e-15, atol=0, err_msg=name)


def test_correlated_bells_on_curve():
    """Eq. (13) with eqs. (14)-(15): ξ = ψ(χ) = −0.8χ² + 0.9 at every point."""
    grid = LatLonGrid.from_sampling("gl", 16)
    lon, lat = lz.cell_centres(grid)
    chi = lz.cosine_bells(lon, lat)
    xi = lz.correlated_cosine_bells(lon, lat)
    np.testing.assert_allclose(xi, -0.8 * chi**2 + 0.9, rtol=2e-16, atol=0)
    assert xi.max() == pytest.approx(0.892) and xi.min() >= 0.1  # ψ(0.1), ψ(1)


def test_run_2d_returns_initial_after_zero_time():
    cfg = Run2D(case="zero", flow="nondivergent", dlambda_deg=DL32, cn=1.2, variant="sp",
                until=0.0, tracers=("cosine_bells", "correlated_cosine_bells"))
    out = run_2d(cfg)
    assert out["status"] == "ok" and out["reason"] == ""
    assert out["grid"].nlat == 32 and out["grid"].nlon == 63
    for name in cfg.tracers:
        np.testing.assert_array_equal(out["fields"][name], out["initial"][name])


def test_run_2d_not_runnable():
    """Review Focus 1: ten steps per period at 2° drive the meridional Courant
    number far past 1 (≈ 28) and put the zonal departure points out of order;
    the run is recorded with the library's ValueError text, not crashed or
    skipped."""
    cfg = Run2D(case="1a", flow="nondivergent", dlambda_deg=2.0, cn=1.2, variant="sp",
                until=1.0, tracers=("gaussian_hills",), steps=10)
    out = run_2d(cfg)
    assert out["status"] == "not runnable", out
    assert "Courant" in out["reason"] or "departure" in out["reason"], out["reason"]
    assert out["fields"] == {}
    assert max(out["cmax"]["x"], out["cmax"]["y"]) >= 1.0


def test_run_2d_rejects_bad_config():
    """Configuration errors raise; only the library's Courant checks become
    "not runnable"."""
    base = {"case": "x", "flow": "nondivergent", "dlambda_deg": DL32, "cn": 1.2,
            "variant": "sp", "until": 1.0, "tracers": ("cosine_bells",)}
    for bad, match in (({"variant": "mono"}, "variant"), ({"flow": "solid"}, "flow"),
                       ({"tracers": ("bells",)}, "tracer"), ({"dlambda_deg": 1.7}, "GL"),
                       ({"until": 0.25, "steps": 10}, "whole")):
        with pytest.raises(ValueError, match=match):
            run_2d(Run2D(**{**base, **bad}))


def test_monotone_keeps_bounds_small():
    """Cosine bells, eqs. (10)-(11), non-divergent flow, L = 32, "sp" (monotone
    limiter), one period: q stays within the initial range [0.1, 1]."""
    cfg = Run2D(case="bounds", flow="nondivergent", dlambda_deg=DL32, cn=1.2, variant="sp",
                until=1.0, tracers=("cosine_bells",))
    out = run_2d(cfg)
    assert out["status"] == "ok", out["reason"]
    q = out["fields"]["cosine_bells"]
    assert q.min() >= 0.1 - 1e-14 * 0.9 and q.max() <= 1.0 + 1e-14 * 0.9, (q.min(), q.max())
    assert out["cmax"]["x"] > 1.0  # CN 1.2 sweeps whole cells zonally
    # tracer mass Σ m·q is conserved; the air mass m itself drifts (face winds)
    m0 = out["grid"].cell_measure
    q0 = out["initial"]["cosine_bells"]
    np.testing.assert_allclose(np.sum(out["mass"] * q), np.sum(m0 * q0), rtol=1e-12)
    np.testing.assert_allclose(np.sum(out["mass"]), np.sum(m0 * np.ones_like(q)), rtol=1e-12)


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_results_path_dirty(tmp_path):
    """Review Focus 4: a tree with uncommitted changes names its results file
    ``<sha>-dirty.json``; results files themselves do not make it dirty."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a\n")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "a")
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=tmp_path, check=True,
                         capture_output=True, text=True).stdout.strip()
    clean = results_path(tmp_path)
    assert clean == tmp_path / "validation" / "results" / f"{sha}.json"
    append_result({"case": "1a", "value": np.float64(0.5)}, clean)
    assert results_path(tmp_path) == clean  # its own output does not dirty the tree
    (tmp_path / "b.txt").write_text("b\n")  # untracked
    assert results_path(tmp_path).name == f"{sha}-dirty.json"
    (tmp_path / "b.txt").unlink()
    (tmp_path / "a.txt").write_text("changed\n")  # modified, tracked
    assert results_path(tmp_path).name == f"{sha}-dirty.json"


def test_append_result(tmp_path):
    path = tmp_path / "r" / "abc.json"
    append_result({"case": "1a", "l2": np.float64(1.5e-2), "cmax": {"x": np.float32(1.25)}}, path)
    append_result({"case": "1b", "steps": np.int64(480)}, path)
    records = json.loads(path.read_text())
    assert records == [{"case": "1a", "l2": 1.5e-2, "cmax": {"x": 1.25}},
                       {"case": "1b", "steps": 480}]
