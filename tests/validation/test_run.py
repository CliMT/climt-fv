"""The 2-D case library, the time-step rule, the runner and the results file
(spec 2026-12-13 §5.2, §5.6).

Equation numbers are those of Lauritzen, Skamarock, Prather and Taylor (2012),
GMD 5, 887-901 (LSPT2012).
"""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from validation.cases import lauritzen2012 as lz
from validation.reference import load_bars
from validation import run
from validation.run import (Run2D, append_result, results_path, run_2d, steps_per_period,
                            stream_courant)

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
    with R = the grid radius. The bar is relative to each field's maximum:
    NumPy versions round sin, cos and exp differently in the last digit
    (4e-16 of the maximum between 2.2 and 2.4)."""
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
        np.testing.assert_allclose(value, ref[name], rtol=0, atol=2e-15 * np.abs(ref[name]).max(), err_msg=name)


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


@pytest.fixture
def restore_setting(monkeypatch):
    for key, value in run.SETTING.items():
        monkeypatch.setitem(run.SETTING, key, value)


def test_another_limiter_and_scheme_can_be_chosen(restore_setting):
    cfg = Run2D(case="choice", flow="nondivergent", dlambda_deg=DL32, cn=1.2, variant="sp", until=0.5,
                tracers=("cosine_bells",))

    def field():
        return run_2d(cfg)["fields"]["cosine_bells"]

    default = field()
    assert run.setting() == {"scheme": "centred4", "limiter": "monotone"}
    run.choose()
    assert run.setting() == {"scheme": "centred4", "limiter": "monotone"} and np.array_equal(field(), default)
    run.choose(limiter="colella_sekora")
    limited = field()
    assert run.setting() == {"scheme": "centred4", "limiter": "colella_sekora"}
    assert limited.max() > default.max() + 0.01                  # the peaks are spared
    run.choose(scheme="centred6", limiter="none")
    assert run.setting() == {"scheme": "centred6", "limiter": "none"} and run.SETTING["sp"] is None
    assert not np.array_equal(field(), limited) and run.SETTING["un"] == "positive"


def test_an_unknown_choice_is_refused(restore_setting):
    for choice in ({"limiter": "minmod"}, {"scheme": "centred5"}, {"scheme": "centred6", "limiter": "minmod"}):
        with pytest.raises(ValueError, match="must be one of"):
            run.choose(**choice)
    assert run.setting() == {"scheme": "centred4", "limiter": "monotone"}


def test_the_choice_reaches_every_runner(restore_setting):
    from validation import run3d
    from validation.cases import terminator
    assert run3d.SETTING is run.SETTING and terminator.SETTING is run.SETTING


def test_a_record_names_its_setting(restore_setting):
    bar = load_bars(suite="1")[0]
    out = {"cmax": {"x": 1.0, "y": 0.5}, "steps": 7, "wall_s": 0.1, "fields": {}}
    run.choose(limiter="colella_sekora")
    assert run.record(bar, 0.2, "fail", out, series=[1]) == {
        "bar": asdict(bar), "scheme": "centred4", "limiter": "colella_sekora", "ours": 0.2, "verdict": "fail",
        "cmax": {"x": 1.0, "y": 0.5}, "steps": 7, "wall_s": 0.1, "series": [1]}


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


# ---------------------------------------------------------------- Task 4b
# Stream-function mass fluxes for the non-divergent flow (spec §6: the
# diagnostic for air-mass drift). LSPT2012 eq. (20) with eqs. (16)-(17).


def test_streamfunction_matches_winds():
    """Eqs. (16)-(17): u = −∂ψ/∂θ, v = (1/cos θ)∂ψ/∂λ reproduce eqs. (18)-(19).

    Centred differences with step h = 1e-3 rad at the L = 32 cell centres. The
    truncation error of a centred difference is (h²/6)·f‴. With ψ of eq. (20),
    |∂³ψ/∂θ³| ≤ 4·(10R/T) + 2πR/T (from cos²θ and sin θ) and
    |∂³ψ/∂λ³|/cos θ ≤ 4·(10R/T) (from sin²λ′ and cos²θ/cos θ ≤ 1), so both
    errors are below (h²/6)(40 + 2π)R/T ≈ 4.7e-5 m/s; roundoff,
    ε·|ψ|/h ≈ 1e-11 m/s, is far smaller. A wrong sign or a missing factor
    would give errors of order the wind itself (≈ 40-100 m/s)."""
    grid = LatLonGrid.from_sampling("gl", 32)
    lon, lat = lz.cell_centres(grid)
    R, T, h = grid.radius, lz.PERIOD, 1e-3
    psi = lz.nondivergent_streamfunction
    tol = h**2 / 6 * (40 + 2 * np.pi) * R / T + 1e-9
    for t in (0.0, 0.17 * T, 0.5 * T, 0.83 * T):
        u = -(psi(lon, lat + h, t, R) - psi(lon, lat - h, t, R)) / (2 * h)
        v = (psi(lon + h, lat, t, R) - psi(lon - h, lat, t, R)) / (2 * h * np.cos(lat))
        u_ref, v_ref = lz.nondivergent_winds(lon, lat, t, R)
        assert np.abs(u - u_ref).max() <= tol, (t, np.abs(u - u_ref).max(), tol)
        assert np.abs(v - v_ref).max() <= tol, (t, np.abs(v - v_ref).max(), tol)


def _upwind_measure(grid, c_y):
    """The measure of each y-face's upwind cell as ``swept_flux_courant``
    picks it: row k − 1 for c ≥ 0, row k otherwise (index direction)."""
    mu = grid.cell_measure * np.ones((grid.nlat, grid.nlon))
    k = np.arange(grid.nlat + 1)[:, None]
    up = np.where(c_y >= 0, np.clip(k - 1, 0, grid.nlat - 1), np.clip(k, 0, grid.nlat - 1))
    return np.take_along_axis(mu, up, axis=0)


def test_stream_courant_discretely_nondivergent():
    """For the stream path the net swept area into every cell is 0 to 1e-12 of
    the cell's measure; the polar faces are exactly 0. Swept areas as the
    library's Courant mode sweeps them (``swept_flux_courant``): zonal
    c·(the row's measure), all cells of a row being equal, so whole cells add
    up to |c| cells; meridional c·(the upwind cell's measure), |c| < 1. A
    positive c carries mass from the cell of lower index into the higher.

    Sign and radius factors: away from the polar rows the Courant numbers agree
    with Δt·(analytic wind at the face point)·(face length)/(upwind measure)
    to 2% of max |c| (measured ≤ 1.2%: the two differ only by face-mean versus
    face-point wind). In the polar rows the point value u(θ_c)·Δθ misses
    ∫u dθ by up to 20% of max |c|, so those rows are left out of that check."""
    grid = LatLonGrid.from_sampling("gl", 32)
    assert grid.north_first  # so the index direction of a northward v is southward
    dt = lz.PERIOD / 126
    mu = grid.cell_measure * np.ones((grid.nlat, grid.nlon))
    lon, lat = lz.cell_centres(grid)
    lat_e, lon_e = np.meshgrid(grid.lat_edges, grid.lon, indexing="ij")
    for n in (0, 31, 70):
        t = (n + 0.5) * dt
        cx, cy = stream_courant(grid, t, dt)
        assert cx.shape == (grid.nlat, grid.nlon) and cy.shape == (grid.nlat + 1, grid.nlon)
        assert np.all(cy[[0, -1]] == 0.0)
        ax, ay = cx * mu, cy * _upwind_measure(grid, cy)
        net = ax - np.roll(ax, -1, axis=-1) + ay[:-1] - ay[1:]
        assert np.abs(net / mu).max() <= 1e-12, np.abs(net / mu).max()

        u_x, _ = lz.nondivergent_winds(lon - np.pi / grid.nlon, lat, t, grid.radius)
        _, v_y = lz.nondivergent_winds(lon_e, lat_e, t, grid.radius)
        ex = dt * u_x * grid.len_x / grid.cell_measure
        area_y = -dt * v_y * grid.len_y  # index direction (southward)
        ey = area_y / _upwind_measure(grid, area_y)
        assert np.abs(cx - ex)[1:-1].max() <= 0.02 * np.abs(ex).max()
        assert np.abs(cy - ey).max() <= 0.02 * np.abs(ey).max()


def _polar_drift(out):
    """max |m/m0 − 1| over the two polar rows."""
    m0 = out["grid"].cell_measure
    return np.abs(out["mass"][[0, -1]] / m0[[0, -1]] - 1).max()


def test_polar_drift_small():
    """Cosine bells, non-divergent flow, L = 32, "sp", one period, at 252 and
    504 steps per period (CN 0.6 and 0.3): the polar rows' air mass drifts by
    about 1% or less with face winds, less than with stream-function fluxes,
    whose drift is first order in Δt; Σm and Σm·q are conserved to roundoff.

    Measured polar drift (faces, stream): 126 steps 0.031, 0.56; 252 steps
    0.0092, 0.34; 504 steps 0.0039, 0.19; 1008 steps 0.0025 (faces). The face
    path's drift is a time error second order in Δt (the equatorial rows':
    0.0105, 0.0025, 0.00061, 0.00016) on top of a spatial floor, the discrete
    divergence of the face fluxes. Three library errors made it larger or
    first order: u on x-faces at the cell-centre latitude instead of its
    latitude mean (0.48 at every step count: a divergence that did not
    converge in Δx); the meridional departure points' rate interpolated
    linearly between the face next to the pole and the pole (0.092, 0.040,
    0.019: an O(Δt²) error per step in c_y at every resolution); and the
    zonal midpoint wind linear between faces, an O(Δt²·Δx) error per step
    (0.018, 0.0049, 0.0038, the equatorial rows 0.0084, 0.0018, 0.0011,
    flattening at O(Δt)). That last error has the opposite sign to the
    second-order time error here, so at 126 and 252 steps it made the drift
    smaller. The stream path's Eulerian swept areas Δt·R·Δψ lack the
    ½u(∂u/∂x)Δt² departure term, so its splitting error does not cancel
    between alternating steps."""
    base = {"case": "drift", "flow": "nondivergent", "dlambda_deg": DL32, "cn": 1.2,
            "variant": "sp", "until": 1.0, "tracers": ("cosine_bells",)}
    drift = {}
    for steps in (252, 504):
        faces = run_2d(Run2D(**base, steps=steps))
        stream = run_2d(Run2D(**base, steps=steps, mass_flux="stream"))
        assert faces["status"] == "ok" and stream["status"] == "ok", stream["reason"]
        assert faces["mass_flux"] == "faces" and stream["mass_flux"] == "stream"
        drift[steps] = _polar_drift(faces), _polar_drift(stream)
        assert drift[steps][0] < 0.015, drift  # was 0.48, then 0.040/0.019
        assert drift[steps][0] < drift[steps][1], drift
        for out in (faces, stream):
            m0 = out["grid"].cell_measure * np.ones_like(out["mass"])
            q0, q = out["initial"]["cosine_bells"], out["fields"]["cosine_bells"]
            np.testing.assert_allclose(np.sum(out["mass"] * q), np.sum(m0 * q0), rtol=1e-12)
            np.testing.assert_allclose(np.sum(out["mass"]), np.sum(m0), rtol=1e-12)
            assert q.min() >= 0.1 - 1e-14 * 0.9 and q.max() <= 1.0 + 1e-14 * 0.9
    assert drift[504][1] / drift[252][1] < 0.65, drift  # stream: first order in Δt


def test_stream_rejects_divergent():
    """The divergent flow (eqs. 21-22) has no stream function; an unknown
    mass-flux path is a configuration error too."""
    base = {"case": "x", "dlambda_deg": DL32, "cn": 1.2, "variant": "sp", "until": 1.0,
            "tracers": ("cosine_bells",)}
    with pytest.raises(ValueError, match="stream"):
        run_2d(Run2D(**base, flow="divergent", mass_flux="stream"))
    with pytest.raises(ValueError, match="mass_flux"):
        run_2d(Run2D(**base, flow="nondivergent", mass_flux="winds"))
