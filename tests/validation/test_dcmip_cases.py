"""The DCMIP 2012 transport tests as we set them up, against the paper's own properties (Kent et al. 2014)."""

import numpy as np
import pytest

from validation.cases import dcmip2012 as case
from validation.diagnostics import normalised_norms
from validation.run3d import Run3D, base_step, run_3d

COARSE = 360 / 63  # L = 32


def _points(n=300):
    rng = np.random.default_rng(1)
    return rng.uniform(0, 2 * np.pi, n), np.arcsin(rng.uniform(-0.98, 0.98, n)), rng.uniform(100, case.Z_TOP - 100, n)


@pytest.mark.parametrize("test", ["1-1", "1-2"])
def test_winds_satisfy_continuity(test):
    """Eq. (12) by central differences: it fails if a term of the winds is copied wrongly."""
    winds, _, period = case.CASES[test]
    lon, lat, z = _points()
    d, dz, t = 1e-5, 0.1, 0.13 * period
    rho = case.density(z)
    east = rho * (winds(lon + d, lat, z, t)[0] - winds(lon - d, lat, z, t)[0]) / (2 * d)
    north = rho * (winds(lon, lat + d, z, t)[1] * np.cos(lat + d)
                   - winds(lon, lat - d, z, t)[1] * np.cos(lat - d)) / (2 * d)
    up = (case.density(z + dz) * winds(lon, lat, z + dz, t)[2]
          - case.density(z - dz) * winds(lon, lat, z - dz, t)[2]) / (2 * dz)
    terms = np.array([east / (case.A * np.cos(lat)), north / (case.A * np.cos(lat)), up])
    assert np.abs(terms.sum(axis=0)).max() < 1e-6 * np.abs(terms).max()
    assert np.abs(up).max() > 1e-3 * np.abs(terms).max()  # the vertical term takes part


@pytest.mark.parametrize("test", ["1-1", "1-2"])
def test_no_flow_through_the_ground_or_the_top(test):
    winds, _, _ = case.CASES[test]
    lon, lat, _ = _points()
    inside = np.abs(winds(lon, lat, 5000.0, 0.0)[2]).max()
    for z in (0.0, case.Z_TOP):
        assert np.abs(winds(lon, lat, z, 0.0)[2]).max() < 1e-12 * inside


def test_constants_quoted_by_the_paper():
    assert case.P_TOP == pytest.approx(25494.4, abs=0.05)  # Table 1
    u, _, w = case.winds_1_1(np.linspace(0, 2 * np.pi, 361), 0.0, 4900.0, 0.0)
    assert np.abs(w * case.G * case.density(4900.0)).max() == pytest.approx(case.OMEGA0, rel=0.05)


def test_1_1_tracers():
    lon, lat, z = np.meshgrid(np.linspace(0, 2 * np.pi, 73), np.linspace(-1.5, 1.5, 61), case.levels(24), indexing="ij")
    q = case.tracers_1_1(lon, lat, z)
    assert np.abs(0.3 * (q["q1"] + q["q2"] + q["q3"]) + q["q4"] - 1).max() < 1e-15
    assert q["q1"].min() == 0 and q["q1"].max() == pytest.approx(1.0, abs=1e-12)
    assert set(np.unique(q["q3"])) == {0.1, 1.0}
    assert case.tracers_1_1(case.LAMBDA_C[0], 0.0, 5100.0)["q3"] == 0.1  # the slot is above the centre only
    assert case.tracers_1_1(case.LAMBDA_C[0], 0.0, 4900.0)["q3"] == 1.0


def test_1_2_layer():
    q = case.tracers_1_2(0.0, 0.0, np.array([1999.0, 3500.0, 5001.0]))["q1"]
    assert q[0] == 0 and q[1] == 1 and q[2] == 0


def test_steps_stay_below_the_meridional_limit():
    """1800 s at 1° for test 1-1, whose Courant number is then 0.997; the 190 m/s of test 1-2 need four parts."""
    assert base_step(Run3D("1-1", 1.0, 60)) == 1800.0
    assert [base_step(Run3D("1-2", dl, n)) for dl, n in ((2.0, 30), (1.0, 60), (0.5, 120))] == [900.0, 450.0, 225.0]


@pytest.mark.parametrize("test, nlev, dt", [("1-1", 12, 7200.0), ("1-2", 15, 2700.0)])
def test_air_and_uniform_sums(test, nlev, dt):
    """The total air is kept to rounding, and tracers that add up to 1 still do."""
    out = run_3d(Run3D(test, COARSE, nlev, dt=dt, until=0.25, save=(0.25,)))
    assert out["status"] == "ok", out["reason"]
    assert out["mass"].sum() == pytest.approx(out["initial_mass"].sum(), rel=1e-13)
    q = out["fields"][0.25]
    for name, q0 in out["initial"].items():
        assert q0.min() - 1e-12 <= q[name].min() and q[name].max() <= q0.max() + 1e-12
        if test == "1-2":
            assert np.abs(q[name] - q0).max() > 0.1  # it moved
    if test == "1-1":
        assert np.abs(0.3 * (q["q1"] + q["q2"] + q["q3"]) + q["q4"] - 1).max() < 0.2


def test_1_2_returns():
    out = run_3d(Run3D("1-2", COARSE, 15, dt=2700.0))
    error = normalised_norms(out["fields"][1.0]["q1"], out["initial"]["q1"], out["volume"])
    assert error["l2"] < 0.6


def test_a_step_that_is_too_long_is_reported():
    out = run_3d(Run3D("1-2", COARSE, 15, dt=21600.0))
    assert out["status"] == "not runnable" and out["reason"].startswith("step 0")
    with pytest.raises(ValueError, match="whole numbers of steps"):
        run_3d(Run3D("1-2", COARSE, 15, dt=2000.0))
