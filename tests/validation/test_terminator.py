"""Suite 3: the terminator "toy" chemistry test of Lauritzen et al. (2015) against CAM-FV (spec 2026-12-13 §5.3).

As in suite 1, a failure is a finding: it stays red and goes into the report (spec §5.5).
"""

import csv
import functools
import os
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from validation.build_camfv import suite3_rows
from validation.cases import terminator
from validation.cases.terminator import XT, chemistry_step, initial_state, k_rates, run_terminator
from validation.reference import REFERENCE_DIR, judge, load_bars
from validation.run import append_result, results_path

ROOT = Path(__file__).resolve().parents[2]
BARS = load_bars(suite="3")
FORTRAN = REFERENCE_DIR / "terminator2015" / "chemistry.F90"
ROUNDING = 1e-16  # det − r subtracts numbers up to 0.25, so X carries about this absolute error

DRIVER = """
program points
  use chemistry, only: initial_value, tendency
  implicit none
  integer, parameter :: r8 = selected_real_kind(12)
  real(r8) :: lat, lon, x, x2, dt, x0, x20, xf, x2f
  integer :: ios
  do
    read(*, *, iostat=ios) lat, lon, x, x2, dt
    if (ios /= 0) exit
    call initial_value(lat, lon, x0, x20)
    call tendency(lat, lon, x, x2, dt, xf, x2f)
    print '(4es26.17e3)', x0, x20, xf, x2f
  end do
end program
"""


def _points(n=200):
    rng = np.random.default_rng(0)
    return np.arcsin(rng.uniform(-1, 1, n)), rng.uniform(0, 2 * np.pi, n), rng


def test_rates_peak_under_the_sun_and_vanish_at_night():
    lat0, lon0 = np.radians(20.0), np.radians(300.0)
    assert k_rates(lat0, lon0) == (pytest.approx(1.0, abs=1e-15), 1.0)
    assert k_rates(-lat0, lon0 - np.pi)[0] == 0.0


def test_initial_state_is_steady():
    lat, lon, _ = _points()
    x, x2 = initial_state(lat, lon)
    assert np.abs(x + 2 * x2 - XT).max() < 1e-15 * XT
    new, new2 = chemistry_step(lat, lon, x, x2, 1800.0)
    assert np.abs(new - x).max() < ROUNDING and np.abs(new2 - x2).max() < ROUNDING


def test_a_perturbed_state_relaxes_to_the_steady_one_in_sunlight():
    lat, lon, _ = _points()
    day = k_rates(lat, lon)[0] > 0.1
    x, x2 = np.zeros(day.sum()), np.full(day.sum(), XT / 2)
    x, x2 = chemistry_step(lat[day], lon[day], x, x2, 1800.0)
    assert np.allclose(x, initial_state(lat[day], lon[day])[0], rtol=1e-9)


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="needs gfortran")
def test_chemistry_matches_the_published_fortran(tmp_path):
    source = FORTRAN.read_text()
    end = "end module chemistry\n"
    (tmp_path / "points.F90").write_text(source[:source.index(end)] + end + DRIVER)
    env = dict(os.environ)
    if shutil.which("xcrun"):  # on macOS the linker needs to be told where the system library is
        env.setdefault("SDKROOT", subprocess.run(["xcrun", "--show-sdk-path"], check=True, capture_output=True,
                                                 text=True).stdout.strip())
    subprocess.run(["gfortran", "-O0", "points.F90", "-o", "points"], cwd=tmp_path, check=True, capture_output=True,
                   env=env)
    lat, lon, rng = _points()
    x, x2, dt = rng.uniform(0, XT, 200), rng.uniform(0, XT / 2, 200), rng.choice([300.0, 1800.0], 200)
    stdin = "\n".join(" ".join(f"{v:.17e}" for v in row) for row in zip(np.degrees(lat), np.degrees(lon), x, x2, dt))
    out = subprocess.run([tmp_path / "points"], input=stdin + "\n", check=True, capture_output=True, text=True).stdout
    fx0, fx20, fxf, fx2f = np.array([line.split() for line in out.splitlines()], dtype=float).T
    x0, x20 = initial_state(lat, lon)
    new, new2 = chemistry_step(lat, lon, x, x2, dt)
    for ours, theirs in ((x0, fx0), (x20, fx20), (new, x + dt * fxf), (new2, x2 + dt * fx2f)):
        assert np.abs(ours - theirs).max() < ROUNDING
    assert np.abs(new - x).max() > 0.1 * XT  # the states compared are far from steady


def test_chemistry_alone_keeps_the_total():
    lat, lon, rng = _points()
    x = rng.uniform(0, XT, 200)
    x2 = 0.5 * (XT - x)
    for _ in range(576):
        x, x2 = chemistry_step(lat, lon, x, x2, 1800.0)
    assert np.abs(x + 2 * x2 - XT).max() < 1e-14 * XT


def test_the_total_survives_the_monotone_limiter_and_not_the_positive_one(monkeypatch):
    """The monotone limiter treats a tracer and any linear function of it alike, so X + 2 X2 keeps its initial value, as
    without a limiter. The positive limiter acts near zero only, where one species is and the other is not."""
    runs = {}
    for limiter in ("monotone", None, "positive"):
        monkeypatch.setitem(terminator.LIMITERS, "sp", limiter)
        runs[limiter] = run_terminator(L=16, days=1.0)
    linf = {limiter: max(row[2] for row in out["lt"]) for limiter, out in runs.items()}
    assert [day for day, _, _ in runs[None]["lt"]] == [0.25, 0.5, 0.75, 1.0]
    assert linf["monotone"] < 1e-12 and linf[None] < 1e-12 and linf["positive"] > 1e-3
    x = {limiter: out["fields"]["X"] for limiter, out in runs.items()}
    assert np.abs(x["monotone"] - x[None]).max() > 1e-2 * XT  # the limiter did act
    assert x["monotone"].min() >= 0 and x["monotone"].max() <= XT * (1 + 1e-12)


def test_steps_must_fit_together():
    with pytest.raises(ValueError, match="whole number"):
        run_terminator(L=16, days=1.0, dt_tracer=700.0)


def test_camfv_csv_reproducible():
    with open(REFERENCE_DIR / "camfv.csv", newline="") as fh:
        committed = [row for row in csv.DictReader(fh) if row["suite"] == "3"]
    assert committed == suite3_rows()


def test_bars_are_in_the_range_of_the_figure():
    """The ranges that the spec quotes from Fig. 7, §5.3."""
    assert len(BARS) == 8
    for bar in BARS:
        low, high = {"l2": (1e-3, 2.5e-3), "linf": (2.5e-2, 1e-1)}[bar.quantity]
        assert low < bar.value < high and bar.tolerance == "factor:1.25"


run = functools.lru_cache(maxsize=1)(run_terminator)


@pytest.mark.validation
@pytest.mark.parametrize("bar", [pytest.param(b, id=f"{b.quantity}-day{b.time[:-2]}") for b in BARS])
def test_suite3(bar):
    out = run()
    ours = dict((day, {"l2": l2, "linf": linf}) for day, l2, linf in out["lt"])[float(bar.time[:-2])][bar.quantity]
    verdict = judge(ours, bar)
    append_result({"bar": asdict(bar), "ours": ours, "verdict": verdict, "cmax": out["cmax"], "steps": out["steps"],
                   "wall_s": out["wall_s"], "series": out["lt"]}, results_path(ROOT))
    assert verdict == "pass", f"{verdict}: ours {ours:.4g} vs CAM-FV {bar.value:.4g} ({bar.source})"
