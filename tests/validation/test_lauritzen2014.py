"""Suite 1: the 2-D tests of Lauritzen et al. (2014) against CAM-FV's published numbers (spec 2026-12-13 §5.3).

A failure is a finding: it stays red and goes into the report (spec §5.5). ``pytest -m validation_quick`` runs each
test at its coarsest resolution, ``pytest -m validation`` all of them.
"""

import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from validation import lauritzen2014 as suite
from validation.build_camfv import suite1_rows
from validation.reference import REFERENCE_DIR, judge, load_bars
from validation.run import _check_config, append_result, results_path

ROOT = Path(__file__).resolve().parents[2]
BARS = load_bars(suite="1")


def _params():
    coarsest = {}
    for bar in BARS:
        coarsest[bar.test] = max(bar.resolution_deg, coarsest.get(bar.test, 0.0))
    for bar in sorted(BARS, key=lambda b: (b.time, b.test == "1f", b.resolution_deg, b.cn)):  # one run after the other
        marks = [pytest.mark.validation]
        if bar.resolution_deg == coarsest[bar.test]:
            marks.append(pytest.mark.validation_quick)
        yield pytest.param(bar, marks=marks, id=f"{bar.test}-{bar.quantity}-{bar.resolution_deg:g}-cn{bar.cn:g}")


def test_camfv_csv_reproducible():
    with open(REFERENCE_DIR / "camfv.csv", newline="") as fh:
        committed = [row for row in csv.DictReader(fh) if row["suite"] == "1"]
    assert committed == suite1_rows()


def test_bars_hold_the_published_examples():
    """The values the spec quotes, §5.3."""
    value = {(b.test, b.quantity, b.resolution_deg, b.cn): b.value for b in BARS}
    assert value["1a", "l2", 1.0, 1.2] == 2.659e-2 and value["1a", "l2", 0.25, 1.2] == 1.789e-3
    assert [value["1e", x, 1.5, 1.2] for x in ("lr", "lu", "lo")] == [1.29e-3, 7.85e-5, 1.95e-4]
    assert value["1f", "l2", 1.5, 1.2] == 6.64e-2 and value["1f", "linf", 1.5, 1.2] == 1.21e-1
    assert value["1f", "phi_max", 1.5, 0.2] == -0.13 and value["1f", "phi_min", 1.5, 0.2] == 0.0


@pytest.mark.parametrize("test, quantity, perfect", [("1a", "l2", 0.0), ("1a", "linf", 0.0), ("1c", "lf_0.50", 100.0),
                                                     ("1d", "phi_max", 0.0), ("1f", "phi_min", 0.0)])
def test_a_perfect_scheme_gets_perfect_scores(test, quantity, perfect):
    """With the final field equal to the initial one every quantity takes its ideal value."""
    bar = next(b for b in BARS if b.test == test and b.quantity == quantity)
    out = suite.run_2d(suite.Run2D("zero time", "nondivergent", 360 / 63, 1.2, "sp", 0.0, suite.TRACERS[test]))
    out["fields"] = out["initial"]
    assert suite.ours(bar, out) == pytest.approx(perfect, abs=1e-13)
    assert judge(suite.ours(bar, out), bar) == "pass"


def test_mixing_is_zero_for_a_perfect_scheme_and_not_for_a_blurred_one():
    bar = next(b for b in BARS if b.quantity == "lr")
    out = suite.run_2d(suite.Run2D("zero time", "nondivergent", 360 / 63, 1.2, "sp", 0.0, suite.TRACERS["1e"]))
    out["fields"] = out["initial"]
    assert suite.ours(bar, out) < 1e-15
    out["fields"] = {k: 0.5 * (q + np.roll(q, 1, axis=-1)) for k, q in out["initial"].items()}
    assert suite.ours(bar, out) > 1e-4


def test_every_bar_has_a_runnable_configuration_that_is_run_once():
    configs = [suite.config(bar) for bar in BARS]
    assert len(set(configs)) == 21
    for bar, cfg in zip(BARS, configs):
        assert set(suite.TRACERS[bar.test]) <= set(cfg.tracers)
        assert bar.resolution_deg >= 0.5 or cfg.tracers == ("gaussian_hills",)  # nothing carried in vain
        _check_config(cfg)  # raises if the grid or the steps do not exist
    small = suite.Run2D("cache", "nondivergent", 360 / 63, 1.2, "sp", 0.0, ("cosine_bells",))
    assert suite.run(small) is suite.run(small)


@pytest.mark.parametrize("bar", list(_params()))
def test_suite1(bar):
    out = suite.run(suite.config(bar))
    assert out["status"] == "ok", out["reason"]
    ours = suite.ours(bar, out)
    verdict = judge(ours, bar)
    append_result({"bar": asdict(bar), "ours": ours, "verdict": verdict, "cmax": out["cmax"], "steps": out["steps"],
                   "wall_s": out["wall_s"]}, results_path(ROOT))
    assert verdict == "pass", f"ours {ours:.4g} vs CAM-FV {bar.value:.4g} ({bar.source})"
