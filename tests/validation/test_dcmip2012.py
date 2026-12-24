"""Suite 2: tests 1-1 (2a) and 1-2 (2b) of DCMIP 2012 against CAM-FV's numbers in Kent et al. (2014) (spec §5.3).

As in suite 1, a failure is a finding: it stays red and goes into the report (spec §5.5).
"""

import csv
import functools
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from validation.build_camfv import suite2_rows
from validation.diagnostics import normalised_norms
from validation.mixing import NAMES, mixing_diagnostics
from validation.reference import REFERENCE_DIR, judge, load_bars
from validation.run import append_result, results_path
from validation.run3d import Run3D, base_step, run_3d

ROOT = Path(__file__).resolve().parents[2]
BARS = load_bars(suite="2")
NLEV = {2.0: 30, 1.0: 60, 0.5: 120}
SAVE = {"2a": (0.5, 1.0), "2b": (1.0,)}


def config(bar) -> Run3D:
    test = {"2a": "1-1", "2b": "1-2"}[bar.test]
    return Run3D(test, bar.resolution_deg, NLEV[bar.resolution_deg], variant=bar.variant, save=SAVE[bar.test])


def ours(bar, out) -> float:
    if bar.quantity in NAMES:
        q, height = out["fields"][0.5], 0.5 * (out["z"][1:] + out["z"][:-1])
        near = np.argsort(np.abs(height - 4900.0), kind="stable")[:5]
        area = np.broadcast_to(out["grid"].cell_measure, q["q1"][near].shape).ravel()
        return mixing_diagnostics(q["q1"][near], q["q2"][near], area, chi_bounds=(0, 1),
                                  xi_bounds=(0.1, 0.9))[NAMES.index(bar.quantity)]
    tracer, norm = bar.quantity.split("_")
    q, q0 = out["fields"][1.0], out["initial"]
    if tracer == "sum":
        total = 0.3 * (q["q1"] + q["q2"] + q["q3"]) + q["q4"]
        return normalised_norms(total, np.ones_like(total), out["volume"])[norm]
    return normalised_norms(q[tracer], q0[tracer], out["volume"])[norm]


def test_camfv_csv_reproducible():
    with open(REFERENCE_DIR / "camfv.csv", newline="") as fh:
        committed = [row for row in csv.DictReader(fh) if row["suite"] == "2"]
    assert committed == suite2_rows()


def test_bars_hold_the_values_that_the_design_quotes():
    value = {(b.test, b.quantity, b.resolution_deg): b.value for b in BARS}
    assert len(BARS) == 27
    assert [value["2a", f"q1_{n}", 1.0] for n in ("l1", "l2", "linf")] == [0.1210, 0.0998, 0.1923]
    assert [value["2a", x, 1.0] for x in NAMES] == [1.04e-3, 2.86e-4, 0.0]
    assert [value["2b", "q1_l2", dl] for dl in (2.0, 1.0, 0.5)] == [0.2047, 0.0536, 0.0159]


@pytest.mark.parametrize("test", ["2a", "2b"])
def test_a_perfect_scheme_gets_perfect_scores(test):
    """With the final fields equal to the initial ones every error is zero, the mixing included."""
    cfg = replace(config(next(b for b in BARS if b.test == test)), dlambda_deg=360 / 63, until=0.0, save=(0.0,))
    out = run_3d(cfg)
    out["fields"] = {0.5: out["initial"], 1.0: out["initial"]}
    for bar in BARS:
        if bar.test == test:
            assert ours(bar, out) < 1e-15 and judge(ours(bar, out), bar) == "pass"


run = functools.lru_cache(maxsize=1)(run_3d)


def _params():
    for bar in sorted(BARS, key=lambda b: (b.test, -b.resolution_deg)):
        marks = [pytest.mark.validation] + ([pytest.mark.validation_quick] if bar.resolution_deg == 2.0 else [])
        yield pytest.param(bar, marks=marks, id=f"{bar.test}-{bar.quantity}-{bar.resolution_deg:g}")


def _record(bar, out, verdict):
    return {"bar": asdict(bar), "ours": ours(bar, out), "verdict": verdict, "cmax": out["cmax"], "steps": out["steps"],
            "dt": out["dt"], "wall_s": out["wall_s"]}


@pytest.mark.parametrize("bar", list(_params()))
def test_suite2(bar):
    out = run(config(bar))
    assert out["status"] == "ok", out["reason"]
    record = _record(bar, out, judge(ours(bar, out), bar))
    append_result(record, results_path(ROOT))
    assert record["verdict"] == "pass", f"ours {record['ours']:.4g} vs CAM-FV {bar.value:.4g} ({bar.source})"


@pytest.mark.validation
@pytest.mark.parametrize("test, dl", [("2b", 2.0), ("2b", 1.0), ("2a", 1.0)])
def test_half_the_step(test, dl):
    """The errors at half the step, recorded and not judged, because the paper gives no step (spec §5.2). Twice the step
    is not possible: the meridional Courant number would pass 1."""
    bars = [b for b in BARS if (b.test, b.resolution_deg) == (test, dl)]
    cfg = config(bars[0])
    out = run_3d(replace(cfg, dt=0.5 * base_step(cfg)))
    assert out["status"] == "ok", out["reason"]
    path = results_path(ROOT)
    for bar in bars:
        append_result(_record(bar, out, "not judged"), path.with_name(f"{path.stem}-half-step.json"))
