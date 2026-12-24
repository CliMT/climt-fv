"""scripts/experiments/benard_stress_test.py: short runs, the restart after a wind that outgrows its step, the table."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from climt_fv.benard import cases

pytest.importorskip("jax")
pytestmark = pytest.mark.jax

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "experiments" / "benard_stress_test.py"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("benard_stress_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("rung, scheme, limiter, hydrostatic", (
    ("boussinesq-dry", "upwind3", None, False), ("boussinesq-dilute", "upwind5", "monotone", True)))
def test_a_quick_run_appends_its_line(script, tmp_path, rung, scheme, limiter, hydrostatic):
    output = tmp_path / "new" / "results.jsonl"
    output.parent.mkdir()
    output.write_text("{}\n")
    script.main(["--rung", rung, "--scheme", scheme, "--quick", "--output", str(output)]
                + ["--limiter", limiter] * (limiter is not None) + ["--hydrostatic"] * hydrostatic)
    first, line = lines(output)
    assert first == {}
    assert (line["rung"], line["scheme"], line["limiter"], line["hydrostatic"]) == (rung, scheme, limiter, hydrostatic)
    assert line["cells"] == 8 and line["restarts"] == 0 and line["dt"] > 0 and line["seconds"] > 0
    assert abs(line["unexplained_heat"]) < 1e-12
    assert min(line["friction"]) > 0
    assert all(abs(error) < .01 * friction for error, friction in zip(line["unexplained_energy"], line["friction"]))
    halves = line["scheme_over_friction_halves"]
    assert min(halves) < line["scheme_over_friction"] < max(halves)
    if rung == "boussinesq-dry":
        assert line["nusselt_work"] > 1 and line["nusselt_friction"] > 1
        assert line["unexplained_water"] is None and line["min_q"] is None
    else:
        assert abs(line["unexplained_water"]) < 1e-12 and 0 < line["min_q"] < 1
        assert line["nusselt_work"] is None and line["nusselt_friction"] is None


def test_in_a_steady_flow_the_loss_is_the_gap_between_work_and_friction(script):
    """The law of docs/benard_hierarchy.md: work = kappa (Nu - 1) = friction + scheme loss."""
    config, params, state = cases.rolls(1e4, levels=8, scheme="upwind3")
    line = script.measure(config, params, state, 25, 120, 4, 2)
    gap = line["nusselt_work"] - line["nusselt_friction"]
    assert line["nusselt_work"] == pytest.approx(line["nusselt_lower"], rel=1e-6) and line["nusselt_lower"] > 1.5
    for ratio in (line["scheme_over_friction"], *line["scheme_over_friction_halves"]):
        assert ratio == pytest.approx(gap / (line["nusselt_friction"] - 1), rel=1e-6)
    assert gap > .01


def test_another_start_is_another_draw_of_the_noise(script, monkeypatch):
    states = []
    monkeypatch.setattr(script, "measure", lambda config, params, state, *rest: states.append(state) or {})
    for start in (0, 1, 2):
        assert script.stress("boussinesq-dilute", "upwind3", start=start, quick=True)["start"] == start
    first, second, third = (state.b for state in states)
    for other in (second, third):
        assert not (other == first).all() and (np.sort(other) == np.sort(first)).all()       # level by level
    assert not (second == third).all()


def test_a_wind_that_outgrows_the_step_restarts_with_half_of_it(script, monkeypatch):
    calls = []

    def outgrown(config, params, state, steps, *times):
        calls.append(steps)
        if len(calls) < 3:
            raise FloatingPointError("too fast")
        return {"measured": True}

    monkeypatch.setattr(script, "measure", outgrown)
    line = script.stress("boussinesq-dry", "upwind3", quick=True)
    assert calls == [calls[0], 2 * calls[0], 4 * calls[0]]
    assert line["restarts"] == 2 and line["dt"] == 1 / calls[-1] and line["measured"] and "failed" not in line


def test_a_run_that_fails_four_times_is_reported_and_shown(script, monkeypatch, tmp_path, capsys):
    calls = []

    def outgrown(*args):
        calls.append(args)
        raise FloatingPointError("step 7: too fast")

    monkeypatch.setattr(script, "measure", outgrown)
    output = tmp_path / "results.jsonl"
    arguments = ["--rung", "boussinesq-dry", "--scheme", "centred4", "--quick", "--output", str(output)]
    with pytest.raises(SystemExit) as stop:
        script.main(arguments)
    assert "too fast" in str(stop.value)
    line, = lines(output)
    assert len(calls) == 4 and line["restarts"] == 3 and line["failed"] == "step 7: too fast"
    capsys.readouterr()
    script.main(["--table", "--output", str(output)])
    row = capsys.readouterr().out.splitlines()[-1]
    assert "centred4" in row and "failed: step 7: too fast" in row


def test_the_table_holds_every_line_with_dashes_for_what_is_missing(script, tmp_path):
    output = tmp_path / "results.jsonl"
    base = {"scheme": "upwind3", "limiter": None, "hydrostatic": False, "cells": 24, "start": 0, "dt": .01,
            "restarts": 0, "nusselt_lower": 8., "scheme_over_friction": -.0125,
            "scheme_over_friction_halves": [-.02, -.005], "unexplained_energy": [2e-6, -1e-6], "friction": [.02, .04],
            "kinetic_energy": [.01, .02], "unexplained_heat": 1e-16, "seconds": 60.}
    dilute = {**base, "rung": "boussinesq-dilute", "nusselt_work": None, "nusselt_friction": None,
              "unexplained_water": 2e-16, "min_q": .05}
    dry = {**base, "rung": "boussinesq-dry", "nusselt_work": 7.9, "nusselt_friction": 7.5, "unexplained_water": None,
           "min_q": None}
    output.write_text("".join(json.dumps(line) + "\n" for line in (dilute, dry)))
    done = subprocess.run([sys.executable, str(SCRIPT), "--table", "--output", str(output)], capture_output=True,
                          text=True, check=True, cwd=tmp_path, env={"PYTHONPATH": str(ROOT)})
    header, rule, *rows = done.stdout.splitlines()
    assert len(rows) == 2 and "dry" in rows[0] and "dilute" in rows[1]                  # in the order of the rungs
    assert {row.count("|") for row in (header, rule, *rows)} == {header.count("|")}
    cells = dict(zip((c.strip() for c in header.split("|")), (c.strip() for c in rows[1].split("|"))))
    assert cells["scheme/friction"] == "-0.0125" and cells["its halves"] == "-0.0200, -0.0050"
    assert cells["energy error/friction at dt, dt/2"] == "+1.0e-04, -2.5e-05"
    assert cells["Nu work"] == cells["Nu friction"] == "–" and cells["smallest q"] == "0.050"
