"""scripts/experiments/benard_stress_test.py: short runs, the restart after a wind that outgrows its step, the table."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from climt_fv.benard import BoussinesqConfig, BoussinesqParams, cases, run, tendency
from tests.benard_helpers import on_jax, random_state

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


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_every_number_comes_from_its_part_of_the_run(script, monkeypatch, hydrostatic):
    """The same steps made here, in a flow that is not steady: 1 time unit of spin-up, 2 halves of 2, and 1 for the
    error of the time step."""
    config, params, state = cases.box(1e6, cells=6, aspect=1, hydrostatic=hydrostatic)
    calls = []

    def recorder(state, config, params, dt, nsteps, **options):
        calls.append((state, dt, nsteps, run(state, config, params, dt, nsteps, **options).state))
        return run(state, config, params, dt, nsteps, **options)

    monkeypatch.setattr(script, "run", recorder)
    line = script.measure(config, params, state, 40, 1, 4, 1)

    begin = run(on_jax(state), config, params, 1 / 40, 40).state
    middle, end = (run(begin, config, params, 1 / 40, n, save_every=40) for n in (80, 160))
    first, second, whole = (tuple(getattr(b.ledger, name) - getattr(a.ledger, name) for name in
                                  ("scheme_loss", "friction"))
                            for a, b in ((begin, middle.state), (middle.state, end.state), (begin, end.state)))
    expected = [loss / friction for loss, friction in (first, second, whole)]
    assert abs(expected[0] / expected[1] - 1) > .01
    np.testing.assert_allclose([*line["scheme_over_friction_halves"], line["scheme_over_friction"]], expected,
                               rtol=1e-9)
    u, v, w = (np.sqrt(np.sum(np.asarray(wind)**2) / (4 * 6**3)) for wind in end.snapshots[:3])
    np.testing.assert_allclose(line["rms_wind"], [u, v, w], rtol=1e-9)
    assert np.mean(line["kinetic_energy"]) == pytest.approx((u**2 + v**2 + (0 if hydrostatic else w**2)) / 2, rel=1e-9)

    *_, (_, _, _, last), coarse, fine = calls
    for start, dt, nsteps, _ in (coarse, fine):
        np.testing.assert_array_equal(start.b, last.b)
        np.testing.assert_allclose(start.b, end.state.b, rtol=1e-9)
        assert dt * nsteps == pytest.approx(1)
    assert coarse[1] == 1 / 40 and fine[1] == 1 / 80
    for (_, _, _, after), friction in zip((coarse, fine), line["friction"]):
        assert friction == pytest.approx(float(after.ledger.friction - last.ledger.friction), rel=1e-9)


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("scheme", ("centred2", "centred4", "upwind3", "upwind5", "weno5z"))
def test_the_losses_in_z_and_in_x_and_y_add_up(script, scheme, hydrostatic):
    config = BoussinesqConfig((8, 6, 10), size=(2., 3.), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    state = on_jax(random_state(config))
    split = script.jax.jit(script.loss_by_direction, static_argnums=1)
    along_z, across = split(state, config)
    terms = tendency(state, config, BoussinesqParams(ra=1e6)).ledger
    assert abs(along_z + across - terms.scheme_loss) < 1e-13 * terms.friction
    if scheme == "centred2":
        assert along_z == across == 0
    else:
        assert abs(along_z) > .01 * abs(across) and abs(across) > .01 * abs(along_z)
    # Twice the wind along z only: twice the loss in z of the horizontal wind, and the same loss in x and y.
    if hydrostatic:
        faster = split(state._replace(w=2 * state.w), config)
        np.testing.assert_allclose(faster, (2 * along_z, across), rtol=1e-12)


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("scheme", ("centred4", "upwind3", "weno5z"))
def test_each_direction_counts_the_wind_along_it(script, scheme, hydrostatic):
    """Without a wind along a direction nothing is lost in it. And the loss of a wind that is carried is quadratic in
    it, so that the part in one direction does not see the sign of the winds along the others."""
    config = BoussinesqConfig((8, 6, 10), size=(2., 3.), hydrostatic=hydrostatic, scalar_scheme=scheme,
                              momentum_scheme=scheme)
    state = on_jax(random_state(config))
    split = script.jax.jit(script.loss_by_direction, static_argnums=1)
    along_z, across = split(state, config)
    vertical = split(state._replace(u=0 * state.u, v=0 * state.v), config)
    assert vertical[1] == 0 and (vertical[0] == 0) == hydrostatic          # there w is carried, but not counted
    horizontal = split(state._replace(w=0 * state.w), config)
    assert horizontal[0] == 0 and horizontal[1] != 0
    np.testing.assert_allclose(split(state._replace(u=-state.u, v=-state.v), config)[0], along_z, rtol=1e-11)
    np.testing.assert_allclose(split(state._replace(w=-state.w), config)[1], across, rtol=1e-11)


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
    calls, states = [], []

    def outgrown(config, params, state, steps, *times):
        calls.append(steps)
        states.append(state)
        if len(calls) < 3:
            raise FloatingPointError("too fast")
        return {"measured": True}

    monkeypatch.setattr(script, "measure", outgrown)
    line = script.stress("boussinesq-dry", "upwind3", quick=True)
    assert calls == [calls[0], 2 * calls[0], 4 * calls[0]]
    initial = cases.box(1e6, cells=8, scheme="upwind3")[2]
    for state in states:
        for name in ("u", "v", "w", "b", "q"):
            np.testing.assert_array_equal(getattr(state, name), getattr(initial, name))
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
            "kinetic_energy": [.01, .02], "rms_wind": [.1, .1, .4], "loss_by_direction_over_friction": [-.03, .0175],
            "unexplained_heat": 1e-16, "seconds": 60.}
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
    assert cells["cells"] == "24" and cells["rms u, v, w"] == "0.1, 0.1, 0.4"
    assert cells["its parts in z, in x and y"] == "-0.0300, +0.0175"
    assert cells["energy error/friction at dt, dt/2"] == "+1.0e-04, -2.5e-05"
    assert cells["Nu work"] == cells["Nu friction"] == "–" and cells["smallest q"] == "0.050"


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_the_extrapolated_fields_reach_the_run_and_the_table(script, tmp_path, capsys, hydrostatic):
    """The losses by direction still add up to the ledger's, or ``measure`` would raise."""
    output = tmp_path / "results.jsonl"
    script.main(["--rung", "boussinesq-dry", "--scheme", "upwind3", "--quick", "--output", str(output)]
                + ["--hydrostatic"] * hydrostatic)
    script.main(["--rung", "boussinesq-dry", "--scheme", "upwind3", "--quick", "--output", str(output),
                 "--extrapolate", "b", "winds"] + ["--hydrostatic"] * hydrostatic)
    default, line = lines(output)
    assert default["extrapolate"] == [] and line["extrapolate"] == ["b", "winds"]
    assert line["scheme_over_friction"] != default["scheme_over_friction"]
    capsys.readouterr()
    script.main(["--table", "--output", str(output)])
    first, second = capsys.readouterr().out.splitlines()[-2:]
    assert "| upwind3 |" in first and "| upwind3, extrapolated b winds |" in second


def test_a_quick_line_stays_out_of_the_results(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "RESULTS", tmp_path)
    monkeypatch.setattr(script, "stress", lambda *args: {"quick": args[6], "failed": "", "restarts": 3})
    for quick in ([], ["--quick"]):
        with pytest.raises(SystemExit):
            script.main(["--rung", "boussinesq-dry", "--scheme", "upwind3", *quick])
    assert [line["quick"] for line in lines(tmp_path / "results.jsonl")] == [False]
    assert [line["quick"] for line in lines(tmp_path / "quick.jsonl")] == [True]
