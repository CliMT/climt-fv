"""scripts/experiments/benard_stress_test.py: short runs, the restart after a wind that outgrows its step, the box's
spin-up, the tables."""

import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from climt_fv import Transport
from climt_fv.benard import BoussinesqConfig, BoussinesqParams, box, cases, run, tendency
from tests.benard_helpers import on_jax, random_state

pytest.importorskip("jax")
pytestmark = [pytest.mark.jax, pytest.mark.filterwarnings("error:.*will go after one release")]    # no old names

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
    config = BoussinesqConfig((8, 6, 10), size=(2., 3.), hydrostatic=hydrostatic, b=Transport(scheme, None),
                              momentum=Transport(scheme, None))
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
    config = BoussinesqConfig((8, 6, 10), size=(2., 3.), hydrostatic=hydrostatic, b=Transport(scheme, None),
                              momentum=Transport(scheme, None))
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


BOX_UNIT = 20.          # s; a --quick box spins up 12 of these, settles 3, averages 6 and takes 1 for the gap


def quick_box(kind, scheme, hydrostatic, limiter=None):
    return cases.compressible_box(kind, cells=(8, 6, 6), scheme=scheme, hydrostatic=hydrostatic, limiter=limiter)


def box_arguments(rung, output, scheme=None, hydrostatic=False, limiter=None):
    return (["--rung", rung, "--quick", "--output", str(output)] + (["--scheme", scheme] if scheme else ["--spin-up"])
            + ["--limiter", limiter] * (limiter is not None) + ["--hydrostatic"] * hydrostatic)


def leaves(state):
    jax = pytest.importorskip("jax")
    paths, structure = jax.tree_util.tree_flatten_with_path(state)
    return {jax.tree_util.keystr(path): leaf for path, leaf in paths}, structure


def steps_per_unit(state, config, params, column):
    return int(np.ceil(BOX_UNIT / float(box.max_stable_dt(state, config, params, column))))


@pytest.mark.slow
@pytest.mark.parametrize("rung, scheme, limiter, hydrostatic", (
    ("box-dry", "weno5z", None, False), ("box-dilute", "upwind3", "monotone", True),
    ("box-full", "upwind5", None, False)))
def test_a_quick_box_run_appends_the_numbers_of_its_run(script, tmp_path, capsys, rung, scheme, limiter, hydrostatic):
    """The same spin-up, settling, two halves of the average and runs for the gap, made here."""
    kind = rung.removeprefix("box-")
    output = tmp_path / "results.jsonl"
    output.write_text("{}\n")
    script.main(box_arguments(rung, output, scheme, hydrostatic, limiter))
    first, line = lines(output)
    assert first == {}
    assert (line["rung"], line["scheme"], line["limiter"], line["hydrostatic"]) == (rung, scheme, limiter, hydrostatic)
    assert line["cells"] == [8, 6, 6] and line["quick"] and line["restarts"] == 0 and line["seconds"] > 0
    with np.load(tmp_path / f"quick-spinup-{rung}-{'hydrostatic' if hydrostatic else 'full'}.npz") as saved:
        about = json.loads(str(saved["about"]))
    assert (line["spin_up_restarts"], line["spin_up_dt"]) == (about["restarts"], about["dt"])

    # The spin-up: upwind3 without limiter and entropy budget, whatever the run has.
    config, params, column, state = quick_box(kind, "upwind3", hydrostatic)
    config = replace(config, entropy=False)
    state = state._replace(ledger=box.zero_ledger(config))
    n = steps_per_unit(state, config, params, column)
    spun = box.run(on_jax(state), config, params, column, BOX_UNIT / n, 12 * n).state
    spun = spun._replace(ledger=box.zero_ledger(config))                        # the file starts the books anew
    model = "hydrostatic" if hydrostatic else "full"
    with np.load(tmp_path / f"quick-spinup-{rung}-{model}.npz") as saved:
        for name, leaf in leaves(spun)[0].items():
            np.testing.assert_allclose(saved[name], leaf, rtol=1e-9, atol=1e-12, err_msg=name)

    config, params, column, _ = quick_box(kind, scheme, hydrostatic, limiter)
    plain = replace(config, entropy=False)
    n = steps_per_unit(spun, plain, params, column)
    assert line["dt"] == BOX_UNIT / n

    def advance(state, config, units, steps=n, **options):
        return box.run(state, config, params, column, BOX_UNIT / steps, units * steps, **options)

    begin = advance(spun, plain, 3).state._replace(ledger=box.zero_ledger(config))
    halves = [advance(begin, config, 3, save_every=n)]
    halves.append(advance(halves[0].state, config, 3, save_every=n))
    middle, end = (half.state for half in halves)

    spans = ((begin, end, 6), (begin, middle, 3), (middle, end, 3))
    expected = {name: [] for name in ("heat_from_ground", "rain", "returned_heat", "energy_change")}
    mixing, share = [], []
    for before, after, units in spans:
        time = units * BOX_UNIT
        expected["heat_from_ground"].append(-float((after.slab.energy - before.slab.energy).mean()) / time)
        expected["rain"].append(params.planet.latent_ref * float(after.ledger.rain - before.ledger.rain) / time)
        expected["returned_heat"].append(float(after.ledger.returned - before.ledger.returned) / time)
        supplied = float(after.ledger.radiation - before.ledger.radiation) / time
        gaps = box.budget(before, after, config, params, column, time)
        expected["energy_change"].append(supplied + float(gaps["energy"]))
        if config.entropy:
            produced = {name: float(after.ledger.entropy.production[name] - value) / time
                        for name, value in before.ledger.entropy.production.items()}
            mixing.append(300 * produced["scheme: mixing"])
            share.append((produced["scheme: mixing"] + produced["scheme: returned heat"]) / sum(produced.values()))
    for name, values in expected.items():
        np.testing.assert_allclose(line[name], values, rtol=1e-7, atol=1e-9, err_msg=name)
    assert abs(line["energy_change"][0]) > 1 and abs(line["heat_from_ground"][0]) > 1

    whole = box.budget(begin, end, config, params, column, 6 * BOX_UNIT)
    assert line["mass_gap"] == pytest.approx(float(whole["mass"]), abs=1e-9)
    finer = [advance(end, config, 1, steps).state for steps in (n, 2 * n)]
    gap = [float(box.budget(end, after, config, params, column, BOX_UNIT)["energy"]) for after in finer]
    np.testing.assert_allclose(line["energy_gap"], gap, rtol=1e-4)
    assert abs(gap[1]) < abs(gap[0])

    if kind == "dilute":
        assert line["mixing_production"] is None and line["scheme_share"] is None and line["entropy_gap"] is None
    else:
        np.testing.assert_allclose(line["mixing_production"], mixing, rtol=1e-6)
        np.testing.assert_allclose(line["scheme_share"], share, rtol=1e-6)
        assert line["entropy_gap"] == pytest.approx(300 * float(whole["entropy"]), rel=1e-4)
    snapshots = [np.concatenate([np.asarray(getattr(half.snapshots.air, name)) for half in halves])
                 for name in ("w", "mass")]
    if hydrostatic:
        assert line["largest_w"] is None
    else:
        assert line["largest_w"] == pytest.approx(np.abs(snapshots[0]).max(), rel=1e-7) and line["largest_w"] > 0
    if kind == "dry":
        assert line["min_vapour"] is None and line["negative_vapour_mass"] is None
    else:
        vapour = np.concatenate([np.asarray(half.snapshots.air.water[0]) for half in halves])
        assert line["min_vapour"] == pytest.approx(min((vapour / snapshots[1]).min(), 0), abs=1e-12)
        assert line["negative_vapour_mass"] == pytest.approx(np.minimum(vapour, 0).sum(axis=1).mean(), abs=1e-12)

    capsys.readouterr()
    output.write_text(json.dumps(line) + "\n")
    script.main(["--table", "--output", str(output)])
    header, _, row = capsys.readouterr().out.splitlines()
    assert "heat from the ground (W/m2)" in header and f"| {kind} |" in row and "8x6x6" in row


@pytest.mark.slow
def test_the_spin_up_is_made_once_and_kept(script, tmp_path, monkeypatch):
    output = tmp_path / "results.jsonl"
    path = tmp_path / "quick-spinup-box-dry-hydrostatic.npz"
    script.main(box_arguments("box-dry", output, hydrostatic=True))
    assert list(tmp_path.iterdir()) == [path]                                   # no line, no file half written
    made = path.read_bytes()
    with np.load(path) as saved:
        arguments, about = json.loads(str(saved["arguments"])), json.loads(str(saved["about"]))
    assert arguments["rung"] == "box-dry" and arguments["hydrostatic"] is True and arguments["seconds"] == 240
    assert about["commit"] and about["restarts"] == 0 and about["dt"] > 0

    def refuse(*args, **kwargs):
        raise AssertionError("the spin-up was made again")

    with monkeypatch.context() as patch:
        patch.setattr(script.box, "run", refuse)
        script.main(box_arguments("box-dry", output, hydrostatic=True))
    assert path.read_bytes() == made
    monkeypatch.setattr(script, "QUICK_TIMES", script.QUICK_TIMES._replace(spin_up=13))
    for scheme in (None, "upwind3"):
        with pytest.raises(ValueError, match="other arguments"):
            script.main(box_arguments("box-dry", output, scheme, hydrostatic=True))
    assert path.read_bytes() == made and not output.exists()


@pytest.mark.slow
def test_a_box_run_that_fails_restarts_from_the_spin_up_with_half_the_step(script, tmp_path, monkeypatch, capsys):
    output = tmp_path / "results.jsonl"
    calls = []

    def outgrown(config, params, column, state, steps, times):
        calls.append((steps, state))
        if len(calls) != 3:
            raise FloatingPointError("step 7: too fast")
        measured = {name: None for name in script.BOX_MEASURED}
        return {**measured, "energy_gap": [0., 0.], "mass_gap": 0.}

    monkeypatch.setattr(script, "box_measure", outgrown)
    script.main(box_arguments("box-dry", output, "upwind3"))
    line, = lines(output)
    steps = [n for n, _ in calls]
    assert steps == [steps[0], 2 * steps[0], 4 * steps[0]]
    assert line["restarts"] == 2 and line["dt"] == BOX_UNIT / steps[-1] and "failed" not in line
    for _, state in calls[1:]:
        np.testing.assert_array_equal(state.air.entropy, calls[0][1].air.entropy)

    calls[:] = [(0, None)] * 3                                                  # no third attempt succeeds now
    with pytest.raises(SystemExit, match="too fast"):
        script.main(box_arguments("box-dry", output, "centred2"))
    _, failed = lines(output)
    assert len(calls) == 7 and failed["restarts"] == 3 and failed["failed"] == "step 7: too fast"
    capsys.readouterr()
    script.main(["--table", "--output", str(output)])
    row = capsys.readouterr().out.splitlines()[-2]                             # before "upwind3"
    assert "centred2" in row and "failed: step 7: too fast" in row


def refusing(script, monkeypatch, refused):
    """``box.run`` that is given 100 times the step in the calls whose numbers ``refused`` holds, so that it refuses it
    with its own message; (state, dt) of every call."""
    calls = []
    original = script.box.run

    def run(state, config, params, column, dt, nsteps, **options):
        calls.append((state, dt))
        return original(state, config, params, column, dt * (100 if len(calls) in refused else 1), nsteps, **options)

    monkeypatch.setattr(script.box, "run", run)
    return calls


@pytest.mark.slow
def test_a_step_refused_in_the_middle_of_a_run_restarts_it(script, tmp_path, monkeypatch):
    """A run is settling, two halves and two runs for the gap: the third call is the second half."""
    output = tmp_path / "results.jsonl"
    script.main(box_arguments("box-dry", output))
    calls = refusing(script, monkeypatch, {3})
    script.main(box_arguments("box-dry", output, "upwind3"))
    line, = lines(output)
    assert line["restarts"] == 1 and "failed" not in line and len(calls) == 3 + 5
    (start, dt), (again, half) = calls[0], calls[3]
    assert half == line["dt"] == dt / 2
    np.testing.assert_array_equal(again.air.entropy, start.air.entropy)         # from the spun-up state


@pytest.mark.slow
def test_a_run_whose_step_is_refused_four_times_is_a_failed_line(script, tmp_path, monkeypatch):
    output = tmp_path / "results.jsonl"
    script.main(box_arguments("box-dry", output))
    calls = refusing(script, monkeypatch, {1, 2, 3, 4})
    with pytest.raises(SystemExit, match="exceeds"):
        script.main(box_arguments("box-dry", output, "upwind3"))
    line, = lines(output)
    assert len(calls) == 4 and line["restarts"] == 3 and line["failed"].startswith("dt = ")


def test_another_value_error_ends_the_run(script):
    calls = []

    def attempt(steps):
        calls.append(steps)
        raise ValueError("state.air.mass has shape (1,)")

    with pytest.raises(ValueError, match="has shape"):
        script.restarted(attempt, 4)
    assert calls == [4]


def test_a_quick_box_run_leaves_the_results_folder_alone(script, monkeypatch, tmp_path):
    monkeypatch.setattr(script, "RESULTS", tmp_path)
    folders = []

    def stressed(rung, scheme, limiter, hydrostatic, quick, folder):
        folders.append((quick, folder))
        return {"quick": quick, "failed": "", "restarts": 3}

    monkeypatch.setattr(script, "box_stress", stressed)
    for quick in (["--quick"], []):
        with pytest.raises(SystemExit):
            script.main(["--rung", "box-dry", "--scheme", "upwind3", *quick])
    (_, scratch), (_, real) = folders
    assert real == tmp_path and scratch != tmp_path and not scratch.exists()


@pytest.mark.parametrize("arguments", (
    ["--rung", "box-dry", "--scheme", "upwind3", "--cells", "8"],
    ["--rung", "box-dry", "--scheme", "upwind3", "--start", "1"],
    ["--rung", "box-dry", "--scheme", "upwind3", "--extrapolate", "b"],
    ["--rung", "boussinesq-dry", "--spin-up"],
    ["--rung", "box-dry"]))
def test_what_a_rung_cannot_take_is_refused(script, arguments):
    with pytest.raises(SystemExit) as stop:
        script.main(arguments)
    assert stop.value.code == 2


def test_box_lines_make_a_second_table(script):
    bouss = {"rung": "boussinesq-dry", "scheme": "upwind3", "limiter": None, "hydrostatic": False, "cells": 24,
             "start": 0, "dt": .01, "restarts": 0, "seconds": 1., "failed": "x"}
    full = {"rung": "box-full", "scheme": "upwind3", "limiter": "monotone", "hydrostatic": False, "cells": [16, 24, 24],
            "dt": 1.25, "restarts": 1, "seconds": 60., "heat_from_ground": [100., 99., 101.],
            "rain": [80., 70., 90.], "returned_heat": [-.5, -.4, -.6], "energy_change": [3., 4., 2.],
            "mixing_production": [1.25, 1., 1.5], "scheme_share": [.1, .11, .09], "largest_w": 12.5,
            "energy_gap": [.02, -.005], "entropy_gap": 1e-4, "mass_gap": 2e-9, "min_vapour": -1e-5,
            "negative_vapour_mass": -2e-6}
    dilute = {**full, "rung": "box-dilute", "hydrostatic": True, "mixing_production": None, "scheme_share": None,
              "entropy_gap": None, "largest_w": None}
    first, second = script.table([full, bouss, dilute]).split("\n\n")
    assert first == script.table([bouss])
    header, _, *rows = second.splitlines()
    assert [name.strip() for name in header.split("|")[5:-1]] == [
        "heat from the ground (W/m2)", "rain (W/m2)", "returned heat (W/m2)", "change of energy (W/m2)",
        "scheme: mixing x 300 K (W/m2)", "scheme's share (1)", "largest w (m/s)", "energy gap at dt, dt/2 (W/m2)",
        "entropy gap x 300 K (W/m2)", "mass gap (kg/m2)", "most negative vapour (1)", "negative vapour mass (kg/m2)",
        "dt (s)", "restarts", "seconds"]
    assert len(rows) == 2 and "dilute" in rows[0] and "full" in rows[1]
    assert {row.count("|") for row in (header, *rows)} == {header.count("|")}
    names = [c.strip() for c in header.split("|")]
    wet = dict(zip(names, (c.strip() for c in rows[1].split("|"))))
    assert wet["heat from the ground (W/m2)"] == "100.0 (99.0, 101.0)"
    assert wet["returned heat (W/m2)"] == "-0.50 (-0.40, -0.60)"
    assert wet["scheme: mixing x 300 K (W/m2)"] == "+1.25 (+1.00, +1.50)"
    assert wet["scheme's share (1)"] == "+0.100 (+0.110, +0.090)"
    assert wet["energy gap at dt, dt/2 (W/m2)"] == "+2.0e-02, -5.0e-03" and wet["scheme"] == "upwind3 monotone"
    assert wet["cells"] == "16x24x24" and wet["largest w (m/s)"] == "12.5"
    dry = dict(zip(names, (c.strip() for c in rows[0].split("|"))))
    assert dry["model"] == "hydrostatic"
    assert dry["scheme: mixing x 300 K (W/m2)"] == dry["scheme's share (1)"] == dry["entropy gap x 300 K (W/m2)"] == "–"
    assert dry["largest w (m/s)"] == "–"
