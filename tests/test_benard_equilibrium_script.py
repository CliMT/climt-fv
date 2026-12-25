"""scripts/experiments/benard_equilibrium.py: blocks of a run that stops and goes on, fails and tries again, and the
table of its means."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from climt_fv import dycore
from climt_fv.benard import box, cases
from tests.benard_helpers import on_jax

pytest.importorskip("jax")
pytestmark = pytest.mark.jax

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "experiments" / "benard_equilibrium.py"
BLOCK = 60.                                                             # s


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("benard_equilibrium", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arguments(out, blocks, kind="full", *extra, **changed):
    options = {"--columns": 16, "--levels": 8, "--block": BLOCK, **{f"--{k}": v for k, v in changed.items()}}
    return ([kind, "--days", repr(blocks * options["--block"] / 86400), "--out", str(out)]
            + [str(x) for pair in options.items() for x in pair] + list(extra))


def lines(out):
    return [json.loads(line) for line in (out / "blocks.jsonl").read_text().splitlines()]


def timeless(out):
    return [{name: value for name, value in line.items() if name != "seconds"} for line in lines(out)]


def saved(out):
    with np.load(out / "state.npz") as file:
        return {name: file[name] for name in file.files}


def assert_the_same_run(one, other):
    assert timeless(one) == timeless(other)
    a, b = saved(one), saved(other)
    assert a.keys() == b.keys()
    for name in a:
        if name != "line":                                              # holds the seconds
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.slow
@pytest.mark.parametrize("kind, extra", (("full", ()), ("dry", ("--non-hydrostatic",))))
def test_a_run_in_two_parts_is_the_run_in_one(script, tmp_path, kind, extra):
    one, two = tmp_path / "one", tmp_path / "two"
    script.main(arguments(one, 2, kind, *extra))
    script.main(arguments(two, 1, kind, *extra))
    assert [line["block"] for line in lines(two)] == [1]
    # The second part in a process of its own, as after a stop.
    done = subprocess.run([sys.executable, str(SCRIPT), *arguments(two, 2, kind, *extra)], cwd=ROOT,
                          env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert "Warning" not in done.stderr
    assert [line["block"] for line in lines(two)] == [1, 2]
    assert_the_same_run(one, two)


@pytest.mark.slow
@pytest.mark.parametrize("kind, hydrostatic", (("full", True), ("dry", False)))
def test_a_line_holds_the_numbers_of_its_block(script, tmp_path, kind, hydrostatic):
    script.main(arguments(tmp_path, 1, kind, *([] if hydrostatic else ["--non-hydrostatic"])))
    line, = lines(tmp_path)
    state = saved(tmp_path)
    config, params, column, before = cases.pauluis_held(kind, 16, 8, hydrostatic=hydrostatic)
    n = round(BLOCK / line["dt"])
    assert line["dt"] == BLOCK / n and n % (script.SNAPSHOTS * script.CHECK_EVERY) == 0
    assert line["restarts"] == 0 and line["seconds"] > 0 and line["commit"]
    assert line["block"] == 1 and line["days"] == BLOCK / 86400 and line["kind"] == kind
    result = box.run(on_jax(before), config, params, column, line["dt"], n, save_every=n // script.SNAPSHOTS)
    after = result.state
    np.testing.assert_array_equal(state[".air.mass"], after.air.mass)
    ledger = after.ledger

    assert line["radiation"] == pytest.approx(float(ledger.radiation) / BLOCK, rel=1e-12)
    assert line["rain"] == pytest.approx(float(ledger.rain) / BLOCK, rel=1e-12, abs=1e-30)
    latent = dycore.thermo.latent_heat(params.t_ground, params.planet)
    assert line["latent_heat"] == pytest.approx(float(latent * ledger.evaporation) / BLOCK, rel=1e-12, abs=1e-30)
    for part in ("exchange", "production"):
        rates = getattr(ledger.entropy, part)
        assert line[part].keys() == rates.keys()
        for name, value in rates.items():
            assert line[part][name] == pytest.approx(float(value) / BLOCK, rel=1e-12, abs=1e-30), name
    if kind == "dry":
        assert line["latent_heat"] == 0
        # Only the sensible heat takes energy from the ground.
        lost = float(np.mean(before.slab.energy - state[".slab.energy"])) / BLOCK
        assert line["sensible_heat"] == pytest.approx(lost, rel=1e-6)
    else:
        assert line["latent_heat"] > 0
    assert line["sensible_heat"] > 0

    gaps = box.budget(on_jax(before), after, config, params, column, BLOCK)
    for key, name in (("energy_gap", "energy"), ("entropy_gap", "entropy"), ("mass_gap", "mass"),
                      ("water_gap", "water")):
        # The gap in entropy is a small difference, and its last digits depend on the order of the sum.
        assert line[key] == pytest.approx(float(gaps[name]), rel=1e-9, abs=1e-30), key
    assert line["energy_change"] == pytest.approx(line["radiation"] + line["energy_gap"], rel=1e-12)

    air = result.snapshots.air
    assert line["largest_wind"] == float(max(abs(np.asarray(u)).max() for u in air.wind)) > 0
    if hydrostatic:
        assert line["largest_w"] is None
    else:
        assert line["largest_w"] == float(abs(np.asarray(air.w)).max()) > 0
    if kind == "dry":
        assert line["min_vapour"] is None and line["negative_vapour_mass"] is None
    else:
        vapour, mass = np.asarray(air.water[0]), np.asarray(air.mass)
        assert line["min_vapour"] == min(float((vapour / mass).min()), 0.)
        assert line["negative_vapour_mass"] == float(np.minimum(vapour, 0.).sum(axis=1).mean())


@pytest.mark.slow
def test_a_run_that_has_got_there_does_nothing_and_a_longer_one_goes_on(script, tmp_path, monkeypatch):
    script.main(arguments(tmp_path, 2, "dry"))
    before = (tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(script.box, "run", None)                          # a call would fail
        script.main(arguments(tmp_path, 2, "dry"))
        script.main(arguments(tmp_path, 1, "dry"))
    assert ((tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()) == before
    script.main(arguments(tmp_path, 3, "dry"))
    assert [line["block"] for line in lines(tmp_path)] == [1, 2, 3]


def test_other_arguments_do_not_go_on_from_a_state(script, tmp_path):
    script.main(arguments(tmp_path, 1, "dry"))
    before = (tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()
    for name, other in (("kind", arguments(tmp_path, 2, "full")),
                        ("hydrostatic", arguments(tmp_path, 2, "dry", "--non-hydrostatic")),
                        ("columns", arguments(tmp_path, 2, "dry", columns=18)),
                        ("levels", arguments(tmp_path, 2, "dry", levels=10)),
                        ("block", arguments(tmp_path, 2, "dry", block=30.))):
        with pytest.raises(SystemExit) as stop:
            script.main(other)
        assert isinstance(stop.value.code, str) and f"{name} " in stop.value.code, stop.value.code
        assert ((tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()) == before


def test_lines_without_a_state_are_not_added_to(script, tmp_path):
    (tmp_path / "blocks.jsonl").write_text('{"block": 1}\n')
    with pytest.raises(SystemExit) as stop:
        script.main(arguments(tmp_path, 2, "dry"))
    assert "state.npz" in stop.value.code
    assert (tmp_path / "blocks.jsonl").read_text() == '{"block": 1}\n'


def failing(script, monkeypatch, errors):
    """``box.run`` that raises the next of ``errors`` at each call, and runs where that is None; the dt of each call."""
    calls = []

    def run(state, config, params, column, dt, nsteps, **options):
        calls.append(dt)
        error = errors.pop(0) if errors else None
        if error:
            raise error
        return original(state, config, params, column, dt, nsteps, **options)

    original = script.box.run
    monkeypatch.setattr(script.box, "run", run)
    return calls


def test_a_failed_run_keeps_its_last_good_state(script, tmp_path, monkeypatch):
    script.main(arguments(tmp_path, 1, "dry"))
    before = (tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()
    calls = failing(script, monkeypatch, [FloatingPointError("step 7: no longer finite")] * 4)
    with pytest.raises(SystemExit) as stop:
        script.main(arguments(tmp_path, 3, "dry"))
    assert "block 2" in stop.value.code and "step 7: no longer finite" in stop.value.code
    np.testing.assert_allclose(calls, [calls[0] / 2**i for i in range(4)])
    assert ((tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()) == before


def test_a_block_that_fails_is_tried_again_with_half_the_step(script, tmp_path, monkeypatch):
    calls = failing(script, monkeypatch, [FloatingPointError("no longer finite")])
    script.main(arguments(tmp_path, 2, "dry"))
    first, second = lines(tmp_path)
    assert first["restarts"] == 1 and first["dt"] == calls[1] == calls[0] / 2
    assert second["restarts"] == 0 and second["dt"] == calls[2]


def test_a_step_that_is_too_long_is_halved(script, tmp_path, monkeypatch):
    """The refusal is the one of ``box.run``, for a step of 10 s."""
    monkeypatch.setattr(script, "CHECK_EVERY", 1)
    monkeypatch.setattr(script.box, "max_stable_dt", lambda *a, **k: 1e3)
    script.main(arguments(tmp_path, 1, "dry"))
    line, = lines(tmp_path)
    assert line["restarts"] >= 1 and line["dt"] == 10. / 2**line["restarts"]


def test_another_value_error_is_not_tried_again(script, tmp_path, monkeypatch):
    calls = failing(script, monkeypatch, [ValueError("state.air.mass has shape (1,)")])
    with pytest.raises(ValueError, match="has shape"):
        script.main(arguments(tmp_path, 1, "dry"))
    assert len(calls) == 1 and not (tmp_path / "state.npz").exists()


def interrupt(*args, **kwargs):
    raise KeyboardInterrupt


def half_a_state(file, **arrays):
    Path(file).write_bytes(b"PK half a file")
    raise KeyboardInterrupt


@pytest.mark.slow
@pytest.mark.parametrize("stage", ("state", "rename", "append", "half a line", "no newline"))
def test_a_stop_while_writing_loses_at_most_the_block(script, tmp_path, monkeypatch, stage):
    whole, stopped = tmp_path / "whole", tmp_path / "stopped"
    script.main(arguments(whole, 3, "dry"))
    script.main(arguments(stopped, 1, "dry"))
    if stage in ("state", "rename", "append"):
        with monkeypatch.context() as patch:
            target, name, fake = {"state": (script.np, "savez", half_a_state),
                                  "rename": (script.os, "replace", interrupt),
                                  "append": (script, "_append", interrupt)}[stage]
            patch.setattr(target, name, fake)
            with pytest.raises(KeyboardInterrupt):
                script.main(arguments(stopped, 3, "dry"))
        # The state is that of a whole block, and its line is missing only if the state is the new one.
        assert saved(stopped)["block"] == (2 if stage == "append" else 1)
        assert [line["block"] for line in lines(stopped)] == [1]
    else:
        script.main(arguments(stopped, 2, "dry"))
        text = (stopped / "blocks.jsonl").read_text()
        cut = len(text) - 1 if stage == "no newline" else len(text) - 40
        (stopped / "blocks.jsonl").write_text(text[:cut])
    script.main(arguments(stopped, 3, "dry"))
    assert [line["block"] for line in lines(stopped)] == [1, 2, 3]
    assert_the_same_run(whole, stopped)


def fake_line(block, value):
    return {"block": block, "days": block / 4, "kind": "full", "sensible_heat": value, "latent_heat": 10 * value,
            "radiation": -11 * value, "exchange": {"radiation": -value / 100},
            "production": {"friction": value / 1000, "scheme: mixing": value / 500}}


@pytest.mark.parametrize("temperature", (None, 100.))
def test_the_table_gives_the_means_of_the_days_asked_for(script, tmp_path, capsys, temperature):
    # Blocks of 6 hours; days 0.25 to 1.25 are blocks 2 to 5, block 6 is outside.
    with (tmp_path / "blocks.jsonl").open("w") as file:
        for block, value in enumerate((100., 1., 2., 3., 6., 100.), start=1):
            file.write(json.dumps(fake_line(block, value)) + "\n")
    script.main(["full", "--out", str(tmp_path), "--table", "0.25-1.25"]
                + ([] if temperature is None else ["--temperature", str(temperature)]))
    out = capsys.readouterr().out
    rows = {cells[0]: cells[1:] for cells in
            ([cell.strip() for cell in row.strip("|").split("|")] for row in out.splitlines() if row.startswith("|"))}
    T = temperature or 281.3
    assert "4 blocks" in out
    assert rows["sensible heat"] == ["3.00", "1.50", "4.50"]
    assert rows["latent heat"] == ["30.00", "15.00", "45.00"]
    assert rows["radiation"] == ["-33.00", "-16.50", "-49.50"]
    assert rows["exchange: radiation"] == [f"{-T * x / 100:.2f}" for x in (3., 1.5, 4.5)]
    assert rows["production: friction"] == [f"{T * x / 1000:.2f}" for x in (3., 1.5, 4.5)]
    assert rows["production: total"] == [f"{T * x * 3 / 1000:.2f}" for x in (3., 1.5, 4.5)]


def test_the_table_of_dry_air_uses_its_temperature_and_needs_two_blocks(script, tmp_path, capsys):
    with (tmp_path / "blocks.jsonl").open("w") as file:
        for block in (1, 2):
            file.write(json.dumps({**fake_line(block, 2.), "kind": "dry"}) + "\n")
    script.main(["dry", "--out", str(tmp_path), "--table", "0-1"])
    assert f"{298.15 * 2 / 1000:.2f}" in capsys.readouterr().out
    for wrong in (["dry", "--table", "0-0.25"], ["full", "--table", "0-1"]):
        with pytest.raises(SystemExit) as stop:
            script.main([*wrong, "--out", str(tmp_path)])
        assert isinstance(stop.value.code, str)
