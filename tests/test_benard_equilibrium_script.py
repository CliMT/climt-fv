"""scripts/experiments/benard_equilibrium.py: blocks of a run that stops and goes on, fails and tries again, and the
table of its means."""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from climt_fv import BOUNDED, UNLIMITED, dycore
from climt_fv.benard import box, cases
from tests.benard_helpers import on_jax

pytest.importorskip("jax")
pytestmark = [pytest.mark.jax, pytest.mark.filterwarnings("error:.*will go after one release")]    # no old names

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
def test_a_line_holds_the_numbers_of_its_block(script, tmp_path, monkeypatch, kind, hydrostatic):
    # A clock that goes on 0.02 s each time it is read: a block on a fast machine.
    clock = itertools.count()
    monkeypatch.setattr(script, "time", types.SimpleNamespace(time=lambda: .02 * next(clock)))
    script.main(arguments(tmp_path, 1, kind, *([] if hydrostatic else ["--non-hydrostatic"])))
    line, = lines(tmp_path)
    state = saved(tmp_path)
    config, params, column, before = cases.pauluis_held(kind, 16, 8, hydrostatic=hydrostatic)
    n = round(BLOCK / line["dt"])
    assert line["dt"] == BLOCK / n and n % (script.SNAPSHOTS * script.CHECK_EVERY) == 0
    assert line["restarts"] == 0 and line["seconds"] == pytest.approx(.02) and line["commit"]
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
    for i, name in enumerate(("vapour", "rain")):
        if kind == "dry":
            assert line[f"min_{name}"] is None and line[f"negative_{name}_mass"] is None
        else:
            water, mass = np.asarray(air.water[i]), np.asarray(air.mass)
            assert line[f"min_{name}"] == min(float((water / mass).min()), 0.)
            assert line[f"negative_{name}_mass"] == float(np.minimum(water, 0.).sum(axis=1).mean())


def test_what_is_negative_of_a_water(script):
    mass = np.full((2, 3, 1, 2), 10.)                                   # (time, level, y, x), kg/m2
    water = np.zeros_like(mass)
    assert script.below_zero(water, mass) == (0., 0.)
    water[0, 1, 0, 0], water[1, 2, 0, 1], water[1, 0, 0, 1] = -.02, -.06, 5.
    # Four columns in all, and the positive water of a column does not make up for the negative.
    assert script.below_zero(water, mass) == pytest.approx((-.006, -.08 / 4), rel=1e-12)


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
    found = sorted(os.listdir(tmp_path))
    for name, other in (("kind", arguments(tmp_path, 2, "full")),
                        ("hydrostatic", arguments(tmp_path, 2, "dry", "--non-hydrostatic")),
                        ("columns", arguments(tmp_path, 2, "dry", columns=18)),
                        ("levels", arguments(tmp_path, 2, "dry", levels=10)),
                        ("block", arguments(tmp_path, 2, "dry", block=30.)),
                        ("water_limiter", arguments(tmp_path, 2, "dry", "--water-limiter", "monotone")),
                        ("n_acoustic", arguments(tmp_path, 2, "dry", "--non-hydrostatic", "--n-acoustic", "4")),
                        ("longest_step", arguments(tmp_path, 2, "dry", "--longest-step", "4")),
                        ("imposed_wind", arguments(tmp_path, 2, "dry", "--imposed-wind"))):
        with pytest.raises(SystemExit) as stop:
            script.main(other)
        assert isinstance(stop.value.code, str) and f"{name} " in stop.value.code, stop.value.code
        assert ((tmp_path / "state.npz").read_bytes(), (tmp_path / "blocks.jsonl").read_bytes()) == before
        assert sorted(os.listdir(tmp_path)) == found


def test_the_options_of_the_scheme_reach_the_run(script, tmp_path, monkeypatch):
    seen = {}

    def run(state, config, params, column, dt, steps, **_):
        seen.update(config=config.dycore, dt=dt)
        raise SystemExit

    monkeypatch.setattr(script.box, "run", run)
    with pytest.raises(SystemExit):
        script.main(arguments(tmp_path, 1, "full", "--non-hydrostatic"))
    assert seen["config"].entropy == seen["config"].water == UNLIMITED
    assert seen["config"].n_acoustic is None and seen["dt"] > .05
    with pytest.raises(SystemExit):
        script.main(arguments(tmp_path, 1, "full", "--non-hydrostatic", "--water-limiter", "monotone",
                              "--n-acoustic", "4", "--longest-step", ".05"))
    assert (seen["config"].entropy, seen["config"].water) == (UNLIMITED, BOUNDED)
    assert seen["config"].n_acoustic == 4 and seen["dt"] <= .05


def test_a_state_from_before_the_options_of_the_scheme_goes_on(script, tmp_path):
    script.main(arguments(tmp_path, 1, "dry"))
    old = saved(tmp_path)
    made_with = json.loads(str(old["arguments"]))
    for name in ("water_limiter", "n_acoustic", "longest_step", "imposed_wind"):
        assert made_with.pop(name) is None
    assert old.pop(".ledger.work") == 0.
    np.savez(tmp_path / "state.npz", **{**old, "arguments": json.dumps(made_with)})
    script.main(arguments(tmp_path, 2, "dry"))
    assert [line["block"] for line in lines(tmp_path)] == [1, 2]


def test_a_run_with_the_mean_wind_of_the_paper(script, tmp_path):
    script.main(arguments(tmp_path, 1, "dry", "--imposed-wind"))
    line, = lines(tmp_path)
    assert len(line["mean_wind"]) == 8 and line["mean_wind"][0] == pytest.approx(5., abs=.01)
    assert line["energy_change"] == pytest.approx(line["radiation"] + line["imposed_work"] + line["energy_gap"])
    assert line["imposed_work"] != 0. and abs(line["production"]["imposed wind"]) < 1e-18
    script.main(arguments(tmp_path, 2, "dry", "--imposed-wind"))
    assert [line["block"] for line in lines(tmp_path)] == [1, 2]


@pytest.mark.slow
def test_a_run_with_the_options_of_the_scheme(script, tmp_path):
    script.main(arguments(tmp_path, 1, "full", "--non-hydrostatic", "--water-limiter", "monotone", "--n-acoustic", "4",
                          "--longest-step", ".09"))
    line, = lines(tmp_path)
    assert line["dt"] <= .09 and line["restarts"] == 0 and line["min_vapour"] == 0. and line["largest_w"] > 0


@pytest.mark.parametrize("wrong, named", ((("--n-acoustic", "4"), "--non-hydrostatic"),
                                          (("--non-hydrostatic", "--n-acoustic", "3"), "even"),
                                          (("--non-hydrostatic", "--n-acoustic", "0"), "even"),
                                          (("--longest-step", "0"), "positive"),
                                          (("--longest-step", "inf"), "finite"),
                                          (("--longest-step", "nan"), "finite")))
def test_wrong_options_of_the_scheme_are_named(script, tmp_path, capsys, wrong, named):
    with pytest.raises(SystemExit):
        script.main(arguments(tmp_path, 1, "full", *wrong))
    assert named in capsys.readouterr().err


def test_lines_without_a_state_are_not_added_to(script, tmp_path):
    (tmp_path / "blocks.jsonl").write_text('{"block": 1}\n')
    with pytest.raises(SystemExit) as stop:
        script.main(arguments(tmp_path, 2, "dry"))
    assert "state.npz" in stop.value.code
    assert (tmp_path / "blocks.jsonl").read_text() == '{"block": 1}\n'
    assert os.listdir(tmp_path) == ["blocks.jsonl"]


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
    file.write(b"PK half a file")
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


def test_a_failure_of_the_first_block_says_that_there_is_no_state(script, tmp_path, monkeypatch):
    failing(script, monkeypatch, [FloatingPointError("no longer finite")] * 4)
    with pytest.raises(SystemExit) as stop:
        script.main(arguments(tmp_path / "out", 2, "dry"))
    assert "block 1" in stop.value.code and "no state yet" in stop.value.code
    assert "block before" not in stop.value.code
    assert not list((tmp_path / "out").iterdir())


def test_the_message_of_a_failed_run_keeps_a_relative_path_as_it_is(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    failing(script, monkeypatch, [FloatingPointError("no longer finite")] * 4)
    with pytest.raises(SystemExit) as stop:
        script.main(arguments("out", 1, "dry"))
    assert stop.value.code.endswith("no longer finite. There is no state yet.")
    script.main(arguments("out", 1, "dry"))
    failing(script, monkeypatch, [FloatingPointError("no longer finite")] * 4)
    with pytest.raises(SystemExit) as stop:
        script.main(arguments("out", 2, "dry"))
    assert stop.value.code.endswith("no longer finite. The state in out/state.npz is that of the block before.")


@pytest.mark.slow
def test_lines_beyond_the_state_are_dropped(script, tmp_path):
    """As in a folder copied during a run: the state is that of an earlier block than the last line."""
    whole, copied = tmp_path / "whole", tmp_path / "copied"
    script.main(arguments(whole, 4, "dry"))
    script.main(arguments(copied, 2, "dry"))
    old = (copied / "state.npz").read_bytes()
    script.main(arguments(copied, 4, "dry"))
    (copied / "state.npz").write_bytes(old)
    with (copied / "blocks.jsonl").open("a") as file:
        file.write('{"block": 5, "da')
    script.main(arguments(copied, 2, "dry"))                             # got there: only the lines are put right
    assert [line["block"] for line in lines(copied)] == [1, 2]
    script.main(arguments(copied, 4, "dry"))
    assert [line["block"] for line in lines(copied)] == [1, 2, 3, 4]
    assert_the_same_run(whole, copied)


def test_the_files_are_on_the_disk_before_they_count(script, tmp_path, monkeypatch):
    """The state is synced, all of it, before it gets its name, and the lines after a line is appended."""
    events = []
    fsync, replace = os.fsync, os.replace

    def synced(fd):
        events.append(("fsync", os.fstat(fd).st_ino, os.fstat(fd).st_size))
        fsync(fd)

    def renamed(source, target):
        events.append(("replace", os.stat(source).st_ino, os.stat(source).st_size))
        replace(source, target)

    monkeypatch.setattr(script.os, "fsync", synced)
    monkeypatch.setattr(script.os, "replace", renamed)
    script.main(arguments(tmp_path, 1, "dry"))
    state, appended = os.stat(tmp_path / "state.npz"), os.stat(tmp_path / "blocks.jsonl")
    assert events == [("fsync", state.st_ino, state.st_size), ("replace", state.st_ino, state.st_size),
                      ("fsync", appended.st_ino, appended.st_size)]


def test_the_commit_is_that_of_the_start_of_the_process(script, tmp_path, monkeypatch):
    calls = []

    def commit():
        assert not (tmp_path / "state.npz").exists()                     # before the first block
        calls.append(None)
        return f"commit {len(calls)}"

    monkeypatch.setattr(script, "_commit", commit)
    script.main(arguments(tmp_path, 2, "dry"))
    assert [line["commit"] for line in lines(tmp_path)] == ["commit 1"] * 2


@pytest.mark.parametrize("missing", ("git", "repository"))
def test_without_git_the_commit_is_unknown(script, tmp_path, monkeypatch, missing):
    if missing == "git":
        monkeypatch.setenv("PATH", str(tmp_path))
    else:
        monkeypatch.setattr(script, "ROOT", tmp_path)
    script.main(arguments(tmp_path / "out", 1, "dry"))
    assert lines(tmp_path / "out")[0]["commit"] == "unknown"


def test_a_folder_that_cannot_be_made_stops_the_run_before_it_computes(script, tmp_path, monkeypatch):
    calls = failing(script, monkeypatch, [])
    (tmp_path / "file").write_text("")
    with pytest.raises(OSError):
        script.main(arguments(tmp_path / "file" / "out", 1, "dry"))
    assert not calls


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
    script.main(["dry", "--out", str(tmp_path), "--table", "0-0.5"])
    assert f"{298.15 * 2 / 1000:.2f}" in capsys.readouterr().out
    for wrong in (["dry", "--table", "0-0.25"], ["full", "--table", "0-0.5"]):
        with pytest.raises(SystemExit) as stop:
            script.main([*wrong, "--out", str(tmp_path)])
        assert isinstance(stop.value.code, str)


def write_lines(out, blocks, tail=""):
    text = "".join(json.dumps(fake_line(block, 1.)) + "\n" for block in blocks)
    (out / "blocks.jsonl").write_text(text + tail)


@pytest.mark.parametrize("blocks, interval, last", (
    ((1, 2, 3, 4), "0-2", "day 1"),                 # the lines do not reach day 2
    ((1, 2, 4, 5), "0-1.25", "day 1.25"),           # block 3 is missing
    ((3, 4, 5), "0-1.25", "day 1.25"),              # blocks 1 and 2 are
    ((1, 2, 3, 3, 4), "0-1", "day 1"),              # block 3 is there twice
    ((), "0-1", "no line"),
))
def test_a_table_is_only_of_the_whole_interval(script, tmp_path, capsys, blocks, interval, last):
    write_lines(tmp_path, blocks)
    with pytest.raises(SystemExit) as stop:
        script.main(["full", "--out", str(tmp_path), "--table", interval])
    assert last in stop.value.code, stop.value.code
    assert not capsys.readouterr().out


def test_the_table_ignores_a_line_that_is_being_written(script, tmp_path, capsys):
    write_lines(tmp_path, (1, 2, 3, 4), '{"block": 5, "da')
    script.main(["full", "--out", str(tmp_path), "--table", "0-1"])
    assert "4 blocks" in capsys.readouterr().out
