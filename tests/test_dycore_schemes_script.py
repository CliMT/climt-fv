"""scripts/experiments/dycore_schemes.py: short runs of every case, the command line and the table."""

import functools
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")
pytestmark = [pytest.mark.jax, pytest.mark.filterwarnings("error:.*will go after one release")]    # no old names

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "dycore_schemes.py"
SCORES = {
    "wave": {"error_T", "error_u", "error_w"},
    "hill": {"wind"},
    "front": {"front", "coldest", "steepest"},
    "front100": {"front", "coldest", "steepest"},
    "bubble": {"warmest", "steepest", "water_below", "water_above", "energy_change"},
    "noise": {"wind_each_hour"},
}


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("dycore_schemes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.quick = functools.lru_cache(maxsize=None)(functools.partial(module.score, quick=True))
    return module


@pytest.mark.parametrize("case", SCORES)
def test_a_quick_run_scores_its_case(script, case):
    line = script.quick(case, "upwind3", None)
    assert (line["case"], line["scheme"], line["limiter"], line["quick"]) == (case, "upwind3", None, True)
    assert set(line["scores"]) == SCORES[case]
    assert all(np.all(np.isfinite(value)) for value in line["scores"].values())
    assert "failed" not in line and line["steps"] > 1 and line["dt"] > 0


def test_the_scheme_and_the_limiters_are_used(script, monkeypatch):
    """The quick bubble with a patch of moister air: in the uniform water of the case itself a limiter has nothing to
    do. Measured, smallest water less that around the patch: -1.0e-5 kg/kg without a limiter, -3e-17 with "monotone"
    on water, -4.5e-13 with the two names exchanged."""
    *settings, start, duration = script.CASES["bubble"]

    def patchy():
        config, planet, column, state = start()
        q = np.full(config.shape, script.HUMIDITY)
        q[4:9, :, 8:12] += 1e-4
        return config, planet, column, state._replace(water=(state.mass * q, state.water[1]))

    monkeypatch.setitem(script.CASES, "bubble", (*settings, patchy, duration))
    default, scheme, limited = (script.score("bubble", *options, quick=True)["scores"] for options in (
        ("upwind3", None), ("upwind5", None), ("upwind3", ("colella_sekora", "monotone"))))
    assert scheme["warmest"] != default["warmest"] and limited["warmest"] != default["warmest"]
    assert default["water_below"] < -1e-6
    assert limited["water_below"] > -1e-14


def test_a_run_that_fails_is_a_result(script, monkeypatch):
    def fail(*args, **kwargs):
        raise FloatingPointError("step 7: w is not finite")

    monkeypatch.setattr(script, "run", fail)
    line = script.score("hill", "centred4", None, quick=True)
    assert line["failed"] == "step 7: w is not finite" and "scores" not in line
    assert "step 7: w is not finite" in script.table([line])


def test_the_command_line_and_the_table(script, tmp_path, capsys):
    script.main(["--case", "hill", "--scheme", "upwind3", "--limiter", "colella_sekora,monotone", "--quick"])
    printed = capsys.readouterr().out
    line = json.loads(printed)
    assert line["limiter"] == ["colella_sekora", "monotone"]
    other = dict(line, limiter=None, scores={"wind": 0.25})
    for i, record in enumerate((line, other)):
        (tmp_path / f"{i}.jsonl").write_text(json.dumps(record) + "\n")
    script.main(["--table", str(tmp_path / "0.jsonl"), str(tmp_path / "1.jsonl")])
    table = capsys.readouterr().out
    assert "| scheme | limiter | wind |" in table
    assert "| upwind3 | none | 0.25 |" in table and "| upwind3 | colella_sekora, monotone |" in table


@pytest.mark.parametrize("arguments", (["--case", "hill"], ["--case", "cave", "--scheme", "upwind3"], []))
def test_what_is_missing_is_refused(script, arguments):
    with pytest.raises(SystemExit):
        script.main(arguments)


@pytest.mark.slow
def test_the_front_is_that_of_the_gate(script):
    """tests/test_dycore_gates.py pins the same number."""
    assert abs(script.score("front", "upwind3", None)["scores"]["front"] - 15479) < 20
