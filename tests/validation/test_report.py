import json
from dataclasses import asdict

import pytest

from validation.reference import load_bars
from validation.report import build_report, main, summary


def _records():
    bars = [b for b in load_bars() if b.test == "1a" and b.cn == 1.2]
    return [{"bar": asdict(b), "ours": b.value * (0.5 if i else 2.0), "verdict": "pass" if i else "fail",
             "cmax": {"x": 2.0, "y": 0.8}, "steps": 1, "wall_s": 1.0} for i, b in enumerate(bars)]


def test_counts_and_missing_runs():
    records = _records()
    assert summary(records)["1a"] == {"pass": len(records) - 1, "fail": 1}
    text = build_report(records)
    assert f"| **all** | {len(records) - 1} | 1 | 0 |" in text
    assert "- 1f at 1.5°, CN 0.2" in text and "- 1a at 0.125°, CN 1.2" not in text
    assert "- 3 at 1.25°\n" in text and "- 2b at 0.5°\n" in text


def test_the_days_of_the_chemistry_test_are_kept_apart():
    bars = load_bars(suite="3")
    records = [{"bar": asdict(b), "ours": 0.0, "verdict": "pass", "cmax": {"x": 1.0, "y": 0.4}} for b in bars]
    assert summary(records)["3"] == {"pass": 8}
    assert "| linf | 12 d | 1.25 | – | 0 |" in build_report(records)


def test_a_run_in_three_dimensions_shows_its_vertical_courant_number():
    record = {"bar": asdict(load_bars(suite="2")[0]), "ours": 0.0, "verdict": "pass",
              "cmax": {"x": 1.0, "y": 0.4, "z": 0.75}, "steps": 1, "wall_s": 1.0}
    assert "| 1.00, 0.40, 0.75 |" in build_report([record]) and "| 2.00, 0.80 |" in build_report(_records())


def test_a_repeated_run_replaces_the_earlier_one():
    records = _records()
    again = dict(records[0], ours=0.0, verdict="pass")
    assert summary(records + [again])["1a"] == {"pass": len(records)}


def test_report_and_figures_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    (tmp_path / "abc.json").write_text(json.dumps(_records()))
    assert main([tmp_path / "abc.json"]).read_text().count("![") == 1
    assert (tmp_path / "abc-convergence.png").stat().st_size > 1000


def test_settings_are_never_mixed(tmp_path):
    """A results file holds every run of a commit, whatever its limiter. Records without the two names are older ones,
    all of the default setting."""
    old = _records()
    new = [dict(r, ours=1e-9, verdict="pass", scheme="centred4", limiter="colella_sekora") for r in old]
    sixth = [dict(old[0], verdict="fail", scheme="centred6", limiter="colella_sekora")]
    named = [dict(r, scheme="centred4", limiter="monotone") for r in old]
    text = build_report(old)
    assert build_report(old + new + sixth) == build_report(new + named) == text
    assert "Ours: `centred4` with the monotone limiter," in text
    other = build_report(old + new + sixth, limiter="colella_sekora")
    assert f"| **all** | {len(old)} | 0 | 0 |" in other and "`centred4` with the limiter `colella_sekora`," in other
    assert "| **all** | 0 | 1 | 0 |" in build_report(old + new + sixth, scheme="centred6", limiter="colella_sekora")
    with pytest.raises(ValueError, match="no result.*centred6.*monotone"):
        build_report(old + new + sixth, scheme="centred6")


def test_the_report_of_another_setting_has_its_own_files(tmp_path):
    pytest.importorskip("matplotlib")
    old = _records()
    new = [dict(r, ours=1e-9, verdict="pass", scheme="centred4", limiter="colella_sekora") for r in old]
    (tmp_path / "abc.json").write_text(json.dumps(old + new))
    default = main([str(tmp_path / "abc.json")])
    other = main([str(tmp_path / "abc.json"), "--limiter", "colella_sekora"])
    assert default.name == "abc.md" and other.name == "abc-colella_sekora-centred4.md"
    assert "![abc-convergence](abc-convergence.png)" in default.read_text()
    assert "![abc-colella_sekora-centred4-convergence]" in other.read_text()
    assert (tmp_path / "abc-colella_sekora-centred4-convergence.png").exists()
