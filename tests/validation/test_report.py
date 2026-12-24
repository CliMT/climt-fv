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


def test_a_repeated_run_replaces_the_earlier_one():
    records = _records()
    again = dict(records[0], ours=0.0, verdict="pass")
    assert summary(records + [again])["1a"] == {"pass": len(records)}


def test_report_and_figures_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    (tmp_path / "abc.json").write_text(json.dumps(_records()))
    assert main([tmp_path / "abc.json"]).read_text().count("![") == 1
    assert (tmp_path / "abc-convergence.png").stat().st_size > 1000
