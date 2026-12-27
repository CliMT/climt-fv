"""scripts/sw_benchmark.py on a tiny basin."""

import importlib.util
import math
from pathlib import Path

import pytest

from climt_fv.shallow_water import SWParams

pytest.importorskip("jax")
pytestmark = pytest.mark.jax

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sw_benchmark.py"


def test_a_benchmark_of_a_few_steps():
    spec = importlib.util.spec_from_file_location("sw_benchmark", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    found = script.bench(SWParams(nx=8, ny=6), nbench=10)
    assert found["measured"] is None and found["nspin"] == math.ceil(found["t_cross_days"] * 86400 / found["dt"])
    assert found["rate"] > 0 and found["spin_wall"] == found["nspin"] / found["rate"]
