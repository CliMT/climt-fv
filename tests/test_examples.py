"""Task 14: the examples run for a day of their 12-day flow and conserve mass."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", ["solid_body_rotation", "deformational_flow"])
def test_example_runs_and_conserves_mass(name):
    out = _load(name).main(L=16, days=1.0)
    for key in ("min", "max", "mass_drift"):
        assert np.isfinite(out[key]), (key, out)
    assert np.isnan(out["l2"])  # one day is not a whole number of 12-day periods
    assert abs(out["mass_drift"]) < 1e-12, out


def test_density_current_runs_coarse_and_conserves_mass():
    out = _load("density_current").main(spacing=800., duration=450.)
    assert 0 < out["front"] < 25600, out
    assert -15 < out["lowest_theta"] < -1, out
    assert abs(out["mass_drift"]) < 1e-12, out
