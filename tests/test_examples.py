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


@pytest.mark.parametrize("alpha", (0., np.pi))
def test_solid_body_rotation_along_the_equator(alpha):
    """No wind crosses a circle of latitude, so the step cannot come from the meridional Courant number."""
    out = _load("solid_body_rotation").main(L=16, days=1.0, alpha=alpha)
    assert 0. <= out["min"] and .7 < out["max"] < .95 and abs(out["mass_drift"]) < 1e-12, out


def test_density_current_runs_coarse_and_conserves_mass():
    out = _load("density_current").main(spacing=800., duration=450.)
    assert 0 < out["front"] < 25600, out
    assert -15 < out["lowest_theta"] < -1, out
    assert abs(out["mass_drift"]) < 1e-12, out


@pytest.mark.slow  # XLA compiles the explicit and the split step
def test_density_current_with_sub_steps_takes_fewer_steps_to_the_same_front(monkeypatch):
    example, taken = _load("density_current"), []
    run = example.run

    def counted(state, config, planet, column, dt, nsteps, **kwargs):
        taken.append((config.n_acoustic, nsteps))
        return run(state, config, planet, column, dt, nsteps, **kwargs)

    monkeypatch.setattr(example, "run", counted)
    explicit, split = (example.main(spacing=800., duration=450., substeps=n) for n in (None, 4))
    (none, many), (four, few) = taken
    assert (none, four) == (None, 4) and few < many / 3
    assert abs(split["front"] - explicit["front"]) < 80., (explicit, split)      # a tenth of a cell
    assert abs(split["mass_drift"]) < 1e-12, split
