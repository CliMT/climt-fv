"""The benchmark of Bryan and Fritsch (2002) for moist air: a bubble that rises through cloud."""

import numpy as np
import pytest

from climt_fv.benard import box, cases
from climt_fv.dycore import tendency, thermo
from tests.cloud_physics import WITHOUT_RAIN, CloudParams


def params_of(params):
    return CloudParams(params.planet, params.e_ref)


def bubble(cells, **options):
    return cases.moist_bubble(WITHOUT_RAIN, params_of, cells, **options)


def test_the_state_is_the_published_one():
    config, params, column, state = bubble((50, 1, 100))
    air, planet = state.air, params.planet
    p, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], planet)
    dry = air.mass - sum(air.water)
    np.testing.assert_allclose(sum(air.water) / dry, .02, rtol=1e-12)
    assert air.water[1].min() > 0 and (air.water[2] == 0).all()
    np.testing.assert_allclose(p, p[:, :, :1] + 0 * p, rtol=1e-12)              # no pressure difference along a row
    np.testing.assert_allclose(np.diff(-air.z[:, 0, 0]), 200., rtol=2e-3)
    assert T[-1, 0, 0] == pytest.approx(289.85 - .5, abs=.2)                   # 289.8486 K at the ground, 100 m up here
    excess = cases.equivalent_temperature(air, params) - 320
    beside = np.hypot((np.arange(100) - 49.5) * 200., .5 * (air.z[1:] + air.z[:-1]) - 2000.) >= 2000.
    assert abs(excess[beside]).max() < 1e-9 and 3. < excess.max() < 5.
    # saturated, so nothing condenses; at rest outside the bubble
    after = box.run(state, config, params, column, 1., 0).state.air
    assert abs(after.water[0] - air.water[0]).max() < 1e-12 * air.mass.max()
    rates, _ = tendency(air, config.dycore, planet, column)
    assert abs(rates.w[:, :, 0]).max() < 1e-10 and rates.w.max() == pytest.approx(2 / 300 * planet.g0, rel=.02)


@pytest.mark.slow
@pytest.mark.gate
def test_moist_bubble():
    """The bars were set before the first run (docs/superpowers/plans/2026-12-26-cloud-water.md, task 4)."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    config, params, column, state = bubble((100, 1, 200))
    limit = float(box.max_stable_dt(state, config, params, column, safety=.6))
    n = int(np.ceil(1000. / limit))
    end = box.run(jax.tree_util.tree_map(jax.numpy.asarray, state), config, params, column, 1000. / n, n).state
    end = jax.tree_util.tree_map(np.asarray, end)
    air = end.air
    excess = cases.equivalent_temperature(air, params) - 320
    middle = .5 * (air.z[1:] + air.z[:-1])
    top = middle[excess > .5].max()
    gaps = box.budget(state, end, config, params, column, 1000.)
    print(f"dt {1000. / n:.3f} s: w {air.w.min():.3f} to {air.w.max():.3f} m/s, excess {excess.min():.3f} to "
          f"{excess.max():.3f} K, top {top:.0f} m, budgets {gaps}")
    want = cases.REFERENCES["moist_bubble"].value
    assert air.w.max() == pytest.approx(want["w"][1], rel=.05)
    assert air.w.min() == pytest.approx(want["w"][0], rel=.10)
    assert excess.max() == pytest.approx(want["excess"][1], rel=.10)
    assert excess.min() > -.6
    assert top == pytest.approx(want["top"], abs=200.)
    assert abs(gaps["mass"]) < 1e-8 and abs(gaps["water"]) < 1e-8
