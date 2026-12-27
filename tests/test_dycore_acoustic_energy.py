"""The energy of a run with acoustic sub-steps in which a cloud forms (CliMT/climt-fv#125)."""

import numpy as np
import pytest

from climt_fv.benard import box
from climt_fv.benard.cases import _balanced_air, _pressure
from climt_fv.benard.physics import BoxParams, saturation_pressure, slab_at
from climt_fv.dycore import DycoreConfig, Planet
from tests.cloud_physics import WITHOUT_RAIN, CloudParams


def bubble(n, spacing, **choices):
    """(config, params, column, state): a slice of ``n`` x ``n`` cells of ``spacing`` m at rest, 299 K at the ground and
    7.5 K/km colder above, of 80 % humidity. A bubble of 1500 m around a point 2 km up is saturated and up to 2 K
    warmer. Nothing crosses the ground."""
    planet, e_ref = Planet.earth(), 3533.
    params = BoxParams(planet, e_ref, exchange=0., tau=np.inf, t_rad=0., tau_rad=np.inf, slab_heat=1., t_ground=299.,
                       cloud=CloudParams(planet, e_ref))
    grid = DycoreConfig((n, 1, n), spacing, limiter=(None, "monotone"), n_acoustic=4, **choices)
    config = box.BoxConfig(grid, kind="cloudy", surface="fixed", cloud=WITHOUT_RAIN)
    z, fine = np.linspace(n * spacing, 0., n + 1), np.linspace(0., n * spacing, 2001)
    around = 299. - 7.5e-3 * fine
    p = np.interp(z, fine, _pressure(fine, around, .8 * saturation_pressure(around, "cloudy", params), planet))
    middle = .5 * (z[1:] + z[:-1])
    x = (np.arange(n) + .5 - .5 * n) * spacing
    r = np.minimum(np.hypot(x[None], middle[:, None] - 2000.) / 1500., 1.)[:, None]
    T = 299. - 7.5e-3 * middle[:, None, None] + 2. * np.cos(.5 * np.pi * r)**2
    vapour = np.where(r < 1, 1., .8) * saturation_pressure(T, "cloudy", params)
    air, column = _balanced_air(p, T, vapour, config, planet)
    slab = slab_at(np.full((1, n), 299.), np.zeros((1, n)), "cloudy", params)
    return config, params, column, box.BoxState(air, slab, box.zero_ledger(config))


@pytest.mark.slow
@pytest.mark.parametrize("n, spacing, minutes, dt", ((20, 400., 6, 1.5), (40, 200., 8, 60 / 78)))
@pytest.mark.parametrize("damping, most", ((0., .1), (.05, .2)))
def test_a_cloud_that_forms_brings_no_energy(n, spacing, minutes, dt, damping, most):
    """Condensation keeps the energy but makes the work of the pressure jump. Sub-steps that push the winds with the old
    pressure alone gain 0.39 and 1.06 W/m2 here; explicit steps lose 0.02 at 400 m. The
    default damping of sound takes 0.17 and 0.15 W/m2 out."""
    config, params, column, state = bubble(n, spacing, sound_damping=damping)
    end = box.run(state, config, params, column, dt, round(60 * minutes / dt)).state
    gap = box.budget(state, end, config, params, column, 60. * minutes)["energy"]
    print(f"{spacing:.0f} m: energy {gap:+.3f} W/m2, largest w {end.air.w.max():.1f} m/s")
    assert end.air.water[1].sum(axis=0).mean() > 1. and end.air.w.max() > 20.
    assert abs(gap) < most
