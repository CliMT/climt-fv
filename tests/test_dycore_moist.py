"""Saturation and the pseudoadiabat, from dry air to steam."""

from pathlib import Path

import numpy as np
import pytest

from climt_fv.benard import physics
from climt_fv.dycore import Planet, moist, thermo

PLANET = Planet.earth()
E_REF = 3533.       # Pa at 300 K
GOLDEN = Path(__file__).parent / "golden" / "saturation_pressure.npz"


@pytest.mark.parametrize("kind", ["full", "dilute"])
def test_box_keeps_its_saturation_pressure(kind):
    """The box calls this function, and gets what its own gave (the file holds that, from climt-fv ac8393c)."""
    others = dict.fromkeys(("exchange", "tau", "t_rad", "tau_rad", "slab_heat", "t_ground"), np.nan)
    params = physics.BoxParams(planet=PLANET, e_ref=E_REF, **others)
    planet = PLANET if kind == "full" else PLANET._replace(cp_cond=PLANET.cp_vap)
    T = np.linspace(180., 420., 9001)
    np.testing.assert_array_equal(physics.saturation_pressure(T, kind, params),
                                  moist.saturation_pressure(T, E_REF, planet))
    with np.load(GOLDEN) as old:
        np.testing.assert_allclose(moist.saturation_pressure(old["T"], E_REF, planet), old[kind], rtol=1e-13)


def test_vapour_share():
    np.testing.assert_allclose(moist.vapour_share(np.array([0., 1.]), PLANET), [0., 1.], rtol=0, atol=0)
    x, molar = .3, 1 / np.array([PLANET.r_vap, PLANET.r_dry])
    assert moist.vapour_share(x, PLANET) == pytest.approx(x * molar[0] / (x * molar[0] + (1 - x) * molar[1]), rel=1e-15)


@pytest.mark.parametrize("T", [220., 280., 340.])
def test_pseudoadiabat_limits(T):
    """That of dry air without vapour; in steam the saturation curve, d ln T / d ln e_s = R_v T / L."""
    assert moist.pseudoadiabat(T, 1e5, 1e-20, PLANET) == pytest.approx(PLANET.r_dry / PLANET.cp_dry, rel=1e-12)
    steam = moist.pseudoadiabat(T, moist.saturation_pressure(T, E_REF, PLANET), E_REF, PLANET)
    assert steam == pytest.approx(PLANET.r_vap * T / thermo.latent_heat(T, PLANET), rel=1e-9)


@pytest.mark.parametrize("T, share", [(250., .001), (290., .02), (300., .5), (330., .99)])
def test_pseudoadiabat_keeps_entropy(T, share):
    """Per kg of dry air, with r of vapour, the entropy of what stays in the air changes only by that of the vapour that
    turns into condensate and leaves: ds_dry + r ds_vapour + (L/T) dr = 0. ``share`` is e_s/p."""
    p, step = moist.saturation_pressure(T, E_REF, PLANET) / share, 1e-4
    slope = moist.pseudoadiabat(T, p, E_REF, PLANET)

    def entropies(way):
        warm, pressure = T * np.exp(way * slope * step), p * np.exp(way * step)
        e_s = moist.saturation_pressure(warm, E_REF, PLANET)
        ratio = e_s / (pressure - e_s) * PLANET.r_dry / PLANET.r_vap
        return np.array([PLANET.cp_dry * np.log(warm) - PLANET.r_dry * np.log(pressure - e_s),
                         PLANET.cp_vap * np.log(warm) - PLANET.r_vap * np.log(e_s), ratio])

    ratio = entropies(0)[2]
    terms = (entropies(1) - entropies(-1)) * [1., ratio, thermo.latent_heat(T, PLANET) / T]
    assert abs(terms.sum()) < 1e-6 * abs(terms).max()
