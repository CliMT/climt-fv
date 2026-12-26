"""Several condensates in the dycore: they are the same liquid, so only their sum may count for the air."""

import numpy as np
import pytest

from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, step, tendency, totals
from climt_fv.dycore import sources as S
from climt_fv.dycore import sphere
from climt_fv.dycore.energy import slopes
from climt_fv.dycore.thermo import per_water
from tests.dycore_helpers import held_source, rough_state
from tests.dycore_sphere_helpers import random_state

PLANET = Planet.earth()
LATTICES = [((6, 5, 7), "squares"), ((6, 6, 6), "hexagons"), ((6, 1, 8), "squares")]
HOW = [dict(hydrostatic=True), dict(), dict(n_acoustic=4)]
SPLITS = [(.3, .7), (1., 0.), (.2, .5, .3)]


def split(water, shares):
    """The condensate of (vapour, condensate) in several parts."""
    return (water[0], *(share * water[1] for share in shares))


def alike(got, want, rtol=1e-13):
    """The same air; the waters after the vapour count by their sum. The error is relative to the largest value."""
    for name in ("mass", "entropy", "z", "w"):
        a, b = getattr(got, name), getattr(want, name)
        assert abs(a - b).max() <= rtol * max(abs(b).max(), 1e-300), name
    for a, b in zip(got.wind, want.wind, strict=True):
        assert abs(a - b).max() <= rtol * abs(b).max()
    for a, b in ((got.water[0], want.water[0]), (sum(got.water[1:]), want.water[1])):
        assert abs(a - b).max() <= rtol * abs(want.water[0]).max()


def test_per_water():
    assert [per_water("v", "c", (0.,) * n) for n in (0, 1, 2, 4)] == [
        (), ("v",), ("v", "c"), ("v", "c", "c", "c")]


@pytest.mark.parametrize("shares", SPLITS, ids=str)
@pytest.mark.parametrize("how", HOW, ids=str)
@pytest.mark.parametrize("shape, lattice", LATTICES)
def test_the_air_does_not_see_how_condensate_is_split(shape, lattice, how, shares):
    config = DycoreConfig(shape, 2e3, lattice=lattice, **how)
    state, column = rough_state(config, PLANET, 2, hills=200.)
    parts = state._replace(water=split(state.water, shares))
    source = held_source(state)
    of_parts = source._replace(water=split(source.water, shares))
    dt = .5 * max_stable_dt(state, config, PLANET, column=column)
    assert max_stable_dt(parts, config, PLANET, column=column) == pytest.approx(2 * dt, rel=1e-13)
    alike(step(parts, config, PLANET, column, dt, of_parts)[0], step(state, config, PLANET, column, dt, source)[0])
    alike(tendency(parts, config, PLANET, column, of_parts)[0], tendency(state, config, PLANET, column, source)[0],
          rtol=1e-11)
    got, want = (totals(s, config, PLANET, column) for s in (parts, state))
    assert got.energy == pytest.approx(want.energy, rel=1e-14) and sum(got.water) == pytest.approx(sum(want.water))
    assert len(got.water) == 1 + len(shares)


@pytest.mark.parametrize("shares", SPLITS, ids=str)
def test_nor_does_the_air_on_the_sphere(shares):
    config, state, column = random_state(water=2, limiter=None)
    parts = state._replace(water=split(state.water, shares))
    got, want = (sphere.step(s, config, PLANET, column, 20.)[0] for s in (parts, state))
    for name in ("mass", "angular_momentum", "v", "entropy"):
        a, b = getattr(got, name), getattr(want, name)
        assert abs(a - b).max() <= 1e-13 * abs(b).max(), name
    assert abs(sum(got.water[1:]) - want.water[1]).max() <= 1e-13 * want.water[1].max()
    a, b = (sphere.totals(s, config, PLANET, column) for s in (parts, state))
    assert a.rest == pytest.approx(b.rest, rel=1e-14) and len(a.water) == 1 + len(shares)


def three_waters(**how):
    config = DycoreConfig((6, 5, 7), 2e3, **how)
    state, column = rough_state(config, PLANET, 2)
    return config, state._replace(water=split(state.water, (.3, .7))), column


def test_which_condensate_is_never_guessed():
    config, state, _ = three_waters()
    flux = np.ones((7, 5, 7))
    with pytest.raises(ValueError, match="2 condensates.*into="):
        S.condensation(1e-5, state)
    with pytest.raises(ValueError, match="2 condensates.*which="):
        S.falling(flux, state, config, PLANET)
    for wrong in (0, 3, -1):
        with pytest.raises(ValueError, match="must be 1 to 2"):
            S.condensation(1e-5, state, into=wrong)
        with pytest.raises(ValueError, match="must be 1 to 2"):
            S.falling(flux, state, config, PLANET, which=wrong)


def test_only_the_chosen_condensate_forms_or_falls():
    config, state, _ = three_waters()
    one = state._replace(water=(state.water[0], sum(state.water[1:])))
    rate = np.random.default_rng(3).uniform(0, 1e-4, config.shape)
    formed, whole = S.condensation(rate, state, into=2), S.condensation(rate, one)
    assert (formed.water[1] == 0).all()
    np.testing.assert_array_equal([formed.water[0], formed.water[2]], whole.water)
    flux = np.concatenate([0 * rate[:1], rate])
    (fell, ground), (want, ground_of_one) = S.falling(flux, state, config, PLANET, which=2), S.falling(
        flux, one, config, PLANET)
    assert (fell.water[0] == 0).all() and (fell.water[1] == 0).all()
    np.testing.assert_array_equal(fell.water[2], want.water[1])
    np.testing.assert_allclose(fell.energy, want.energy, rtol=1e-12)
    np.testing.assert_allclose(ground.energy, ground_of_one.energy, rtol=1e-12)


def test_conversion_moves_water_and_nothing_else():
    config, state, column = three_waters()
    rate = np.random.default_rng(3).uniform(0, 1e-4, config.shape)
    source = S.conversion(rate, state, 1, 2)
    np.testing.assert_array_equal(source.water, (0 * rate, -rate, rate))
    rates = S.source_rates(source, state, slopes(state, config, PLANET, column), config)
    warming = rates.entropy * slopes(state, config, PLANET, column).entropy        # W/m2
    assert abs(warming).max() <= 1e-14 * PLANET.latent_ref * rate.max()
    for a, b in zip(S.conversion(rate, state, 0, 2), S.condensation(rate, state, into=2), strict=True):
        np.testing.assert_array_equal(a, b)
    for out_of, into in ((1, 1), (3, 1), (0, -1)):
        with pytest.raises(ValueError, match="two different waters"):
            S.conversion(rate, state, out_of, into)
