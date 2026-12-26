"""The box with cloud that stays in the air: vapour, cloud and rain, with cloud physics from outside."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import box, cases, entropy
from climt_fv.benard.physics import (Cloud, _fall_rate, _no_more_than_there_is, in_air, saturated,
                                     saturation_pressure)
from climt_fv.dycore import Planet, balanced_heights, thermo, totals
from tests.benard_box_helpers import PARAMS, start
from tests.cloud_physics import CLOUD, WITHOUT_RAIN, CloudParams, condense, no_rain, rates

PLANET = PARAMS.planet
STRONG = PARAMS._replace(exchange=.05, tau_rad=86400., cloud=CloudParams())
BOTH = pytest.mark.parametrize("hydrostatic", (False, True))


def cloudy(cloud=CLOUD, *, share=.5, with_entropy=False, **options):
    """(config, column, BoxState): as ``start`` for "full" air, ``share`` of whose rain is cloud. The same air."""
    options = {"humidity": .95, "rain": 4e-3, "wind": 3.} | options
    config, column, state = start("full", params=STRONG, **options)
    vapour, rain = state.air.water
    air = state.air._replace(water=(vapour, share * rain, (1 - share) * rain))
    config = replace(config, kind="cloudy", cloud=cloud, entropy=with_entropy)
    return config, column, box.BoxState(air, state.slab, box.zero_ledger(config))


def humidity(air, params=PARAMS):
    p, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], PLANET)
    R = thermo.mixture(air.mass, air.water, PLANET)[0]
    return air.water[0] / air.mass * PLANET.r_vap / R * p / saturation_pressure(T, "cloudy", params)


def test_cloudy_air_needs_both_functions():
    config, _, _ = cloudy()
    assert hash(config) == hash(replace(config))
    for cloud in (None, Cloud(None, rates), Cloud(condense, None)):
        with pytest.raises(ValueError, match='kind="cloudy" needs cloud.*condense.*rates'):
            replace(config, cloud=cloud)


@BOTH
def test_wherever_there_is_cloud_the_air_is_saturated(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, humidity=.85)
    assert abs(humidity(state.air) - 1).max() > .04
    result = box.run(state, config, STRONG, column, .5, 20, save_every=5)
    for air in (box.run(state, config, STRONG, column, .5, 0).state.air, result.state.air):
        H, cloud = humidity(air), air.water[1] > 0
        assert .05 < cloud.mean() < .95
        np.testing.assert_allclose(H[cloud], 1., rtol=1e-12)
        assert H[~cloud].max() <= 1 + 1e-12
    rain = result.state.air.water[2]
    assert rain.max() > 0 and rain.min() > -1e-3 * rain.max()          # without a limiter


def test_the_cloud_physics_follows_the_box_when_a_constant_changes():
    """It has no copy of the saturation pressure that would stay behind."""
    config, column, state = cloudy()
    other = STRONG._replace(e_ref=.9 * STRONG.e_ref)
    air = box.run(state, config, other, column, .5, 2).state.air
    cloud = air.water[1] > 0
    assert cloud.mean() > .05
    np.testing.assert_allclose(humidity(air, other)[cloud], 1., rtol=1e-12)


def odd_rates(vapour, cloud, rain, T, p, density, params):
    """No physics at all: smooth nonsense of the right size."""
    return cloud * 1e-2 * (1 + np.sin(T)), rain * 1e-2 * np.cos(T)**2, 6 + 4 * np.sin(p / 3e3)


def odd_condensation(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params):
    share = np.sin(20 * T)
    return np.where(share > 0, 1e-2 * share * vapour, .5 * share * np.maximum(cloud, 0))


@pytest.mark.parametrize("cloud", (CLOUD, Cloud(condense, odd_rates)), ids=("physics", "nonsense"))
@BOTH
def test_budgets_over_a_run(hydrostatic, cloud):
    """Mass and water to round-off. Energy misses by two errors of the step: the dycore's own, which falls eightfold
    when the step is halved, and that of what is held over it, taken alone here, as the difference from a run in which
    nothing is held. With nonsense it halves. With physics it is next to nothing, and in steps this long still mixed
    with parts that fall faster, so its size is tested; the heat that the rain takes along would be 3 W/m2."""
    config, column, state = cloudy(cloud, hydrostatic=hydrostatic)
    alone = replace(config, cloud=WITHOUT_RAIN), STRONG._replace(exchange=0., tau_rad=np.inf)
    gaps = []
    for n in (100, 200):
        after = box.run(state, config, STRONG, column, 25. / n, n).state
        gap = box.budget(state, after, config, STRONG, column, 25.)
        assert abs(gap["mass"]) < 1e-9 and abs(gap["water"]) < 1e-10
        still = box.run(state, alone[0], alone[1], column, 25. / n, n).state
        gaps.append(gap["energy"] - box.budget(state, still, *alone, column, 25.)["energy"])
    assert after.ledger.rain > 1e-3
    if cloud is CLOUD:
        assert max(map(abs, gaps)) < .02
    else:
        assert abs(gaps[1]) < .55 * abs(gaps[0])


@BOTH
def test_no_budget_notices_what_condenses(hydrostatic):
    """The step's error in the energy with nonsense condensing after it is that without."""
    config, column, state = cloudy(Cloud(odd_condensation, odd_rates), hydrostatic=hydrostatic)
    none = replace(config, cloud=Cloud(lambda mass, *_: 0 * mass, odd_rates))
    (got, want), (moist, still) = zip(*((box.budget(state, end, c, STRONG, column, .5), end) for c, end in (
        (c, box.step(state, c, STRONG, column, .5)) for c in (config, none))))
    assert abs(moist.air.water[1] - still.air.water[1]).max() > 1e-2
    assert abs(got["mass"]) < 1e-9 and abs(got["water"]) < 1e-10
    assert abs(got["energy"] - want["energy"]) < 1e-12 * totals(state.air, config.dycore, PLANET, column).energy / .5


@BOTH
def test_the_entropy_budget(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, with_entropy=True)
    gaps = []
    for n in (50, 100, 200):
        after = box.run(state, config, STRONG, column, 25. / n, n).state
        gaps.append(abs(box.budget(state, after, config, STRONG, column, 25.)["entropy"]))
        made = after.ledger.entropy.production["condensation"]
        assert made > 0 and after.ledger.entropy.exchange["condensation"] == 0
    assert gaps[1] < .65 * gaps[0] and gaps[2] < .6 * gaps[1]       # an error of the first order
    assert gaps[2] < .05 * made / 25.                               # the budget would show it missing


def test_every_condensation_makes_entropy():
    config, column, state = cloudy(with_entropy=True)
    made = [0.]
    for _ in range(20):
        state = box.step(state, config, STRONG, column, .5)
        made.append(state.ledger.entropy.production["condensation"])
    assert np.diff(made).min() > -1e-12


def test_cloud_that_turns_into_rain_makes_no_entropy():
    config, column, state = cloudy(with_entropy=True)
    terms = entropy.terms(state, config, STRONG, column, .5)
    assert abs(terms.production["cloud to rain"]) < 1e-12 * abs(terms.production["rain evaporating"])
    assert set(terms.production) == set(state.ledger.entropy.production)
    out, _ = in_air(state.air, "cloudy", config.dycore, STRONG, CLOUD, .5)
    turned = out["cloud to rain"]
    assert turned.water[2].max() > 1e-5 and (turned.water[0] == 0).all()
    np.testing.assert_array_equal(turned.water[1], -turned.water[2])


def test_cloud_alone_neither_falls_nor_limits_the_step():
    config, column, state = cloudy(WITHOUT_RAIN, share=1.)
    assert _fall_rate(state.air, "cloudy", CLOUD, STRONG) == 0
    after = box.run(state, config, STRONG, column, .5, 40).state
    assert (after.air.water[2] == 0).all() and after.ledger.rain == 0 and after.air.water[1].max() > 1e-3
    # and no tau: a step far longer than it is refused for sound alone
    with pytest.raises(ValueError) as refusal:
        box.run(state, config, STRONG._replace(tau=1e-3), column, 1e3, 1)
    assert "sound" in str(refusal.value) and "tau" not in str(refusal.value)


def test_rain_evaporates_bit_by_bit_on_its_way():
    """Rain from the third layer through dry air at rest: less of it passes each layer below, and what is missing is
    vapour there."""
    config, column, state = cloudy(shape=(12, 2, 2), wind=0., noise=0., humidity=.7, rain=0.)
    air = state.air
    rain = 0 * air.mass
    rain[2] = 3e-3 * air.mass[2]
    p, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], PLANET)
    water = air.water[0], 0 * rain, rain
    air = air._replace(water=water, entropy=air.mass * thermo.sigma(T, p, air.mass, water, PLANET))
    air = air._replace(z=balanced_heights(air.mass, air.entropy, air.water, air.z[-1], PLANET, column))
    passed, vapour = np.zeros(13), np.zeros(12)
    dt, flow = 5., air.water[2]
    for _ in range(600):        # the fall alone, without the dycore
        now = air._replace(water=(air.water[0], 0 * rain, flow))
        out, fallen = in_air(now, "cloudy", config.dycore, STRONG, CLOUD, dt)
        falls, back = out["falling rain"].water[2], out["rain evaporating"].water
        passed[1:] += dt * -np.cumsum(falls, axis=0)[:, 0, 0]
        np.testing.assert_allclose(-falls.sum(axis=0), fallen.mass, atol=1e-18)
        np.testing.assert_array_equal(back[0], -back[2])
        vapour += dt * back[0][:, 0, 0]
        flow = flow + dt * (falls + back[2])
        assert flow.min() >= -1e-18
    below = passed[3:]
    assert (np.diff(below) < 0).all() and 0 < below[-1] < .9 * below[0]
    left = flow[:, 0, 0]
    np.testing.assert_allclose(-np.diff(passed)[3:], vapour[3:] + left[3:], rtol=1e-10)


def test_physics_cannot_take_more_than_there_is():
    def greedy(vapour, cloud, rain, T, p, density, params):
        return 1e3 * abs(cloud) + 1., 1e3 * abs(rain) + 1., 1e4 + 0 * rain

    config, column, state = cloudy(Cloud(lambda mass, *_: 1e3 * mass, greedy), wind=0., noise=0.)
    air, dt = state.air, .5
    below = np.random.default_rng(0).random(air.mass.shape) < .2
    air = air._replace(water=(air.water[0], np.where(below, -1e-9, air.water[1]), np.where(below, -1e-9, air.water[2])))
    out, _ = in_air(air, "cloudy", config.dycore, STRONG, config.cloud, dt)
    cloud = air.water[1] + dt * out["cloud to rain"].water[1]
    taken = out["rain evaporating"].water[2] + np.minimum(out["falling rain"].water[2], 0)
    assert (cloud[below] == -1e-9).all() and abs(cloud[~below]).max() < 1e-14
    assert (out["cloud to rain"].water[1][below] == 0).all()
    assert (out["rain evaporating"].water[2][below] == 0).all() and (taken <= 0).all()
    # all rain leaves its layer, the share asked for either way
    leaves = np.cumsum(-out["falling rain"].water[2], axis=0) - out["rain evaporating"].water[2]
    assert (dt * leaves[0] <= np.maximum(air.water[2][0], 0) * (1 + 1e-14)).all()
    # more than all vapour cannot condense
    after = box.step(state, config, STRONG, column, 1e-3).air
    assert abs(after.water[0]).max() < 1e-12 * after.mass.max() and np.isfinite(after.entropy).all()


def test_two_losses_are_cut_in_the_same_proportion():
    losses = np.array([1., 6., 0., 1.]), np.array([2., 3., 0., 0.])
    one, other = _no_more_than_there_is(*losses, np.array([4., 3., 0., 0.]))
    np.testing.assert_allclose(one, [1., 2., 0., 0.], rtol=1e-15)
    np.testing.assert_allclose(other, [2., 1., 0., 0.], rtol=1e-15)


@BOTH
def test_condense_sees_each_thing_under_its_name(hydrostatic):
    config, column, state = cloudy(hydrostatic=hydrostatic, share=.8)
    air, seen = state.air, {}

    def spy(*args):
        names = "mass", "vapour", "cloud", "rain", "T", "p", "depth", "hydrostatic", "params"
        seen.update(zip(names, args, strict=True))
        return 0 * args[0]

    saturated(air, "cloudy", Cloud(spy, no_rain), config.dycore, STRONG, column)
    depth = air.z[:-1] - air.z[1:]
    p, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, depth, PLANET)
    for name, want in zip(("mass", "vapour", "cloud", "rain", "depth"), (air.mass, *air.water, depth), strict=True):
        np.testing.assert_array_equal(seen[name], want)
    np.testing.assert_allclose(seen["T"], T, rtol=1e-14)
    np.testing.assert_allclose(seen["p"], p, rtol=1e-14)
    assert seen["hydrostatic"] is hydrostatic and seen["params"] is STRONG


def test_full_air_gives_no_more_rain_than_there_is():
    """Its evaporation, that is. The limit on dt keeps the fall within a layer, and dt has to be known."""
    def rates_of(evaporating, speed):
        return Cloud(None, lambda v, c, r, T, p, density, params: (0 * r, evaporating * r, speed + 0 * r))

    config, _, state = cloudy()
    air, dt = state.air._replace(water=(state.air.water[0], state.air.water[2])), .5
    assert air.water[1].max() > 0
    there = np.maximum(air.water[1], 0.)
    out, _ = in_air(air, "full", config.dycore, STRONG, rates_of(1e3, 0.), dt)
    np.testing.assert_allclose(-dt * out["rain evaporating"].water[1], there, rtol=1e-12, atol=1e-300)
    free, _ = in_air(air, "full", config.dycore, STRONG, rates_of(1e3, 0.))
    np.testing.assert_allclose(-free["rain evaporating"].water[1], 1e3 * there, rtol=1e-12, atol=1e-300)
    out, fallen = in_air(air, "full", config.dycore, STRONG, rates_of(-1., -1.), dt)
    assert all((abs(w) == 0).all() for name in ("rain evaporating", "falling rain") for w in out[name].water)
    assert (fallen.mass == 0).all()


def test_negative_rates_count_as_none():
    config, _, state = cloudy(Cloud(condense, lambda v, c, r, T, p, density, params: (-c, -r, -1. + 0 * r)))
    out, fallen = in_air(state.air, "cloudy", config.dycore, STRONG, config.cloud, .5)
    for name in ("cloud to rain", "rain evaporating", "falling rain"):
        assert all((abs(w) == 0).all() for w in out[name].water)
    assert (fallen.mass == 0).all()


@pytest.mark.parametrize("which", ("condense", "rates"))
def test_physics_that_returns_nan_stops_the_run(which):
    nan = {"condense": Cloud(lambda mass, *_: np.nan * mass, no_rain),
           "rates": Cloud(condense, lambda v, c, *_: (np.nan * c, 0 * c, 0 * c))}[which]
    config, column, state = cloudy(nan)
    with pytest.raises(FloatingPointError, match={"condense": "step 0.*cloud.condense", "rates": "step 2"}[which]):
        box.run(state, config, STRONG, column, .5, 4, check_every=2)
    if which == "condense":         # a state that was not finite before is not blamed on it
        broken = state._replace(air=state.air._replace(entropy=np.nan * state.air.entropy))
        with pytest.raises(FloatingPointError, match="the initial state has a field"):
            box.run(broken, config, STRONG, column, .5, 4)


def test_run_is_its_steps():
    config, column, state = cloudy(with_entropy=True)
    whole = box.run(state, config, STRONG, column, .5, 6).state
    half = box.run(box.run(state, config, STRONG, column, .5, 3).state, config, STRONG, column, .5, 3).state
    for a, b in zip((*whole.air.water, whole.air.entropy), (*half.air.water, half.air.entropy), strict=True):
        assert abs(a - b).max() < 1e-12 * abs(b).max()


def test_the_case_with_cloud():
    case = cases.compressible_box("cloudy", cells=(8, 1, 12), cloud=CLOUD, cloud_params=CloudParams(), humidity=1.)
    config, params, column, state = case
    assert config.kind == "cloudy" and len(state.air.water) == 3 and config.entropy
    after = box.run(state, config, params, column, .5 * box.max_stable_dt(state, config, params, column), 20).state
    assert after.air.water[1].max() > 0
    with pytest.raises(ValueError, match="needs cloud"):
        cases.compressible_box("cloudy")


TITAN = Planet(radius=2.575e6, omega=0., g0=1.352, r_dry=296.8, cp_dry=1040., r_vap=518.3, cp_vap=2232., cp_cond=3469.,
               latent_ref=5.36e5, t_ref=90.694, p_ref=1.467e5)


def test_the_ready_made_box_on_another_planet():
    """Methane on Titan: its pressure at the ground, saturated with its own vapour, and budgets that close."""
    config, params, column, state = cases.compressible_box(
        "cloudy", planet=TITAN, e_ref=11696., t_rad=85., t_ground=93.65, lapse=1e-3, cells=(10, 1, 8), depth=2e4,
        width=2e4, humidity=1., noise=.2, limiter=(None, "monotone"), cloud=CLOUD, cloud_params=CloudParams())
    assert params.planet == TITAN and params.t_rad == 85.
    air = state.air
    np.testing.assert_allclose(column[0] + TITAN.g0 * air.mass.sum(axis=0), TITAN.p_ref, rtol=1e-12)
    T = thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], TITAN)[1]
    assert 84. < T.min() < 87. and 92. < T.max() < 94.                  # not colder than radiation wants it
    end = box.run(state, config, params, column, 2., 15).state
    gaps = box.budget(state, end, config, params, column, 30.)
    assert end.air.water[1].max() > 0
    assert abs(gaps["mass"]) < 1e-9 and abs(gaps["water"]) < 1e-9


def test_the_ready_made_box_is_on_earth_if_nothing_is_said():
    given = dict(cells=(6, 1, 4), cloud=CLOUD, cloud_params=CloudParams())
    plain = cases.compressible_box("cloudy", **given)
    told = cases.compressible_box("cloudy", planet=Planet.earth(), t_rad=200., **given)
    assert plain[:2] == told[:2]
    for a, b in zip(plain[3].air.water + plain[3].air[1:3], told[3].air.water + told[3].air[1:3]):
        np.testing.assert_array_equal(a, b)
