"""The compressible Bénard box: its state, step, time-step limit, run and budget."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import BoxParams, Cloud, box, earth_rain
from climt_fv.benard import physics as box_physics
from climt_fv.benard.earth_rain import fall_speed
from climt_fv.benard.physics import _KINDS, _fall_rate, _Kind, _layers, _rates, air_planet
from climt_fv.dycore import DycoreConfig, balanced_heights, max_stable_dt, sources, totals
from climt_fv.dycore import step as dycore_step
from tests.benard_box_helpers import KINDS, PARAMS, cloud_of, physics, start

# Processes strong enough for every term of the budgets to be large within a short run.
STRONG = PARAMS._replace(exchange=.05, t_rad=200., tau_rad=86400.)


def developed(kind, params, surface="slab"):
    """(config, column, state) after 50 s of a run, when the first adjustment and condensation are over."""
    config, column, state = start(kind, params=params, surface=surface, wind=5., rain=2e-3, humidity=1.)
    return config, column, box.run(state, config, params, column, .5, 100).state


def assert_states_close(got, want, rtol):
    fields = zip(_leaves(got), _leaves(want), strict=True)
    for one, other in fields:
        np.testing.assert_allclose(one, other, rtol=rtol, atol=rtol * np.max(np.abs(other), initial=0.))


def _leaves(state):
    air, slab, ledger = state
    return (*air.wind, air.mass, air.entropy, *air.water, air.z, air.w, slab.energy, slab.water,
            *(np.asarray(a) for a in ledger[:-1]))


def test_the_package_exports_the_box():
    import climt_fv.benard as benard

    assert benard.box is box and benard.BoxParams is BoxParams
    assert {"box", "BoxParams", "Cloud", "earth_rain"} <= set(benard.__all__)
    assert not {"BoxConfig", "BoxState", "Ledger"} & set(benard.__all__)


def test_the_config_is_hashable_and_refuses_unknown_names():
    dycore = DycoreConfig((6, 4, 4), 1000.)
    assert hash(box.BoxConfig(dycore)) == hash(box.BoxConfig(dycore))
    with pytest.raises(ValueError, match="kind"):
        box.BoxConfig(dycore, kind="wet")
    with pytest.raises(ValueError, match="surface"):
        box.BoxConfig(dycore, surface="sea")
    for kind in ("dilute", "full"):
        with pytest.raises(ValueError, match="surface.*plates"):
            box.BoxConfig(dycore, kind=kind, surface="plates", cloud=cloud_of(kind))
    box.BoxConfig(dycore, surface="plates")
    for kind in ("dry", "full"):
        box.BoxConfig(dycore, kind=kind, entropy=True, cloud=cloud_of(kind))
    with pytest.raises(ValueError, match="dilute"):
        box.BoxConfig(dycore, kind="dilute", entropy=True)


def test_only_air_with_rain_takes_a_cloud_and_it_must():
    dycore = DycoreConfig((6, 4, 4), 1000.)
    for wrong in (None, Cloud(None, None)):
        with pytest.raises(ValueError, match="needs cloud.*earth_rain"):
            box.BoxConfig(dycore, kind="full", cloud=wrong)
    for kind in ("dry", "dilute"):
        with pytest.raises(ValueError, match="no rain.*cloud=None"):
            box.BoxConfig(dycore, kind=kind, cloud=earth_rain.EARTH)
    config, column, state = start("full")
    for call in (lambda: box_physics.in_air(state.air, "full", config.dycore, PARAMS),
                 lambda: box_physics.physics(state.air, state.slab, 1., "full", "slab", config.dycore, PARAMS)):
        with pytest.raises(ValueError, match="needs cloud"):
            call()


def random_rain(vapour, cloud, rain, T, p, density, params):
    """Amounts and speeds that no physics would give, of either sign; ``params.cloud`` is their size."""
    odd = np.sin(1e4 * T)
    return 0 * T, params.cloud * 1e-6 * odd, params.cloud * (1 + np.cos(1e4 * T))


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_no_budget_notices_what_the_cloud_physics_returns(hydrostatic):
    config, column, state = start("full", params=STRONG, wind=5., rain=2e-3, humidity=1., hydrostatic=hydrostatic)
    config = replace(config, cloud=Cloud(None, random_rain))
    params = STRONG._replace(cloud=3.)
    gaps = []
    for n in (50, 100):
        after = box.run(state, config, params, column, 25. / n, n).state
        gaps.append(box.budget(state, after, config, params, column, 25.))
        assert abs(gaps[-1]["mass"]) < 1e-9 and abs(gaps[-1]["water"]) < 1e-11
    assert abs(gaps[1]["energy"]) < .6 * abs(gaps[0]["energy"])         # the error of the time step
    other = box.run(state, config, params._replace(cloud=0.), column, .5, 50).state
    assert np.max(np.abs(other.air.water[1] - after.air.water[1])) > 1e-3 * np.max(after.air.water[1])


def test_the_cloud_physics_sees_each_water_under_its_name(monkeypatch):
    """Also in air with cloud, where rain is not the second water: rain falls, cloud does not."""
    monkeypatch.setitem(_KINDS, "three", _Kind(("vapour", "cloud", "rain"), True, False))
    _, _, state = start("full", rain=2e-3)
    vapour, rain = state.air.water
    seen = {}

    def rates(*args):
        seen.update(zip(("vapour", "cloud", "rain", "T", "p", "density", "params"), args))
        return 0., 0., 7. + 0 * args[0]

    cloud = Cloud(None, rates)
    depth = state.air.z[:-1] - state.air.z[1:]
    layers = _layers(state.air, "full", PARAMS)
    _rates(state.air, "full", cloud, PARAMS, layers)
    assert np.all(seen["cloud"] == 0.) and np.array_equal(seen["rain"], rain / depth)
    np.testing.assert_allclose(seen["density"], state.air.mass / depth, rtol=1e-15)
    np.testing.assert_allclose(seen["p"], layers.p, rtol=1e-15)
    assert seen["params"] is PARAMS
    three = state.air._replace(water=(vapour, 2 * vapour, rain))
    _rates(three, "three", cloud, PARAMS, layers)
    for name, water in zip(("vapour", "cloud", "rain"), three.water):
        np.testing.assert_array_equal(seen[name], water / depth)
    monkeypatch.setattr(box_physics, "_layers", lambda *_: layers)      # the dycore takes two waters today
    assert _fall_rate(three, "three", cloud, PARAMS) == pytest.approx(7. / depth.min(), rel=1e-15)
    assert _fall_rate(three._replace(water=(vapour, vapour, 0 * rain)), "three", cloud, PARAMS) == 0.


def test_plates_refuse_acoustic_sub_steps():
    dycore_config = DycoreConfig((6, 1, 6), 1000., n_acoustic=4)
    assert box.BoxConfig(dycore_config, surface="slab").dycore.n_acoustic == 4
    with pytest.raises(ValueError, match="n_acoustic.*plates"):
        box.BoxConfig(dycore_config, surface="plates")


def test_one_step_books_what_the_processes_bring():
    config, column, state = start("full", params=STRONG, wind=5., rain=2e-3, humidity=1.)
    planet = air_planet("full", STRONG.planet)
    out, ground = physics(state.air, state.slab, .5, "full", "slab", config.dycore, STRONG)
    air, returned = dycore_step(state.air, config.dycore, planet, column, .5, sources.add(*out.values()))
    new = box.step(state, config, STRONG, column, .5)

    np.testing.assert_array_equal(new.air.entropy, air.entropy)
    np.testing.assert_allclose(new.slab.energy, state.slab.energy + .5 * ground.energy, rtol=1e-15)
    np.testing.assert_allclose(new.slab.water, state.slab.water + .5 * ground.water, rtol=1e-15)
    expected = (.5 * np.mean(np.sum(out["radiation"].energy, axis=0)), .5 * np.mean(ground.lid_heat),
                .5 * np.mean(ground.rain), .5 * np.mean(ground.evaporation), .5 * returned)
    assert new.ledger.entropy == ()
    np.testing.assert_allclose(new.ledger[:-1], expected, rtol=1e-14)
    again = box.step(new, config, STRONG, column, .5)
    assert again.ledger.rain > new.ledger.rain > 0.


def test_a_first_hydrostatic_state_is_balanced_before_the_processes():
    config, column, state = start("full", hydrostatic=True, humidity=1.02)
    off = state._replace(air=state.air._replace(z=1.1 * state.air.z, w=state.air.w + 1.))
    assert_states_close(box.step(off, config, PARAMS, column, 2.), box.step(state, config, PARAMS, column, 2.), 1e-13)


@pytest.mark.parametrize("surface", ("slab", "fixed"))
@pytest.mark.parametrize("kind", KINDS)
def test_mass_and_water_over_a_run(kind, surface):
    config, column, state = start(kind, params=STRONG, surface=surface, wind=5., rain=2e-3, humidity=1.)
    after = box.run(state, config, STRONG, column, .5, 50).state
    gaps = box.budget(state, after, config, STRONG, column, 25.)
    assert set(gaps) == {"energy", "mass", "water"}
    assert abs(gaps["mass"]) < 1e-9
    assert abs(gaps["water"]) < 1e-11
    assert after.ledger.radiation < 0.
    if kind != "dry":
        assert after.ledger.rain > 0. and after.ledger.evaporation != 0.
        assert not np.allclose(after.slab.water, state.slab.water, rtol=0, atol=1e-6)


@pytest.mark.parametrize("kind,surface", [(kind, "slab") for kind in KINDS] + [("full", "fixed"), ("dry", "plates")])
def test_the_energy_not_accounted_for_is_small_and_shrinks_with_the_step(kind, surface):
    """Third order in dt: a term missing from the budget would not shrink."""
    params = STRONG._replace(viscosity=10., prandtl=.7, t_lid=230.)
    config, column, state = developed(kind, params, surface)
    time = 25.
    gaps = []
    for n in (50, 100):
        after = box.run(state, config, params, column, time / n, n).state
        gaps.append(abs(box.budget(state, after, config, params, column, time)["energy"]))
    supplied = (abs(after.ledger.radiation - state.ledger.radiation)
                + abs(after.ledger.lid_heat - state.ledger.lid_heat)) / time
    assert gaps[1] < .2 * gaps[0]
    assert gaps[1] < .01 * supplied


def test_the_budget_counts_each_term():
    """Each term left out of a budget shows: radiation, the lid's heat, the slab, the dilute latent heat."""
    config, column, state = developed("dilute", STRONG)
    after = box.run(state, config, STRONG, column, .25, 100).state
    gaps = box.budget(state, after, config, STRONG, column, 25.)
    closed = abs(gaps["energy"])
    forgot = after._replace(ledger=after.ledger._replace(radiation=state.ledger.radiation))
    assert abs(box.budget(state, forgot, config, STRONG, column, 25.)["energy"]) > 100 * closed
    lid = after._replace(ledger=after.ledger._replace(lid_heat=after.ledger.lid_heat + 1e5))
    np.testing.assert_allclose(box.budget(state, lid, config, STRONG, column, 25.)["energy"] - gaps["energy"],
                               -1e5 / 25., rtol=1e-10)
    water = after._replace(slab=after.slab._replace(water=after.slab.water + 1.))
    wet = box.budget(state, water, config, STRONG, column, 25.)
    np.testing.assert_allclose(wet["water"] - gaps["water"], 1., rtol=1e-10)
    assert wet["mass"] == gaps["mass"]          # dilute water has no weight
    planet = air_planet("dilute", STRONG.planet)
    vapour = (totals(after.air, config.dycore, planet, column).water[0]
              - totals(state.air, config.dycore, planet, column).water[0])
    assert abs(STRONG.planet.latent_ref * vapour) / 25. > 10 * closed


@pytest.mark.parametrize("kind", KINDS)
def test_the_budget_refuses_a_state_that_is_not_of_the_kind(kind):
    config, column, state = start(kind)
    other = start("full" if kind != "full" else "dilute")[2]
    with pytest.raises(ValueError, match="water"):
        box.budget(state, other, config, PARAMS, column, 1.)
    small = start(kind, shape=(8, 4, 4))[2]
    with pytest.raises(ValueError, match="shape"):
        box.budget(small, state, config, PARAMS, column, 1.)
    with pytest.raises(ValueError, match="water"):
        box.run(other, config, PARAMS, column, .5, 1)
    with pytest.raises(ValueError, match="shape"):
        box.run(small, config, PARAMS, column, .5, 1)


@pytest.mark.parametrize("kind,other", [(kind, other) for kind in KINDS for other in KINDS if other != kind])
def test_a_step_refuses_a_state_that_is_not_of_the_kind(kind, other):
    config, column, _ = start(kind)
    state = start(other)[2]
    with pytest.raises(ValueError, match=f'kind="{kind}".*water'):
        box.step(state, config, PARAMS, column, .5)


def test_dry_air_in_the_moist_model_is_the_dry_model():
    dry, column, state = start("dry", wind=5.)
    full = box.BoxConfig(dry.dycore, kind="full", cloud=earth_rain.EARTH)
    zero = 0 * state.air.mass
    none = state._replace(air=state.air._replace(water=(zero, zero)))
    ends = [box.run(s, c, STRONG, column, .5, 20).state for s, c in ((state, dry), (none, full))]
    assert all(np.all(w == 0.) for w in ends[1].air.water)
    without = ends[1]._replace(air=ends[1].air._replace(water=()))
    assert_states_close(without, ends[0], 1e-12)


def test_a_step_longer_than_tau_is_refused():
    config, column, state = start("full")
    params = PARAMS._replace(tau=.4)
    with pytest.raises(ValueError, match="tau"):
        box.run(state, config, params, column, .5, 1)
    dry, column, state = start("dry")
    box.run(state, dry, params, column, .5, 1)          # dry air has nothing to condense


def test_rain_through_a_layer_in_one_step_is_refused():
    shallow = dict(shape=(6, 4, 4), spacing=1e4, hydrostatic=True, depth=200.)
    params = PARAMS._replace(tau=60.)                   # so long that condensation allows the step
    config, column, state = start("full", rain=5e-3, **shallow)
    speed = np.max(fall_speed(state.air.water[1] / (state.air.z[:-1] - state.air.z[1:]),
                              state.air.mass / (state.air.z[:-1] - state.air.z[1:])))
    assert 8. * speed > 200. / 6
    with pytest.raises(ValueError, match="fall speed"):
        box.run(state, config, params, column, 8., 1)

    config, column, state = start("full", humidity=1.4, noise=0., **shallow)     # no rain yet, plenty to come
    box.run(state, config, params, column, 8., 0)
    with pytest.raises(FloatingPointError, match="step 1.*fall speed"):
        box.run(state, config, params, column, 8., 3, check_every=1)


def test_max_stable_dt_is_the_smallest_limit():
    config, column, state = start("full")
    planet = air_planet("full", PARAMS.planet)
    sound = max_stable_dt(state.air, config.dycore, planet, safety=1.)
    assert box.max_stable_dt(state, config, PARAMS, column, safety=1.) == pytest.approx(sound, rel=1e-14)
    assert box.max_stable_dt(state, config, PARAMS, column) == pytest.approx(.8 * sound, rel=1e-14)

    # The limit of condensation itself is in tests/test_benard_box_limits.py.
    short, shorter = (box.max_stable_dt(state, config, PARAMS._replace(tau=tau), column, safety=1.)
                      for tau in (.1, .05))
    assert .1 / 6 < short < .1 / 3 and shorter == pytest.approx(short / 2, rel=1e-14)

    shallow, col, wet = start("full", (6, 4, 4), 1e4, hydrostatic=True, depth=200., rain=5e-3)
    depth = wet.air.z[:-1] - wet.air.z[1:]
    rain = np.min(depth / fall_speed(wet.air.water[1] / depth, wet.air.mass / depth))
    assert rain < PARAMS.tau and rain < max_stable_dt(wet.air, shallow.dycore, planet, safety=1.)
    assert box.max_stable_dt(wet, shallow, PARAMS, col, safety=1.) == pytest.approx(rain, rel=1e-14)


@pytest.mark.parametrize("lattice,squares", (("squares", 2 / 1000.**2), ("hexagons", 1.5 / 1000.**2)))
def test_the_viscous_limit_of_plates(lattice, squares):
    config, column, state = start("dry", surface="plates")
    config = box.BoxConfig(DycoreConfig((8, 6, 6), 1000., lattice=lattice), surface="plates")
    if lattice == "hexagons":
        state = state._replace(air=state.air._replace(wind=(*state.air.wind, state.air.wind[0])))
    params = PARAMS._replace(viscosity=1e5, t_lid=230.)
    depth = state.air.z[:-1] - state.air.z[1:]
    nu = 1e5 / np.min(state.air.mass / depth)
    heat = PARAMS.planet.cp_dry / (PARAMS.planet.cp_dry - PARAMS.planet.r_dry)      # cp/cv, at prandtl 1
    limit = 2. / (4 * nu * heat * (squares + 1 / np.min(depth)**2))
    assert box.max_stable_dt(state, config, params, column, safety=1.) == pytest.approx(limit, rel=1e-14)
    with pytest.raises(ValueError, match="viscosity"):
        box.run(state, config, params, column, 1.01 * limit, 1)
    slab = box.BoxConfig(config.dycore)                 # the viscosity is not used there
    assert box.max_stable_dt(state, slab, params, column, safety=1.) > limit


@pytest.mark.parametrize("prandtl", (1., .7, 2.))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_a_run_between_plates_at_the_viscous_limit_stays_finite(hydrostatic, prandtl):
    params = PARAMS._replace(viscosity=1e6, prandtl=prandtl, t_lid=230., tau_rad=np.inf)
    config, column, state = start("dry", surface="plates", hydrostatic=hydrostatic, wind=1., params=params)
    dt = box.max_stable_dt(state, config, params, column)
    sound = max_stable_dt(state.air, config.dycore, params.planet)
    assert dt < .5 * sound                  # viscosity, not sound, sets the step
    after = box.run(state, config, params, column, dt, 600, check_every=10).state
    assert np.all(np.isfinite(after.air.entropy))


def test_run_refuses_a_step_that_is_too_long_for_sound_or_not_positive():
    config, column, state = start("dry")
    with pytest.raises(ValueError, match="sound"):
        box.run(state, config, PARAMS, column, 1.01 * box.max_stable_dt(state, config, PARAMS, column, safety=1.), 1)
    for dt in (0., -1., np.nan):
        with pytest.raises(ValueError, match="dt must be > 0"):
            box.run(state, config, PARAMS, column, dt, 1)


def test_run_is_its_steps_and_saves_them():
    config, column, state = start("full", wind=5.)
    result = box.run(state, config, PARAMS, column, .5, 6, save_every=3, check_every=4)
    by_hand = state
    for _ in range(3):
        by_hand = box.step(by_hand, config, PARAMS, column, .5)
    assert result.t == 3. and result.flux == ()
    assert result.snapshots.air.mass.shape == (2, *state.air.mass.shape)
    np.testing.assert_array_equal(result.snapshots.air.entropy[0], by_hand.air.entropy)
    np.testing.assert_array_equal(result.snapshots.ledger.returned[1], result.state.ledger.returned)


def test_the_guard_reports_a_state_that_is_not_finite():
    config, column, state = start("dry")
    state = state._replace(slab=state.slab._replace(energy=np.full_like(state.slab.energy, np.nan)))
    with pytest.raises(FloatingPointError, match="step 0"):
        box.run(state, config, PARAMS, column, .5, 1)


def test_the_balanced_heights_are_what_run_starts_from():
    config, column, state = start("dry", hydrostatic=True)
    off = state._replace(air=state.air._replace(z=1.1 * state.air.z))
    z = box.run(off, config, PARAMS, column, 1., 0).state.air.z
    np.testing.assert_allclose(z, balanced_heights(state.air.mass, state.air.entropy, state.air.water, state.air.z[-1],
                                                   PARAMS.planet, column), rtol=1e-13)


@pytest.mark.parametrize("kind", ("dry", "full"))
def test_acoustic_sub_steps_allow_longer_steps_and_keep_the_budgets(kind):
    config, column, state = developed(kind, STRONG)
    split = replace(config, dycore=replace(config.dycore, n_acoustic=4))
    limit = max_stable_dt(state.air, split.dycore, air_planet(kind, STRONG.planet), safety=1., column=column)
    slow = STRONG._replace(tau=100.)        # with 20 s condensation allows a little less than sound in "full" air
    assert box.max_stable_dt(state, split, slow, column, safety=1.) == pytest.approx(limit, rel=1e-14)
    assert limit > 2 * box.max_stable_dt(state, config, STRONG, column, safety=1.)
    # off-centring, damping, numbers of steps, largest gap in W/m2: the start still rings, and both take sound out
    for off_centring, damping, steps, most in ((.1, .05, (10,), 15.), (.1, 0., (10,), 10.),
                                               (0., 0., (10, 20, 40), 10.)):
        split = replace(config, dycore=replace(config.dycore, n_acoustic=4, off_centring=off_centring,
                                               sound_damping=damping))
        gaps = []
        for n in steps:
            after = box.run(state, split, STRONG, column, 8 * limit / n, n).state
            gap = box.budget(state, after, split, STRONG, column, 8 * limit)
            assert abs(gap["mass"]) < 1e-9 and abs(gap["water"]) < 1e-9
            gaps.append(abs(gap["energy"]))
        assert gaps[0] < most * 8 * limit      # W/m2 x s
        assert all(half < .35 * whole for whole, half in zip(gaps, gaps[1:]))
