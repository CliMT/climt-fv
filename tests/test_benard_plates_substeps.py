"""The compressible box between plates with acoustic sub-steps: conduction and viscosity are evaluated at every stage of
a step. Held over the step they feed sound that turns by more than half a turn in it
(docs/superpowers/specs/evidence/2026-12-27-plates-substeps)."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import box, entropy
from climt_fv.benard.physics import between_plates, physics
from climt_fv.dycore import DycoreConfig, totals
from tests.benard_box_helpers import PARAMS, start
from tests.benard_plates_helpers import LATTICES, box_step, growth, held_step, layer

# Every process strong enough to matter within seconds.
STRONG = PARAMS._replace(tau_rad=86400., viscosity=1000., prandtl=.7, t_lid=230.)


def stirred(lattice="squares", off_centring=.1, sound_damping=.05, **options):
    """(config, column, state) of air in wind between plates, with 4 sub-steps, after the first adjustment."""
    given, column, state = start("dry", params=STRONG, surface="plates", wind=3.)
    grid = DycoreConfig((8, 6, 6), 1000., lattice=lattice, n_acoustic=4, off_centring=off_centring,
                        sound_damping=sound_damping)
    config = replace(given, dycore=grid, **options)
    if lattice == "hexagons":
        state = state._replace(air=state.air._replace(wind=(*state.air.wind, -state.air.wind[0])))
    state = state._replace(ledger=box.zero_ledger(config))
    return config, column, box.run(state, config, STRONG, column, 1., 50).state


def test_plates_take_acoustic_sub_steps_but_a_hydrostatic_run_does_not():
    assert box.BoxConfig(DycoreConfig((6, 1, 6), 1000., n_acoustic=4), surface="plates").dycore.n_acoustic == 4
    with pytest.raises(ValueError, match="n_acoustic.*hydrostatic"):
        DycoreConfig((6, 1, 6), 1000., hydrostatic=True, n_acoustic=4)


@pytest.mark.parametrize("lattice", LATTICES)
def test_sound_does_not_grow_at_rest_at_the_step_of_max_stable_dt(lattice):
    """At Ra 1000 nothing convects, so nothing may grow. The stages must do it without the damping of sound, which hides
    the growth from held sources, the negative control."""
    case = config, params, column, state = layer(1e3, lattice)
    dt = box.max_stable_dt(state, config, params, column)
    assert growth(box_step, case, dt) < 1e-6
    undamped = layer(1e3, lattice, sound_damping=0.)
    assert growth(box_step, undamped, dt) < 1e-6
    assert growth(held_step, undamped, dt) > .01


@pytest.mark.parametrize("n_acoustic", (2, 6, 8))
def test_sound_does_not_grow_with_other_numbers_of_sub_steps(n_acoustic):
    case = config, params, column, state = layer(1e3, n_acoustic=n_acoustic)
    assert growth(box_step, case, box.max_stable_dt(state, config, params, column, safety=1.)) < 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("n_acoustic", (4, 8))
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("contrast", (.02, .3))
def test_sound_does_not_grow_at_the_limit_itself(contrast, lattice, n_acoustic):
    case = config, params, column, state = layer(1e3, lattice, contrast=contrast, n_acoustic=n_acoustic)
    assert growth(box_step, case, box.max_stable_dt(state, config, params, column, safety=1.)) < 1e-6


@pytest.mark.slow
def test_the_run_that_blew_up_with_held_sources():
    """Ra 1e4 on 24 x 24 cells at 0.8 of the limit (issue 113). Held sources fail before 600 s without the damping of
    sound."""
    config, params, column, state = layer(1e4, cells=24)
    dt = box.max_stable_dt(state, config, params, column)
    after = box.run(state, config, params, column, dt, round(600. / dt)).state
    assert 10. < np.max(np.abs(after.air.w)) < 11.                                  # m/s; explicit 10.58
    config, params, column, held = layer(1e4, cells=24, sound_damping=0.)
    with np.errstate(all="ignore"):
        for _ in range(round(600. / dt)):
            held = held._replace(air=held_step(held, config, params, column, dt))
            if not np.max(np.abs(held.air.w)) < 100.:
                return
    pytest.fail("held sources did not blow up")


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
def test_mass_is_exact(lattice):
    config, column, state = stirred(lattice)
    after = box.run(state, config, STRONG, column, 2., 50).state
    mass = totals(state.air, config.dycore, STRONG.planet, column).mass
    assert np.max(np.abs(after.air.w)) > .01                                        # it moves
    assert abs(box.budget(state, after, config, STRONG, column, 100.)["mass"]) < 1e-13 * mass


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
def test_the_energy_budget_closes(lattice):
    """Without off-centring and the damping of sound, which remove energy. The heat through the plates is that of the
    last stage: booked at the start of each step instead, the gap is many times larger."""
    config, column, state = stirred(lattice, off_centring=0., sound_damping=0.)
    time, gaps, wrong = 24., [], []
    for n in (12, 24):
        dt, now, at_start = time / n, state, 0.
        for _ in range(n):
            ground = physics(now.air, now.slab, dt, "dry", "plates", config.dycore, STRONG)[1]
            at_start += dt * (np.mean(ground.lid_heat) - np.mean(ground.energy))
            now = box.step(now, config, STRONG, column, dt)
        gaps.append(abs(box.budget(state, now, config, STRONG, column, time)["energy"]))
        brought = (now.ledger.lid_heat - state.ledger.lid_heat
                   - np.mean(now.slab.energy - state.slab.energy))
        wrong.append(abs(brought - at_start) / time)
    assert abs(brought) / time > 100.                                               # W/m2
    assert gaps[1] < .4 * gaps[0]
    assert gaps[1] < .1 * wrong[1]


def test_the_entropy_budget_closes():
    config, column, state = stirred(off_centring=0., entropy=True)
    time, gaps = 24., []
    for n in (12, 24):
        after = box.run(state, config, STRONG, column, time / n, n).state
        gaps.append(abs(box.budget(state, after, config, STRONG, column, time)["entropy"]))
    booked = [end[name] - first[name] for first, end in zip(state.ledger.entropy, after.ledger.entropy) for name in end]
    assert gaps[1] < .6 * gaps[0]
    assert gaps[1] < 1e-2 * np.sum(np.abs(booked)) / time
    assert set(after.ledger.entropy.production) == set(entropy.terms(state, config, STRONG, column, 1.).production)


def test_only_conduction_and_viscosity_are_new_at_the_stages(monkeypatch):
    """Radiation is held, so a step sees it once; the plates act at each of the three stages."""
    from climt_fv.benard import physics as box_physics
    seen = {"radiation": 0, "plates": 0}

    def counted(name, function):
        def call(*args, **kwargs):
            seen[name] += 1
            return function(*args, **kwargs)
        return call

    monkeypatch.setattr(box_physics, "_in_air", counted("radiation", box_physics._in_air))
    monkeypatch.setattr(box_physics, "_plates", counted("plates", box_physics._plates))
    config, column, state = stirred()
    seen.update(radiation=0, plates=0)
    box.step(state, config, STRONG, column, 1.)
    assert seen == {"radiation": 1, "plates": 3}


def test_tracers_keep_their_amount_and_a_uniform_ratio():
    """Nothing between the plates mixes a tracer: neither conduction nor viscosity does."""
    config, column, state = stirred()
    rough = np.random.default_rng(2).random(state.air.mass.shape)
    state = state._replace(air=state.air._replace(tracers=np.stack([.3 * state.air.mass, rough])))
    after = box.run(state, config, STRONG, column, 2., 30).state.air
    np.testing.assert_allclose(after.tracers[0], .3 * after.mass, rtol=1e-12)
    np.testing.assert_allclose(after.tracers[1].sum(), rough.sum(), rtol=1e-13)


def test_between_plates_takes_dry_air_only():
    config, column, state = stirred()
    acting, ground = between_plates(state.air, config.dycore, STRONG)
    everything, same = physics(state.air, state.slab, 1., "dry", "plates", config.dycore, STRONG)
    for name in ("sensible heat", "friction"):
        np.testing.assert_array_equal(acting[name].energy, everything[name].energy)
    np.testing.assert_array_equal(ground.lid_heat, same.lid_heat)
    with pytest.raises(ValueError, match="between plates must be dry.*1 water"):
        between_plates(state.air._replace(water=(.01 * state.air.mass,)), config.dycore, STRONG)
