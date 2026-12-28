"""The compressible Bénard box with its horizontal mean wind held at a profile: the force, its work and the budgets."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import box, cases
from climt_fv.benard.physics import physics
from climt_fv.dycore.config import face_mean
from tests.benard_helpers import on_jax
from tests.helpers import assert_tree_allclose

both_models = pytest.mark.parametrize("hydrostatic", (True, False))


def stirred(kind="full", hydrostatic=True, tau=3600., wind=3.):
    """The case with its mean wind, which random winds and a mean of 2 m/s then disturb."""
    config, params, column, state = cases.pauluis_held(kind, 16, 8, hydrostatic=hydrostatic, imposed_wind=True)
    u, = state.air.wind
    u = u + 2. + wind * np.random.default_rng(3).standard_normal(u.shape)
    return config, params._replace(tau_wind=tau), column, state._replace(air=state.air._replace(wind=(u,)))


def processes(config, params, state):
    return physics(state.air, state.slab, 1., config.kind, config.surface, config.dycore, params, config.cloud,
                   config.imposed_wind)[0]


def mean_wind(air, config):
    shift, = config.dycore.geometry.shifts
    mass = face_mean(np.asarray(air.mass), shift)
    return np.sum(mass * np.asarray(air.wind[0]), axis=(1, 2)) / np.sum(mass, axis=(1, 2))


def test_the_force_gives_all_faces_of_a_layer_the_same_acceleration():
    config, params, _, state = stirred(tau=600.)
    force = processes(config, params, state)["imposed wind"]
    shift, = config.dycore.geometry.shifts
    acceleration = force.momentum[0] / face_mean(state.air.mass, shift)
    expected = (params.mean_wind[0] - mean_wind(state.air, config)) / 600.
    np.testing.assert_allclose(acceleration, expected[:, None, None] + 0 * state.air.mass, rtol=1e-12)
    assert np.all(force.mass == 0.) and all(np.all(water == 0.) for water in force.water)
    assert np.all(force.force_w == 0.)


def test_the_mean_wind_goes_to_its_profile_within_tau():
    config, params, column, state = stirred("dry", tau=100., wind=0.)
    dt = min(5., float(box.max_stable_dt(state, config, params, column)))
    steps = round(300 / dt)
    after = box.run(state, config, params, column, dt, steps).state
    off = mean_wind(after.air, config) - params.mean_wind[0]
    # Of the 2 m/s at the start about e^-3 is left. The motion carries a little momentum between the layers.
    np.testing.assert_allclose(off, 2 * (1 - dt / 100)**steps, atol=.03)


@pytest.mark.parametrize("kind", ("dry", "full"))
@both_models
def test_the_work_closes_the_energy_and_makes_no_entropy(kind, hydrostatic):
    config, params, column, state = stirred(kind, hydrostatic, tau=600.)
    state = box.run(state, config, params, column, 1., 5).state         # balanced
    gaps, works = [], []
    for steps in (20, 40):
        after = box.run(state, config, params, column, 20. / steps, steps).state
        gaps.append(box.budget(state, after, config, params, column, 20.))
        works.append((after.ledger.work - state.ledger.work) / 20.)
    # The work is a term of the budget and not of its error, which falls with the step.
    assert abs(works[1]) > 1. and abs(gaps[1]["energy"]) < .02 * abs(works[1])
    assert abs(gaps[1]["energy"]) < .7 * abs(gaps[0]["energy"])
    for part in after.ledger.entropy:
        assert part["imposed wind"] == 0.


def test_without_the_option_there_is_no_force_and_no_work():
    config, params, column, state = cases.pauluis_held("dry", 16, 8)
    assert config.imposed_wind is False and np.all(state.air.wind[0] == 0.)
    after = box.run(state, config, params, column, 1., 3).state
    assert after.ledger.work == 0. and "imposed wind" not in after.ledger.entropy.production
    assert "imposed wind" not in processes(config, params, state)


def test_the_case_has_the_mean_wind_of_pauluis_and_held():
    config, params, _, state = cases.pauluis_held("full", 16, 36, imposed_wind=True)
    assert config.imposed_wind and params.tau_wind == 3600.
    z = np.mean(.5 * (state.air.z[1:] + state.air.z[:-1]), axis=(1, 2))
    np.testing.assert_allclose(params.mean_wind[0], np.where(z < 5e3, 1e-3 * z, 5.), rtol=1e-12)
    np.testing.assert_array_equal(state.air.wind[0], params.mean_wind[0][:, None, None] + 0 * state.air.mass)
    plain = cases.pauluis_held("full", 16, 36)[3]
    np.testing.assert_array_equal(state.air.entropy, plain.air.entropy)


@pytest.mark.parametrize("wrong, named", (({"tau_wind": 0.}, "tau_wind"), ({"tau_wind": np.inf}, "tau_wind"),
                                          ({"mean_wind": ()}, "mean_wind"),
                                          ({"mean_wind": (np.zeros(7),)}, "mean_wind"),
                                          ({"mean_wind": (np.zeros(8), np.zeros(8))}, "mean_wind")))
def test_a_wrong_parameter_is_named(wrong, named):
    config, params, column, state = stirred("dry")
    for refuse in (lambda bad: box.max_stable_dt(state, config, bad, column),
                   lambda bad: box.run(state, config, bad, column, 1., 1)):
        with pytest.raises(ValueError, match=named):
            refuse(params._replace(**wrong))


def test_a_step_longer_than_tau_is_refused():
    config, params, column, state = stirred("dry", tau=.5)
    assert box.max_stable_dt(state, config, params, column, safety=1.) == .5
    with pytest.raises(ValueError, match="tau_wind"):
        box.run(state, config, params, column, .6, 1)


def test_plates_and_other_switches_are_refused():
    config, *_ = cases.thin_layer(1e4, cells=8)
    with pytest.raises(ValueError, match="imposed_wind.*plates"):
        replace(config, imposed_wind=True)
    with pytest.raises(ValueError, match="imposed_wind must be True or False"):
        replace(stirred("dry")[0], imposed_wind="yes")


@pytest.mark.jax
@both_models
def test_jax_gives_the_same(hydrostatic):
    config, params, column, state = stirred("full", hydrostatic)
    expected = box.run(state, config, params, column, 1., 5).state
    got = box.run(on_jax(state), config, params, column, 1., 5).state
    assert_tree_allclose(got.air, expected.air, rtol=1e-11, atol_scale=1e-11)
    assert float(got.ledger.work) == pytest.approx(expected.ledger.work, rel=1e-10)
