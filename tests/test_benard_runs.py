"""Runs of the dry Boussinesq box: what stays closed over many steps, the limit on the time step and the guard.

The longer runs use JAX. tests/test_benard_gates.py compares runs with linear
theory and with spectral Nusselt numbers."""

import re
from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import (
    BoussinesqConfig,
    BoussinesqParams,
    budget,
    cases,
    divergence,
    max_stable_dt,
    run,
    tendency,
)
from tests.benard_helpers import on_jax, random_state

both_models = pytest.mark.parametrize("hydrostatic", (False, True))


@both_models
def test_heat_budget_closes_over_a_run(hydrostatic):
    config, params, state = cases.box(1e5, cells=12, hydrostatic=hydrostatic)
    dt = max_stable_dt(config, params)
    middle = run(state, config, params, dt, 100).state
    after = run(middle, config, params, dt, 100).state
    for before, steps in ((state, 200), (middle, 100)):          # the second one starts from a ledger that is not 0
        time = steps * dt
        terms = budget(before, after, config, params, time)
        warming = np.mean(after.b) - np.mean(before.b)
        assert abs(terms["unexplained_heat"]) < 1e-13
        assert abs(warming) > 1e-6
        kappa = 1e5**-.5
        assert abs((terms["nusselt_lower"] - terms["nusselt_upper"]) * kappa * time - warming) < 1e-13
        assert terms["nusselt_lower"] > 1.05 and terms["nusselt_upper"] > 1.05       # more than conduction


@pytest.mark.slow
@pytest.mark.jax
@both_models
def test_energy_error_is_time_stepping(hydrostatic):
    config, params, state = cases.box(1e5, cells=12, hydrostatic=hydrostatic)
    developed = run(on_jax(state), config, params, 1 / 40, 1000).state

    def unexplained(physics, dt):
        after = run(developed, config, physics, dt, round(.5 / dt)).state
        gained = {name: getattr(after.ledger, name) - getattr(developed.ledger, name) for name in after.ledger._fields}
        return budget(developed, after, config, physics, .5)["unexplained_energy"], gained

    # Nearly without diffusion only the scheme takes out energy, and the error falls with the square of the step.
    error, gained = zip(*(unexplained(params._replace(ra=1e30), dt) for dt in (.005, .0025)))
    assert abs(error[1]) < abs(error[0]) / 2.5 or abs(error[1]) < 1e-9
    assert abs(error[1]) < 1e-4 * abs(gained[1]["scheme_loss"])
    # With diffusion, friction and conduction are in the ledger too.
    error, gained = unexplained(params, .005)
    assert abs(error) < 1e-6 * min(gained["friction"], gained["potential_source"])


@pytest.mark.slow
@pytest.mark.jax
@both_models
def test_divergence_does_not_grow(hydrostatic):
    config, params, state = cases.box(1e5, cells=12, hydrostatic=hydrostatic)
    after = run(on_jax(state), config, params, max_stable_dt(config, params), 2000).state
    assert np.max(abs(after.w)) > .1
    assert np.max(abs(divergence(after.u, after.v, after.w, config))) < 1e-11


def test_the_largest_stable_step():
    """Each limit where it is the smallest, on cells of 1/8, 1/2 and 1/5 (z, y, x)."""
    config = BoussinesqConfig((8, 6, 10), size=(2., 3.))
    slow, viscous, conducting = (BoussinesqParams(ra=ra, pr=pr) for ra, pr in ((1e6, 1.), (100., 25.), (100., .04)))
    assert max_stable_dt(config, slow, safety=1.) == pytest.approx(1.4 / (8 + 2 + 5), rel=1e-14)
    assert max_stable_dt(config, slow, speed=2.) == pytest.approx(.8 * 1.4 / (2 * (8 + 2 + 5)), rel=1e-14)
    for params in (viscous, conducting):                         # nu = 0.5, then kappa = 0.5
        assert max_stable_dt(config, params, safety=1.) == pytest.approx(2.5 / (4 * .5 * (64 + 4 + 25)), rel=1e-14)
    moist = replace(config, moist=True)
    diffusion = 4 * 1e-3 * (64 + 4 + 25)                       # nu = kappa = 1e-3
    assert max_stable_dt(moist, slow._replace(tau=.01), safety=1.) == pytest.approx(2.5 / (diffusion + 100), rel=1e-14)
    warming = slow._replace(tau=.01, alpha=3., gamma=.4, q_lower=.5, q_upper=1.)
    assert max_stable_dt(moist, warming, safety=1.) == pytest.approx(2.5 / (diffusion + 220), rel=1e-14)
    assert max_stable_dt(config, warming) == max_stable_dt(config, slow)
    plane = BoussinesqConfig((8, 1, 10), size=(2., .01))         # nothing varies along y
    assert max_stable_dt(plane, slow, safety=1.) == pytest.approx(1.4 / (8 + 5), rel=1e-14)
    assert max_stable_dt(plane, viscous, safety=1.) == pytest.approx(2.5 / (4 * .5 * (64 + 25)), rel=1e-14)


@pytest.mark.parametrize("scheme, courant", (("upwind1", 1.25), ("centred4", 1.26), ("centred6", 1.09),
                                             ("upwind3", 1.4), ("centred2", 1.4)))
def test_schemes_that_are_stable_for_less_get_a_shorter_step(scheme, courant):
    params = BoussinesqParams(ra=1e8)
    for fields in (("scalar_scheme",), ("momentum_scheme",), ("scalar_scheme", "momentum_scheme")):
        config = BoussinesqConfig((8, 1, 10), size=(2., 1.), **{name: scheme for name in fields})
        assert max_stable_dt(config, params, safety=1.) == pytest.approx(courant / (8 + 5), rel=1e-14)


def test_dry_plates_do_not_lengthen_the_step():
    config = BoussinesqConfig((8, 1, 10), moist=True)
    params = BoussinesqParams(ra=1e6, tau=.01, alpha=3., gamma=1., q_lower=0., q_upper=0.)
    assert max_stable_dt(config, params._replace(q_lower=-1., q_upper=-1.)) == max_stable_dt(config, params)


@pytest.mark.parametrize("wrong", ({"extrapolate": "bq"}, {"shape": (True, 1, 8)}, {"size": (np.inf, 1.)}))
def test_a_configuration_of_wrong_types_is_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        BoussinesqConfig(**{"shape": (8, 1, 8), **wrong})


def test_a_step_above_the_limit_is_refused():
    config, params, state = cases.box(1e5, cells=12)
    limit = max_stable_dt(config, params, safety=1.)
    for dt in (1.5 * limit, 1.001 * limit, 0., -.01, np.nan):
        with pytest.raises(ValueError, match="dt"):
            run(state, config, params, dt, 1)
    run(state, config, params, .999 * limit, 1)


REFUSED = {"ra": (0, -1e4, np.nan), "pr": (0., -1.), "tau": (0., -.05), "alpha": (-3.,), "gamma": (-.38,),
           "exchange": (-.02,)}


@pytest.mark.parametrize("name, value", [(name, value) for name, values in REFUSED.items() for value in values])
def test_a_parameter_out_of_its_range_is_refused(name, value):
    config, params, state = cases.rainy(1e4, .38, levels=6, lower="bulk")
    message = rf"^{name} must be >=? 0, got {re.escape(format(value, '.4g'))}$"
    with pytest.raises(ValueError, match=message):
        max_stable_dt(config, params._replace(**{name: value}))
    with pytest.raises(ValueError, match=message):
        run(state, config, params._replace(**{name: value}), .01, 1)


def test_only_the_parameters_in_use_are_checked():
    config, params, _ = cases.rainy(1e4, .38, levels=6)
    unused = params._replace(tau=0., alpha=-1., gamma=-1., exchange=-1.)
    dry = replace(config, moist=False)
    assert max_stable_dt(dry, unused) == max_stable_dt(dry, params)
    with pytest.raises(ValueError, match="exchange"):            # which dry air uses too
        max_stable_dt(replace(dry, lower="bulk"), unused)
    max_stable_dt(config, params._replace(alpha=0., gamma=0., exchange=0.))
    with pytest.raises(ValueError, match="^pr must be > 0"):
        max_stable_dt(dry, params._replace(pr=-1.))


@pytest.mark.parametrize("size", ((2., 2.), (.5, 8.)))
def test_a_run_that_outgrows_its_step_says_so(size):
    """The guard compares |w| dt/dz with 1.4, whatever the spacing in x and y."""
    config = BoussinesqConfig((6, 8, 8), size=size, hydrostatic=True)
    params, state, dt = BoussinesqParams(ra=1e5), random_state(config), .01

    def scaled(number):
        factor = number / (np.max(abs(state.w)) * dt * 6)
        return state._replace(u=factor * state.u, v=factor * state.v, w=-factor * state.w)

    with pytest.raises(FloatingPointError, match=r"step 0.*above the stability limit.*reduce dt"):
        run(scaled(3.), config, params, dt, 1)
    with pytest.raises(FloatingPointError, match=r"step 0.*dt"):
        run(scaled(1.41), config, params, dt, 0)
    run(scaled(1.39), config, params, dt, 0)


@pytest.mark.parametrize("name", ("u", "v", "w", "b", "q"))
def test_a_field_that_is_not_finite_stops_the_run(name):
    config, params, state = cases.box(1e5, cells=4)
    broken = getattr(state, name).copy()
    broken[2, 1, 1] = np.nan
    with pytest.raises(FloatingPointError, match=r"step 0: the initial state is not finite") as error:
        run(state._replace(**{name: broken}), config, params, .01, 1)
    assert "reduce dt" not in str(error.value)


def test_a_failure_during_a_run_names_its_step():
    """Heavy fluid from a plate 1e4 times too cold: w outgrows the step after the start has passed."""
    config, params, state = cases.box(1e5, cells=4, hydrostatic=True)
    with pytest.raises(FloatingPointError, match=r"step (?!0:)\d*[05]:.*dt"):
        run(state, config, params._replace(b_upper=-1e4), .05, 200, check_every=5)


def test_snapshots_are_the_states_on_the_way():
    config, params, state = cases.box(1e5, cells=4)
    whole = run(state, config, params, .01, 6, save_every=3)
    half = run(state, config, params, .01, 3).state
    np.testing.assert_array_equal(whole.snapshots.b, np.stack([half.b, whole.state.b]))
    np.testing.assert_array_equal(whole.snapshots.ledger.work, [half.ledger.work, whole.state.ledger.work])


def test_rolls_start_with_one_wave_in_square_cells():
    config, params, state = cases.rolls(1e4, pr=.71, wavenumber=3.117, levels=16, hydrostatic=True, scheme="upwind5")
    assert config == BoussinesqConfig((16, 1, 32), size=(2 * np.pi / 3.117, 1.), hydrostatic=True,
                                      scalar_scheme="upwind5", momentum_scheme="upwind5")
    assert (params.ra, params.pr) == (1e4, .71)
    z = (np.arange(16) + .5) / 16
    wave = np.fft.rfft(state.b[:, 0], axis=-1) / 32
    np.testing.assert_allclose(wave[:, 0], .5 - z, atol=1e-15)
    np.testing.assert_allclose(2 * abs(wave[:, 1]), .1 * np.sin(np.pi * z), atol=1e-15)
    np.testing.assert_allclose(wave[:, 2:], 0, atol=1e-15)
    assert not any(np.any(a) for a in (state.u, state.v, state.w, state.q, *state.ledger))
    default = cases.rolls(1e4)[0]
    assert default == BoussinesqConfig((32, 1, 32), scalar_scheme="centred2", momentum_scheme="centred2")


def test_a_box_starts_with_noise():
    config, params, state = cases.box(1e5, pr=.71, cells=8, aspect=3, hydrostatic=True, scheme="centred4", seed=1)
    assert config == BoussinesqConfig((8, 24, 24), size=(3., 3.), hydrostatic=True, scalar_scheme="centred4",
                                      momentum_scheme="centred4")
    assert (params.ra, params.pr) == (1e5, .71)
    z = ((np.arange(8) + .5) / 8)[:, None, None]
    noise = (state.b - (.5 - z)) / np.sin(np.pi * z)
    assert np.std(noise) == pytest.approx(.05, rel=.05) and abs(np.mean(noise)) < .005
    assert not any(np.any(a) for a in (state.u, state.v, state.w, state.q, *state.ledger))
    np.testing.assert_array_equal(state.b, cases.box(1e5, cells=8, aspect=3, seed=1)[2].b)
    assert np.any(state.b != cases.box(1e5, cells=8, aspect=3)[2].b)
    assert cases.box(1e5)[0] == BoussinesqConfig((24, 48, 48), size=(2., 2.))


def test_the_length_of_a_box_need_not_be_a_whole_number():
    config, _, state = cases.box(1e5, cells=5, aspect=1.5)
    assert config == BoussinesqConfig((5, 8, 8), size=(1.5, 1.5)) and state.b.shape == (5, 8, 8)
    assert cases.rainy(2e6, .38, levels=5, aspect=1.5)[0].shape == (5, 1, 8)         # rounded in the same way


def test_every_reference_names_its_source():
    for name, reference in cases.REFERENCES.items():
        assert isinstance(reference.source, str) and reference.source, name
        values = reference.value.values() if isinstance(reference.value, dict) else (reference.value,)
        assert all(isinstance(value, float) for value in values), name


@pytest.mark.parametrize("name", ("ra", "pr", "alpha", "gamma", "exchange"))
def test_an_infinite_parameter_is_named(name):
    config = BoussinesqConfig((4, 4, 4), moist=True, lower="bulk")
    with pytest.raises(ValueError, match=f"^{name} must be finite and >=? 0, got inf"):
        max_stable_dt(config, BoussinesqParams(**{"ra": 1e4, name: np.inf}))


def test_condensation_may_take_for_ever():
    """tau = inf: vapour is carried and never rains out."""
    config = BoussinesqConfig((4, 4, 4), moist=True)
    params = BoussinesqParams(ra=1e4, gamma=.3, tau=np.inf)
    assert 0 < max_stable_dt(config, params) < np.inf
    state = random_state(config)._replace(q=np.ones(config.shape))
    assert tendency(state, config, params).ledger.rain == 0
