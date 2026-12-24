"""``BoussinesqConfig.extrapolate``: which fields take values extrapolated beyond the plates."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import BoussinesqConfig, BoussinesqParams, cases, kinetic_energy, max_stable_dt, run, tendency
from tests.benard_helpers import on_jax, random_state

both_models = pytest.mark.parametrize("hydrostatic", (False, True))
RAINY = BoussinesqParams(ra=1e4, gamma=.3, alpha=3., tau=.05)
FIELDS = ("b", "q", "winds")


def random_moist(config):
    return random_state(config)._replace(q=np.random.default_rng(7).random(config.shape))


def test_config_holds_the_fields():
    assert BoussinesqConfig((8, 6, 10)).extrapolate == ()
    config = BoussinesqConfig((8, 6, 10), extrapolate=["b", "winds"])
    assert config.extrapolate == ("b", "winds") and hash(config) == hash(replace(config, extrapolate=("b", "winds")))


@pytest.mark.parametrize("value", (("w",), "winds", True, ("b", 1), ("b", ["q"])))
def test_config_names_the_bad_choice(value):
    with pytest.raises(ValueError, match="extrapolate"):
        BoussinesqConfig((8, 6, 10), extrapolate=value)


@both_models
@pytest.mark.parametrize("field", FIELDS)
def test_each_choice_acts_on_its_own_field(field, hydrostatic):
    """The buoyancy force carries a change in the faces of b to the winds, but not to what their own advection loses."""
    base = BoussinesqConfig((8, 6, 10), hydrostatic=hydrostatic, moist=True)
    state = random_moist(base)
    before, after = (tendency(state, c, RAINY) for c in (base, replace(base, extrapolate=(field,))))
    changed = {name for name, a, b in (("b", before.b, after.b), ("q", before.q, after.q),
                                       ("winds", before.ledger.scheme_loss, after.ledger.scheme_loss))
               if not np.array_equal(a, b)}
    assert changed == {field}


@both_models
@pytest.mark.parametrize("scheme", ("centred2", "upwind3", "weno5z"))
def test_the_budgets_close(scheme, hydrostatic):
    config = BoussinesqConfig((8, 6, 10), hydrostatic=hydrostatic, scalar_scheme=scheme, momentum_scheme=scheme,
                              limiter="monotone", moist=True, extrapolate=FIELDS)
    state = random_moist(config)
    rate = tendency(state, config, RAINY)
    terms = rate.ledger
    kinetic = np.mean(state.u * rate.u) + np.mean(state.v * rate.v)
    if not hydrostatic:
        kinetic += np.sum(state.w * rate.w) / state.b.size
    assert abs(kinetic - (terms.work - terms.friction - terms.scheme_loss)) < 1e-13 * abs(terms.work) + 1e-14
    heights = ((np.arange(8) + .5) / 8)[:, None, None]
    assert abs(-np.mean(heights * rate.b) - (terms.potential_source - terms.work)) < 1e-13
    scale = np.max(abs(rate.b))
    assert abs(np.mean(rate.b) - (terms.heat_lower - terms.heat_upper + RAINY.gamma * terms.rain)) < 1e-13 * scale
    assert abs(np.mean(rate.q) - (terms.vapour_lower - terms.vapour_upper - terms.rain)) < 1e-13 * scale


@pytest.mark.parametrize("scheme, limiter", (("upwind3", None), ("weno5z", None), ("centred2", "monotone")))
def test_the_force_on_a_weak_flow_follows_the_wind(scheme, limiter):
    """In the conducting state. With the default faces it does not: air leaves a plate with an excess of buoyancy
    however slowly it moves."""
    config, params, state = cases.rolls(1600, wavenumber=3.117, levels=16, scheme=scheme)
    config = replace(config, limiter=limiter)
    straight = state.b.mean(axis=-1, keepdims=True) + 0 * state.b
    wind = random_state(config)

    def force(speed, extrapolate):
        weak = state._replace(u=speed * wind.u, w=speed * wind.w, b=straight)
        return np.max(abs(tendency(weak, replace(config, extrapolate=extrapolate), params).w))

    assert force(1e-8, ("b",)) < 1e-3 * force(1e-4, ("b",))
    assert force(1e-8, ()) > .5 * force(1e-4, ())


@pytest.mark.slow
@pytest.mark.jax
@both_models
def test_growth_rates_match_linear_theory_on_upwind_faces(hydrostatic):
    """With b extrapolated. The default faces miss them by 8 % in the full model, and by all of it in the other."""
    config, params, state = cases.rolls(1e4, hydrostatic=hydrostatic, scheme="upwind3")
    mean = state.b.mean(axis=-1, keepdims=True)
    small = on_jax(state._replace(b=mean + 1e-5 * (state.b - mean)))
    steps = int(np.ceil(1 / max_stable_dt(config, params)))

    def rate(extrapolate):
        chosen = replace(config, extrapolate=extrapolate)
        before = run(small, chosen, params, 1 / steps, 5 * steps).state
        after = run(before, chosen, params, 1 / steps, steps).state
        return float(np.log(kinetic_energy(after, chosen) / kinetic_energy(before, chosen)) / 2)

    reference = cases.REFERENCES["growth_hydrostatic" if hydrostatic else "growth_full"].value
    assert abs(rate(("b",)) / reference - 1) < .01 < .05 < abs(rate(()) / reference - 1)


@pytest.mark.slow
@pytest.mark.jax
@pytest.mark.parametrize("scheme, limiter", (("upwind3", None), ("centred2", "monotone")))
def test_a_disturbance_below_onset_dies_out(scheme, limiter):
    """At Ra = 1600 < 1708. With the default faces it does not."""
    config, params, state = cases.rolls(1600, wavenumber=3.117, levels=16, scheme=scheme)
    mean = state.b.mean(axis=-1, keepdims=True)
    state = on_jax(state._replace(b=mean + 1e-7 * (state.b - mean)))
    steps = int(np.ceil(20 / max_stable_dt(config, params)))
    energy = {}
    for extrapolate in ((), ("b",)):
        chosen = replace(config, limiter=limiter, extrapolate=extrapolate)
        middle = run(state, chosen, params, 20 / steps, steps).state
        end = run(middle, chosen, params, 20 / steps, steps).state
        energy[extrapolate] = [float(kinetic_energy(s, chosen)) for s in (middle, end)]
    assert energy["b",][1] < energy["b",][0] < 1e-15
    assert energy[()][1] > energy[()][0] > 1e-9
