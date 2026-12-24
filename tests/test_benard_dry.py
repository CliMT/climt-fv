"""The dry Boussinesq tendency: its energy and heat budgets close for every scheme, and it prefers no direction."""

import numpy as np
import pytest

from climt_fv.benard import BoussinesqConfig, BoussinesqParams, kinetic_energy, potential_energy, tendency
from tests.benard_helpers import random_state

SCHEMES = ("centred2", "centred4", "upwind1", "upwind3", "upwind5", "weno5z")
UPWIND = ("upwind1", "upwind3", "upwind5", "weno5z")
SHAPE = (8, 6, 10)
NO_DIFFUSION = BoussinesqParams(ra=1e30)

both_models = pytest.mark.parametrize("hydrostatic", (False, True))


def configure(scheme, hydrostatic, shape=SHAPE, **switches):
    return BoussinesqConfig(shape, hydrostatic=hydrostatic, scalar_scheme=scheme, momentum_scheme=scheme, **switches)


def heights(config):
    return ((np.arange(config.shape[0]) + .5) * config.spacing[0])[:, None, None]


@both_models
@pytest.mark.parametrize("scheme", SCHEMES)
def test_energy_closes(scheme, hydrostatic):
    config = configure(scheme, hydrostatic)
    state, params = random_state(config), BoussinesqParams(ra=1e4)
    rate = tendency(state, config, params)
    kinetic = sum(np.mean(a * da) for a, da in ((state.u, rate.u), (state.v, rate.v)))
    if not hydrostatic:
        kinetic += np.sum(state.w * rate.w) / state.b.size
    terms = rate.ledger
    assert abs(kinetic - (terms.work - terms.friction - terms.scheme_loss)) < 1e-13 * abs(terms.work) + 1e-14


@both_models
@pytest.mark.parametrize("scheme, limiter", [(scheme, None) for scheme in SCHEMES] + [("upwind3", "monotone")])
def test_buoyancy_work_is_the_potential_energy_lost(scheme, limiter, hydrostatic):
    config = configure(scheme, hydrostatic, limiter=limiter)
    rate = tendency(random_state(config), config, NO_DIFFUSION)
    potential_energy_rate = -np.mean(rate.b * heights(config))
    assert abs(potential_energy_rate + rate.ledger.work) < 1e-12 * abs(rate.ledger.work)


@both_models
def test_the_rest_of_the_potential_energy_is_the_potential_source(hydrostatic):
    config = configure("upwind3", hydrostatic)
    rate = tendency(random_state(config), config, BoussinesqParams(ra=1e4))
    potential_energy_rate = -np.mean(rate.b * heights(config))
    assert abs(potential_energy_rate + rate.ledger.work - rate.ledger.potential_source) < 1e-13


@both_models
def test_second_order_centred_faces_lose_nothing(hydrostatic):
    config = configure("centred2", hydrostatic)
    rate = tendency(random_state(config), config, BoussinesqParams(ra=1e4))
    assert abs(rate.ledger.scheme_loss) < 1e-14


@both_models
@pytest.mark.parametrize("scheme", UPWIND)
def test_upwind_faces_dissipate(scheme, hydrostatic):
    """On noise only: in smooth flow the loss of the higher-order schemes can have either sign."""
    config = configure(scheme, hydrostatic)
    rate = tendency(random_state(config), config, BoussinesqParams(ra=1e4))
    assert rate.ledger.scheme_loss > 0


@both_models
@pytest.mark.parametrize("scheme", SCHEMES)
def test_heat_changes_only_through_the_plates(scheme, hydrostatic):
    config = configure(scheme, hydrostatic)
    rate = tendency(random_state(config), config, BoussinesqParams(ra=1e4))
    assert abs(np.mean(rate.b) - (rate.ledger.heat_lower - rate.ledger.heat_upper)) < 1e-13


@both_models
@pytest.mark.parametrize("scheme", SCHEMES)
def test_plane_of_symmetry(scheme, hydrostatic):
    """Swapping x and y swaps u and v: no direction is preferred."""
    config = configure(scheme, hydrostatic, shape=(8, 6, 6))
    params = BoussinesqParams(ra=1e4)

    def swap(s):
        u, v, w, b, q = (np.swapaxes(a, -1, -2) for a in s[:5])
        return s._replace(u=v, v=u, w=w, b=b, q=q)

    state = random_state(config)
    rate, swapped = tendency(state, config, params), swap(tendency(swap(state), config, params))
    for name, a, b in zip(rate._fields[:5], rate, swapped):
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-13, err_msg=name)
    np.testing.assert_allclose(swapped.ledger, rate.ledger, rtol=0, atol=1e-13)


@both_models
def test_conduction_is_at_rest(hydrostatic):
    config = configure("upwind3", hydrostatic)
    params = BoussinesqParams(ra=1e4, pr=4.)
    zero = random_state(config)
    b = .5 - heights(config) + np.zeros(SHAPE)
    rate = tendency(zero._replace(u=0 * zero.u, v=0 * zero.v, w=0 * zero.w, b=b), config, params)
    for name, a in zip(rate._fields[:5], rate):
        np.testing.assert_allclose(a, 0, atol=1e-13, err_msg=name)
    kappa = 1 / 200                                              # 1/sqrt(Ra Pr)
    np.testing.assert_allclose([rate.ledger.heat_lower, rate.ledger.heat_upper], kappa, rtol=1e-12)


@pytest.mark.parametrize("slip, friction", (((False, False), 32 / 50), ((True, False), 16 / 50), ((True, True), 0)))
def test_only_no_slip_plates_hold_the_wind(slip, friction):
    """A wind of 1 everywhere: each no-slip plate takes nu / (dz / 2) = 16 nu, with nu = sqrt(Pr/Ra) = 1/50."""
    config = configure("upwind3", False, slip=slip)
    zero = random_state(config)
    state = zero._replace(u=1 + 0 * zero.u, v=0 * zero.v, w=0 * zero.w, b=0 * zero.b)
    rate = tendency(state, config, BoussinesqParams(ra=1e4, pr=4.))
    np.testing.assert_allclose(rate.ledger.friction, friction, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(np.mean(rate.u), -friction, rtol=1e-12, atol=1e-14)


def test_energies_are_box_means():
    config = configure("upwind3", False)
    zero = random_state(config)
    w = np.zeros_like(zero.w)
    w[3] = 2.                      # one level of w counts as one cell in depth, an eighth of the box
    state = zero._replace(u=1 + 0 * zero.u, v=0 * zero.v, w=w, b=0 * zero.b + 1)
    assert kinetic_energy(state, config) == pytest.approx(.5 * (1 + 4 / 8), rel=1e-14)
    assert kinetic_energy(state, configure("upwind3", True)) == pytest.approx(.5, rel=1e-14)
    assert potential_energy(state, config) == pytest.approx(-.5, rel=1e-14)


@pytest.mark.parametrize("switch, name", (({"moist": True}, "moist"), ({"lower": "bulk"}, "lower")))
def test_switches_that_do_nothing_yet_are_refused(switch, name):
    config = configure("upwind3", False, **switch)
    with pytest.raises(NotImplementedError, match=name):
        tendency(random_state(config), config, NO_DIFFUSION)
