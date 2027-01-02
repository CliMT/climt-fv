"""The dry Boussinesq tendency: it converges to the analytic rates, its energy and heat budgets close for every scheme,
and it prefers no direction.

The budgets alone do not test advection and diffusion: friction and the loss to the scheme are computed from the terms
that enter the tendency, so a wrong term closes them too."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv import Transport
from climt_fv.benard import (
    BoussinesqConfig,
    BoussinesqParams,
    kinetic_energy,
    max_stable_dt,
    potential_energy,
    project,
    tendency,
)
from tests.benard_helpers import random_state

SCHEMES = ("centred2", "centred4", "upwind1", "upwind3", "upwind5", "weno5z", "stable2")
UPWIND = ("upwind1", "upwind3", "upwind5", "weno5z")
SHAPE = (8, 6, 10)
NO_DIFFUSION = BoussinesqParams(ra=1e30)

both_models = pytest.mark.parametrize("hydrostatic", (False, True))


def configure(scheme, hydrostatic, shape=SHAPE, **switches):
    return BoussinesqConfig(shape, hydrostatic=hydrostatic, scalar_scheme=scheme, momentum_scheme=scheme, **switches)


def heights(config):
    return ((np.arange(config.shape[0]) + .5) * config.spacing[0])[:, None, None]


def cell_errors(plane, hydrostatic, refine):
    """Largest error of each rate for a convection cell in a vertical plane, carried along by a uniform wind of 1.

    With x along the plane, y across it and k one wave in the box, on free-slip plates with b = 0:

        u = 1 + pi sin(kx) cos(pi z)    w = -k cos(kx) sin(pi z)    v = sin(kx) cos(pi z)    b = sin(kx) sin(pi z)

    The wind has no divergence, and the cell advects itself by (pi² k sin(kx) cos(kx), pi k² sin(pi z) cos(pi z)) in
    (x, z), a gradient that the pressure removes. The rest of the rates is the uniform wind's advection, friction or
    diffusion at the rate nu or kappa times k² + pi², the cell's advection of v, and what the pressure leaves of the
    force b, a cell of the same shape: k²/(k² + pi²) of b on w, or k²/pi² if hydrostatic."""
    size = (2., 1.5)
    nz, ny, nx = (8 * refine, 6 * refine, 10 * refine)
    config = configure("centred2", hydrostatic, shape=(nz, ny, nx), size=size, slip=(True, True))
    params = BoussinesqParams(ra=100., pr=4., b_lower=0., b_upper=0.)
    nu, kappa = .2, .05
    k = 2 * np.pi / size["xy".index(plane)]
    decay = k**2 + np.pi**2
    n, d = (nx, config.spacing[2]) if plane == "x" else (ny, config.spacing[1])
    shape = (1, 1, n) if plane == "x" else (1, n, 1)
    face, centre = ((k * d * (np.arange(n) + shift)).reshape(shape) for shift in (0., .5))
    z, level = np.pi * heights(config), (np.pi * np.arange(nz + 1) / nz)[:, None, None]
    sin, cos, full = np.sin, np.cos, np.ones(config.shape)
    lift = 1 / np.pi**2 if hydrostatic else 1 / decay

    along = (1 + np.pi * sin(face) * cos(z)) * full
    across = sin(centre) * cos(z) * full
    w = -k * cos(centre) * sin(level) * np.ones((nz + 1, ny, nx))
    w[[0, -1]] = 0
    b = sin(centre) * sin(z) * full
    expected = {
        "along": -np.pi * k * cos(face) * cos(z) - nu * decay * np.pi * sin(face) * cos(z)
        + lift * np.pi * k * cos(face) * cos(z),
        "across": -k * cos(centre) * cos(z) - np.pi * k * sin(centre) * cos(centre) - nu * decay * across,
        "w": -k**2 * sin(centre) * sin(level) + nu * decay * k * cos(centre) * sin(level)
        + lift * k**2 * sin(centre) * sin(level),
        "b": -k * cos(centre) * sin(z) - kappa * decay * b}

    u, v = (along, across) if plane == "x" else (across, along)
    zero = random_state(config)
    u, v, w = project(u, v, w, config)                           # removes the O(dx²) divergence of the sampled wind
    rate = tendency(zero._replace(u=u, v=v, w=w, b=b), config, params)
    got = dict(zip(("along", "across") if plane == "x" else ("across", "along"), (rate.u, rate.v)), w=rate.w, b=rate.b)
    return {name: np.max(abs(got[name] - expected[name])) / np.max(abs(expected[name])) for name in expected}


@both_models
@pytest.mark.parametrize("plane", ("x", "y"))
def test_rates_converge_to_those_of_a_carried_cell(plane, hydrostatic):
    """Every term of the four equations but the diffusion across the plane, which the other plane covers."""
    coarse, fine = (cell_errors(plane, hydrostatic, refine) for refine in (2, 4))
    for name in coarse:
        assert fine[name] < .03 and 3.5 < coarse[name] / fine[name] < 4.5, (name, coarse[name], fine[name])


@both_models
def test_the_momentum_scheme_acts_on_the_winds_only(hydrostatic):
    state, params = random_state(configure("upwind3", hydrostatic)), BoussinesqParams(ra=1e4)
    base = BoussinesqConfig(SHAPE, hydrostatic=hydrostatic)
    rate, other = (tendency(state, c, params) for c in (base, replace(base, momentum_scheme="upwind5")))
    np.testing.assert_array_equal(other.b, rate.b)
    for a, c in ((rate.u, other.u), (rate.v, other.v), (rate.w, other.w)):
        assert np.max(abs(a - c)) > 1e-3 * np.max(abs(a))


@both_models
@pytest.mark.parametrize("switch", ({"scalar_scheme": "upwind5"}, {"limiter": "monotone"}))
def test_the_scalar_switches_act_on_b_only(switch, hydrostatic):
    """The buoyancy force changes the rates of the winds, but not the kinetic energy their own advection takes out."""
    state, params = random_state(configure("upwind3", hydrostatic)), BoussinesqParams(ra=1e4)
    base = BoussinesqConfig(SHAPE, hydrostatic=hydrostatic)
    rate, other = (tendency(state, c, params) for c in (base, replace(base, **switch)))
    assert np.max(abs(rate.b - other.b)) > 1e-3 * np.max(abs(rate.b))
    assert other.ledger.scheme_loss == rate.ledger.scheme_loss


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
    # potential_source is conduction at kappa = 1e-15, which counts when the work of the noise is near 0. The floor is
    # the round-off of the mean, whose terms z d(w b)/dz are of order 10.
    lost = rate.ledger.work - rate.ledger.potential_source
    assert abs(potential_energy_rate + lost) < 1e-12 * abs(rate.ledger.work) + 2e-15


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


@pytest.mark.parametrize("slip", ((False, False), (True, False), (False, True), (True, True)))
def test_only_no_slip_plates_hold_the_wind(slip):
    """A uniform wind is slowed next to the no-slip plates only, at the rate 2 nu/dz², with nu = sqrt(Pr/Ra) = 1/50."""
    config = configure("upwind3", False, slip=slip)
    zero = random_state(config)
    state = zero._replace(u=1 + 0 * zero.u, v=2 + 0 * zero.v, w=0 * zero.w, b=0 * zero.b)
    rate = tendency(state, config, BoussinesqParams(ra=1e4, pr=4.))
    slowing = np.zeros((8, 1, 1))
    slowing[[0, -1], 0, 0] = [0. if free else 2 * 8**2 / 50 for free in slip]
    np.testing.assert_allclose(rate.u, -slowing + 0 * zero.u, atol=1e-13)
    np.testing.assert_allclose(rate.v, -2 * slowing + 0 * zero.v, atol=1e-13)
    np.testing.assert_allclose(rate.ledger.friction, (1 + 2**2) * np.mean(slowing), rtol=1e-12, atol=1e-14)


def test_energies_are_box_means():
    config = configure("upwind3", False)
    zero = random_state(config)
    w = np.zeros_like(zero.w)
    w[3] = 2.                      # one level of w counts as one cell in depth, an eighth of the box
    state = zero._replace(u=1 + 0 * zero.u, v=0 * zero.v, w=w, b=0 * zero.b + 1)
    assert kinetic_energy(state, config) == pytest.approx(.5 * (1 + 4 / 8), rel=1e-14)
    assert kinetic_energy(state, configure("upwind3", True)) == pytest.approx(.5, rel=1e-14)
    assert potential_energy(state, config) == pytest.approx(-.5, rel=1e-14)


def test_the_step_of_stable2_is_that_of_first_order():
    """Where its jump is clipped to the plain one it is "upwind1", which RK3 takes less far than the others."""
    config = configure("upwind3", False)
    dt = {name: max_stable_dt(replace(config, momentum=Transport(name, None)), NO_DIFFUSION)
          for name in ("upwind1", "upwind3", "stable2")}
    assert dt["stable2"] == dt["upwind1"] < dt["upwind3"]
