"""The Boussinesq box with vapour, rain and a bulk flux at the lower plate (Vallis, Parker and Tobias 2019).

The ledger is computed from the arrays that enter the tendency, so closed budgets alone would accept a wrong source. The
first tests compare each source with its formula, written out here."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.benard import (
    BoussinesqConfig,
    BoussinesqParams,
    budget,
    cases,
    kinetic_energy,
    max_stable_dt,
    run,
    saturation,
    step,
    tendency,
)
from tests.benard_helpers import on_jax, random_state

SCHEMES = ("centred2", "centred4", "upwind1", "upwind3", "upwind5", "weno5z", "stable2")
SHAPE = (8, 6, 10)
RAINY = BoussinesqParams(ra=1e4, b_lower=0., b_upper=.2, q_lower=1., q_upper=np.exp(-3.), gamma=.38, alpha=3., beta=1.2,
                         tau=.05, exchange=.02)

both_models = pytest.mark.parametrize("hydrostatic", (False, True))
every_scheme = pytest.mark.parametrize("scheme", SCHEMES)
both_plates = pytest.mark.parametrize("lower", ("plate", "bulk"))


def heights(config):
    return ((np.arange(config.shape[0]) + .5) / config.shape[0])[:, None, None]


def configure(scheme="upwind3", hydrostatic=False, **switches):
    return BoussinesqConfig(SHAPE, hydrostatic=hydrostatic, scalar_scheme=scheme, momentum_scheme=scheme, moist=True,
                            **switches)


def cloudy_state(config):
    """A random wind, and noise in b and q that leaves about half of the cells supersaturated."""
    state = random_state(config)
    b = .1 * state.b
    noise = np.random.default_rng(5).standard_normal(config.shape)
    return state._replace(b=b, q=np.exp(3 * (b - 1.2 * heights(config))) * (1 + .3 * noise))


def at_rest(config, b, q):
    zero = random_state(config)
    return zero._replace(u=0 * zero.u, v=0 * zero.v, w=0 * zero.w, b=b + 0 * zero.b, q=q + 0 * zero.b)


def column(ra, gamma, levels, **changes):
    """``cases.rainy`` as one column without the disturbance, which therefore stays at rest."""
    config, params, state = cases.rainy(ra, gamma, levels=levels, **changes)
    line = params.b_lower + (params.b_upper - params.b_lower) * heights(config)
    still = state._replace(b=line, **{name: getattr(state, name)[..., :1] for name in "uvwq"})
    return replace(config, shape=(levels, 1, 1)), params, still


def gained(before, after):
    return type(before.ledger)(*(b - a for a, b in zip(before.ledger, after.ledger)))


# Each source against its formula

def test_rain_leaves_where_the_air_is_supersaturated():
    config = configure()
    z = heights(config)
    b = .1 * np.random.default_rng(1).standard_normal(SHAPE)
    q_s = np.exp(3 * (b - 1.2 * z))
    excess = .1 * np.random.default_rng(2).standard_normal(SHAPE)
    np.testing.assert_allclose(saturation(b, config, RAINY), q_s, rtol=1e-14)
    rate = tendency(at_rest(config, b, q_s + excess), config, RAINY._replace(ra=1e30))
    rain = np.where(excess > 0, excess, 0) / .05
    assert 0 < np.sum(rain > 0) < rain.size
    np.testing.assert_allclose(rate.q, -rain, atol=1e-11)
    np.testing.assert_allclose(rate.b, .38 * rain, atol=1e-11)
    assert rate.ledger.rain == pytest.approx(np.mean(rain), rel=1e-11)


def test_the_bulk_flux_replaces_diffusion_at_the_lower_plate():
    """Uniform air of b = -0.3 and q = 0.2, never saturated: the plate at 0 and 1 warms and moistens the lowest level at
    the rate exchange * difference / dz. The upper plate has the values of the air, so nothing passes there."""
    config = configure(lower="bulk")
    params = RAINY._replace(alpha=0., b_upper=-.3, q_upper=.2)    # saturation is 1
    rate = tendency(at_rest(config, -.3, .2), config, params)
    expected = np.zeros((8, 1, 1))
    expected[0] = .02 * 8
    np.testing.assert_allclose(rate.b, .3 * expected + np.zeros(SHAPE), atol=1e-14)
    np.testing.assert_allclose(rate.q, .8 * expected + np.zeros(SHAPE), atol=1e-14)
    np.testing.assert_allclose([rate.ledger.heat_lower, rate.ledger.vapour_lower], [.02 * .3, .02 * .8], rtol=1e-13)
    np.testing.assert_allclose([rate.ledger.heat_upper, rate.ledger.vapour_upper], 0, atol=1e-15)


@both_models
def test_the_bulk_flux_of_dry_air_carries_heat_only(hydrostatic):
    config = replace(configure(lower="bulk", hydrostatic=hydrostatic), moist=False)
    rate = tendency(at_rest(config, -.3, .2), config, RAINY._replace(b_upper=-.3))
    np.testing.assert_allclose(rate.b[0], .02 * .3 * 8, rtol=1e-13)
    assert not np.any(rate.q) and rate.ledger.vapour_lower == 0


@both_models
@both_plates
@pytest.mark.parametrize("limiter", (None, "monotone"))
def test_vapour_moves_as_b_does(limiter, lower, hydrostatic):
    """The same field in b and q, with the same plate values and no rain, has the same rate. The rates of b are checked
    in tests/test_benard_dry.py."""
    config = configure("upwind5", hydrostatic, limiter=limiter, lower=lower)
    state = random_state(config)
    state = state._replace(b=.1 * state.b, q=.1 * state.b)
    params = RAINY._replace(alpha=0., b_lower=.5, b_upper=-.2, q_lower=.5, q_upper=-.2)    # saturation is 1
    rate = tendency(state, config, params)
    assert np.max(abs(rate.q)) > .1
    np.testing.assert_array_equal(rate.q, rate.b)


@both_models
def test_the_positive_limiter_acts_on_vapour_only(hydrostatic):
    """b has no sign: limited so, it would be first order wherever it is negative."""
    config = configure(hydrostatic=hydrostatic)
    state = cloudy_state(config)
    free, limited = (tendency(state, replace(config, limiter=limiter), RAINY) for limiter in (None, "positive"))
    for name in "uvwb":
        np.testing.assert_array_equal(getattr(limited, name), getattr(free, name), err_msg=name)
    assert np.max(abs(limited.q - free.q)) > 1e-3 * np.max(abs(free.q))
    monotone = tendency(state, replace(config, limiter="monotone"), RAINY)
    assert np.max(abs(monotone.b - free.b)) > 1e-3 * np.max(abs(free.b))


# Budgets

@both_models
@both_plates
@every_scheme
def test_budgets_close_at_an_instant(scheme, lower, hydrostatic):
    config = configure(scheme, hydrostatic, lower=lower)
    state = cloudy_state(config)
    rate = tendency(state, config, RAINY)
    terms = rate.ledger
    assert terms.rain > .1 and abs(terms.vapour_lower) > 1e-3
    assert abs(np.mean(rate.q) - (terms.vapour_lower - terms.vapour_upper - terms.rain)) < 1e-13
    assert abs(np.mean(rate.b) - (terms.heat_lower - terms.heat_upper + .38 * terms.rain)) < 1e-13
    kinetic = sum(np.sum(a * da) for a, da in list(zip(state, rate))[:2 if hydrostatic else 3]) / state.b.size
    assert abs(kinetic - (terms.work - terms.friction - terms.scheme_loss)) < 1e-13
    potential = -np.mean(rate.b * heights(config))
    assert abs(potential - (terms.potential_source - terms.work)) < 1e-13


@both_models
@pytest.mark.parametrize("moist", (False, True))
@pytest.mark.parametrize("backend", ("numpy", pytest.param("jax", marks=pytest.mark.jax)))
def test_budgets_close_on_one_level(backend, moist, hydrostatic):
    """Nothing moves up or down: b changes by conduction and rain, and the winds lose energy to friction and faces."""
    config = replace(configure(hydrostatic=hydrostatic, limiter="monotone"), shape=(1, 4, 6), moist=moist)
    state = cloudy_state(config)
    rate = tendency(on_jax(state) if backend == "jax" else state, config, RAINY)
    for name, a, da in zip(state._fields[:5], state, rate):
        assert da.shape == a.shape and da.dtype == np.float64, name
    terms = rate.ledger
    assert terms.work == 0 and terms.friction > 0 and terms.scheme_loss > 0 and terms.heat_lower != terms.heat_upper
    assert (terms.rain > 0) == moist and (abs(terms.vapour_lower) > 0) == moist
    assert abs(np.mean(rate.q) - (terms.vapour_lower - terms.vapour_upper - terms.rain)) < 1e-13
    assert abs(np.mean(rate.b) - (terms.heat_lower - terms.heat_upper + .38 * terms.rain)) < 1e-13
    kinetic = (np.sum(state.u * rate.u) + np.sum(state.v * rate.v)) / state.b.size
    assert abs(kinetic + terms.friction + terms.scheme_loss) < 1e-13
    assert not np.any(rate.w)
    assert abs(-np.mean(rate.b * heights(config)) - terms.potential_source) < 1e-13


@both_plates
@pytest.mark.parametrize("scheme", [pytest.param(s, marks=pytest.mark.slow) if s == "weno5z" else s for s in SCHEMES])
def test_water_and_static_energy_close(scheme, lower):
    config, params, state = cases.rainy(2e6, .38, scheme=scheme, lower=lower)
    dt = max_stable_dt(config, params)
    after = run(state, config, params, dt, 200).state
    terms, time = gained(state, after), 200 * dt
    water, heat = np.mean(after.q) - np.mean(state.q), np.mean(after.b) - np.mean(state.b)
    assert terms.rain > 1e-3 and abs(water) > 1e-3 and np.max(abs(after.w)) > .01
    assert abs(water - (terms.vapour_lower - terms.vapour_upper - terms.rain)) < 1e-13
    # b + gamma q changes through the plates only
    through = terms.heat_lower - terms.heat_upper + .38 * (terms.vapour_lower - terms.vapour_upper)
    assert abs(heat + .38 * water - through) < 1e-13
    known = budget(state, after, config, params, time)
    assert abs(known["unexplained_water"]) < 1e-13 and abs(known["unexplained_heat"]) < 1e-13
    assert abs(known["unexplained_energy"]) < .05 * terms.work


@both_models
def test_no_moisture_is_the_dry_model(hydrostatic):
    dry, _, state = cases.box(1e5, cells=8, hydrostatic=hydrostatic)
    moist, params = replace(dry, moist=True), BoussinesqParams(ra=1e5, gamma=.38)           # saturation is 1
    expected, got = (run(state, config, params, .02, 20).state for config in (dry, moist))
    for name in ("u", "v", "w", "b", "q"):
        np.testing.assert_array_equal(getattr(got, name), getattr(expected, name), err_msg=name)
    assert np.max(abs(got.w)) > 1e-3
    dry_terms, moist_terms = (budget(state, after, config, params, .4)
                              for after, config in ((expected, dry), (got, moist)))
    assert moist_terms["nusselt_lower"] == dry_terms["nusselt_lower"]


def test_the_nusselt_numbers_of_dry_air_count_the_difference_between_the_plates():
    """The same flow with b doubled, in units of time shorter by sqrt(2) and with nu and kappa to match."""
    config, params, state = cases.box(1e4, cells=6)
    terms = budget(state, run(state, config, params, .02, 20).state, config, params, .4)
    shorter = 2**-.5
    double = params._replace(b_lower=1., b_upper=-1., ra=params.ra / 2)
    scaled = budget(state, run(state._replace(b=2 * state.b), config, double, .02 * shorter, 20).state, config, double,
                    .4 * shorter)
    for name in ("nusselt_lower", "nusselt_upper", "nusselt_work", "nusselt_friction"):
        assert scaled[name] == pytest.approx(terms[name], rel=1e-11), name


def test_the_nusselt_numbers_of_a_bulk_surface_at_rest():
    """m = b + gamma q lies on the steady line, so that it stays there whatever the rain does. The drop across the lower
    plate, flux/exchange, takes up part of m_lower - m_upper, and the Nusselt numbers are not 1."""
    config, params, state = column(1e3, .38, 8, lower="bulk")
    kappa, exchange, dz = 1e3**-.5, params.exchange, 1 / 8
    m_lower, m_upper = (b + .38 * q for b, q in ((params.b_lower, params.q_lower), (params.b_upper, params.q_upper)))
    flux = (m_lower - m_upper) / (1 / exchange + (1 - dz / 2) / kappa)
    m = m_lower - flux / exchange - flux / kappa * (heights(config) - dz / 2)
    state = state._replace(b=m - .38 * state.q)
    dt = max_stable_dt(config, params)
    terms = budget(state, run(state, config, params, dt, 10).state, config, params, 10 * dt)
    expected = 1 / (kappa / exchange + 1 - dz / 2)
    assert expected == pytest.approx(.39704, abs=5e-6)
    for name in ("nusselt_lower", "nusselt_upper"):
        assert terms[name] == pytest.approx(expected, rel=1e-12), name


# The time step

def test_condensation_time_limits_the_step():
    config, params, state = cases.rainy(2e6, .38)
    with pytest.raises(ValueError, match="tau"):
        run(state, config, params, 3 * params.tau, 1)
    advective = max_stable_dt(config, params._replace(tau=1.), safety=1.)
    with pytest.raises(ValueError) as error:                      # tau = 0.05 allows this one
        run(state, config, params, 1.01 * advective, 1)
    assert "tau" not in str(error.value) and "advection" in str(error.value)


@pytest.mark.parametrize("ra", (100., 300., 1e3))
def test_a_step_inside_the_limit_settles(ra):
    """Rain warms the air and so raises saturation: the excess of q decays at (1 + alpha gamma q_s)/tau, not at 1/tau,
    and diffusion, on the same negative real axis, adds its rate to that. Above the limit q jumps across saturation at
    every step, which no budget and no guard would show."""
    tau = .005 if ra == 1e3 else .05
    config, params, state = column(ra, .38, 8, tau=tau)
    diffusion = 4 * ra**-.5 * 8**2                                # nu = kappa, and only z has more than one cell
    limit = 2.5 / (diffusion + (1 + 3 * .38) / tau)
    assert max_stable_dt(config, params, safety=1.) == pytest.approx(limit, rel=1e-14)
    for dt in (1.01 * limit, 2.49 * tau):
        with pytest.raises(ValueError, match="tau"):
            run(state, config, params, dt, 1)

    def jump(dt):
        """Second difference in time of q: a slow drift hardly has one."""
        before = state
        for _ in range(300):
            before = step(before, config, params, dt)
        middle = step(before, config, params, dt)
        after = step(middle, config, params, dt)
        assert after.ledger.rain > before.ledger.rain
        return np.max(abs(after.q - 2 * middle.q + before.q))

    run(state, config, params, .97 * limit, 1)
    assert jump(.97 * limit) < 1e-6
    assert jump(1.3 * limit) > 1e-4


def test_supersaturated_start_rains_out():
    """q starts above the values on the plates, for which max_stable_dt does not answer. Here q stays below 1.5, and
    saturation below q where it rains, so that the limit is safe with 1.5 in place of the plate values: 2.5 over the sum
    of the rates of diffusion and of condensation, (1 + 1.5 alpha gamma)/tau, is 0.0461. The step is 0.02."""
    config, params, state = cases.rainy(1e12, .38)
    b = .2 * heights(config) + 0 * state.b                        # without the disturbance, so that nothing moves
    state = state._replace(b=b, q=1.5 * saturation(b, config, params))
    dt = .4 * params.tau
    diffusion = 4 * 1e12**-.5 * (24**2 + 24**2)                   # nu = kappa, in square cells
    limit = 2.5 / (diffusion + (1 + 1.5 * params.alpha * params.gamma) / params.tau)
    assert limit == pytest.approx(.04612, abs=5e-6) and dt == pytest.approx(.02) and dt < limit
    after = run(state, config, params, dt, 25).state              # 10 tau
    assert np.max(after.q / saturation(after.b, config, params)) < 1.01
    assert after.ledger.rain > .05
    terms = budget(state, after, config, params, 10 * params.tau)
    assert abs(terms["unexplained_water"]) < 1e-13 and abs(terms["unexplained_heat"]) < 1e-13


# The case

def test_the_rainy_start():
    config, params, state = cases.rainy(2e6, .19, levels=8, aspect=3, tau=.1, slip=(False, True), scheme="upwind5",
                                        hydrostatic=True)
    assert config == BoussinesqConfig((8, 1, 24), size=(3., 1.), hydrostatic=True, scalar_scheme="upwind5",
                                      momentum_scheme="upwind5", moist=True, slip=(False, True))
    assert params == BoussinesqParams(ra=2e6, b_lower=0., b_upper=pytest.approx(.2), q_lower=1., q_upper=np.exp(-3.),
                                      gamma=.19, alpha=3., beta=1.2, tau=.1, exchange=0.)
    z = heights(config)
    noise = np.random.default_rng(0).standard_normal((8, 1, 24))
    np.testing.assert_allclose(state.b, .2 * z + .3 * np.sin(np.pi * z) * noise, atol=1e-14)
    capped = np.minimum(1 + (np.exp(-3.) - 1) * z, np.exp(3 * (.2 - 1.2) * z))
    np.testing.assert_allclose(state.q, capped + 0 * noise, atol=1e-14)
    assert not any(np.any(a) for a in (state.u, state.v, state.w, *state.ledger))
    config, params, _ = cases.rainy(2e6, .19, lower="bulk")
    assert config == BoussinesqConfig((24, 1, 96), size=(4., 1.), moist=True, lower="bulk")
    assert params.exchange == .02


def test_another_seed_is_another_rainy_start():
    first, same, other = (cases.rainy(2e6, .38, levels=8, **seed)[2] for seed in ({}, {"seed": 0}, {"seed": 1}))
    np.testing.assert_array_equal(same.b, first.b)
    z = heights(cases.rainy(2e6, .38, levels=8)[0])
    noise = np.random.default_rng(1).standard_normal((8, 1, 32))
    np.testing.assert_allclose(other.b, .2 * z + .3 * np.sin(np.pi * z) * noise, atol=1e-14)


def test_the_rainy_start_with_one_wave():
    config, params, state = cases.rainy(2e6, .19, beta=1.1, wavenumber=2.68)
    assert config.shape == (24, 1, 56) and config.size[0] == pytest.approx(2 * np.pi / 2.68)
    wave = np.fft.rfft(state.b[:, 0], axis=-1) / 56
    z = heights(config)[:, 0, 0]
    np.testing.assert_allclose(wave[:, 0], .1 * z, atol=1e-14)
    np.testing.assert_allclose(2 * abs(wave[:, 1]), .1 * np.sin(np.pi * z), atol=1e-14)
    np.testing.assert_allclose(wave[:, 2:], 0, atol=1e-14)


# Runs against exact and published results

@pytest.mark.slow
@pytest.mark.jax
def test_rest_state_is_a_straight_line():
    config, params, state = column(1e3, .19, 32)
    dt = max_stable_dt(config, params)
    steps = int(np.ceil(400 / dt))
    before = run(on_jax(state), config, params, 400 / steps, steps).state
    lower, upper = .19, .2 + .19 * np.exp(-3.)
    line = lower + (upper - lower) * heights(config)
    assert np.max(abs(before.b + .19 * before.q - line)) < 1e-10
    after = run(before, config, params, dt, 100).state
    assert gained(before, after).rain > 0
    terms = budget(before, after, config, params, 100 * dt)
    assert set(terms) == {"unexplained_energy", "unexplained_heat", "unexplained_water", "nusselt_lower",
                          "nusselt_upper"}
    for name in ("nusselt_lower", "nusselt_upper"):
        assert abs(terms[name] - 1) < 1e-8, name


def moist_growth(ra, levels=24, dt=1.25e-3, scheme="centred2"):
    """Growth rates over t = 50 to 55 and 55 to 60 of one wave of 1e-8 in b on the state at rest, which is spun up as a
    single column for 120 time units at Ra 1e3 and 20 at ``ra``. dt must stay below ``max_stable_dt``, about 1.5 tau."""
    case = {"gamma": .19, "beta": 1.1, "tau": 1e-3, "levels": levels, "slip": (False, True), "scheme": scheme}
    single, params, still = column(ra, **case)
    config, _, state = cases.rainy(ra, wavenumber=2.68, **case)

    def advance(state, config, params, time):
        return run(state, config, params, dt, round(time / dt), check_every=2000).state

    rest = advance(advance(on_jax(still), single, params._replace(ra=1e3), 120.), single, params, 20.)
    x = (np.arange(config.shape[2]) + .5) / config.shape[2]
    wave = 1e-8 * np.cos(2 * np.pi * x) * np.sin(np.pi * heights(config))
    now = on_jax(state)._replace(b=rest.b + wave, q=rest.q + 0 * wave)
    energies = []
    for time in (50., 5., 5.):
        now = advance(now, config, params, time)
        energies.append(float(kinetic_energy(now, config)))
    return np.diff(np.log(energies)) / 2 / 5


@pytest.mark.slow
@pytest.mark.jax
def test_moist_onset_matches_the_published_one():
    """The halves of the window agree, so that a run whose condensation oscillates cannot pass.

    Centred faces without a limiter, as in the other comparisons with linear theory: the face value of an upwind scheme
    jumps where w changes sign, so the buoyancy force of a small wave is not proportional to it, however small.

    The growth rate is curved in Ra, so the zero of the straight line between two of them lies too high: by linear
    theory, 181 between 1.4e4 and 1.8e4 and 26 between the two used here. On 24 levels the zero is at 15583, 0.1 %
    below the published 1.56e4; the tolerance is 0.5 %."""
    numbers = (1.5e4, 1.65e4)
    rates = [moist_growth(ra) for ra in numbers]
    for first, second in rates:
        assert abs(second / first - 1) < 1e-3
    below, above = (np.mean(pair) for pair in rates)
    assert below < 0 < above
    critical = np.interp(0., (below, above), numbers)
    assert abs(critical / cases.REFERENCES["moist_critical_ra"].value - 1) < .005


@pytest.mark.slow
@pytest.mark.jax
def test_published_case_is_stable_as_printed():
    """gamma = 0.19 is the value printed by Vallis, Parker and Tobias (2019); Oishi and Brown (2025, appendix B) found
    that the published runs were effectively at 0.293. At 0.19 the kinetic energy decays, from 3e-6 at t = 200 to 2e-7
    at t = 250; that of the convecting run varies between 3e-5 and 4e-4."""
    energy = {}
    for gamma in (.19, .38):
        config, params, now = cases.rainy(2e6, gamma)
        now, dt = on_jax(now), max_stable_dt(config, params)
        for time, span in ((200, 200.), (250, 50.)):
            steps = int(np.ceil(span / dt))
            now = run(now, config, params, span / steps, steps).state
            energy[gamma, time] = float(kinetic_energy(now, config))
    assert energy[.19, 250] < .5 * energy[.19, 200]
    assert energy[.19, 250] < 1e-6
    assert energy[.38, 250] > 1e-5
