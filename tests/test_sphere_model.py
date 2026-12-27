"""Shallow water on the sphere: budgets, rest, steady flow over the poles, steps, runs and what they refuse."""

import numpy as np
import pytest

from climt_fv.filters import polar_filter
from climt_fv.shallow_water import cases
from climt_fv.shallow_water.sphere import (
    SphereConfig, energy, from_winds, max_stable_dt, potential_enstrophy, run, step, tendency, total_angular_momentum,
    vorticity, winds)
from tests.sphere_helpers import PLANET, closure, random_state


def _area(config, planet):
    return planet.radius**2 * np.cos(config.latitudes)[:, None] * np.pi / config.rows * 2 * np.pi / config.columns


def test_winds_come_back():
    config, state, _ = random_state()
    u, v = winds(state, config, PLANET)
    again = from_winds(state.h, u, v, config, PLANET)
    for a, b in zip(again, state):
        np.testing.assert_allclose(a, b, rtol=1e-13)


@pytest.mark.parametrize("columns", [20, 15])
@pytest.mark.parametrize("upwind", [0., 1.])
def test_budgets(upwind, columns):
    """Volume is kept, only the ground turns the water, and the energy lost is the loss reported."""
    config, state, ground = random_state(columns=columns, upwind=upwind)
    rates, flux = tendency(state, config, PLANET, ground)
    area, (u, v) = _area(config, PLANET), winds(state, config, PLANET)
    R = PLANET.radius * np.cos(config.latitudes)[:, None]
    assert closure(area * rates.h) < 1e-13

    def u_mean(q):
        return .5 * (q + np.roll(q, 1, -1))

    # Pressure times the difference of h sums to 0 along a row; what is left is the push on the ground, by the filtered
    # depth.
    depth = polar_filter(u_mean(state.h), config.grid, lat_cut=config.lat_cut)
    ground_push = -PLANET.g0 * depth * (ground - np.roll(ground, 1, -1)) * config.columns / (2 * np.pi)
    assert closure(area * rates.angular_momentum, -area * ground_push) < 1e-13

    a = R * (u + PLANET.omega * R)
    parts = (area * (rates.angular_momentum - a * u_mean(rates.h)) * u / R, area * .5 * u**2 * u_mean(rates.h),
             .5 * (area[1:] * state.h[1:] + area[:-1] * state.h[:-1]) * v * rates.v,
             .25 * v**2 * (area[1:] * rates.h[1:] + area[:-1] * rates.h[:-1]),
             area * PLANET.g0 * (state.h + ground) * rates.h)
    assert closure(*parts, flux.removed) < 1e-13


def test_short_waves_of_the_depth_do_not_move_beside_a_pole():
    """The filter holds the flux of the depth, not only the winds: in a uniform wind along a row a short wave of the
    depth changes the depth by sigma of ``filters.polar_filter`` times what it would without the filter (issue 33)."""
    config = SphereConfig(36, 72)
    wave = np.cos(2 * np.pi * 30 * np.arange(72) / 72)
    h = 1000. * (1 + .1 * wave) * np.ones((36, 1))
    _, flux = tendency(from_winds(h, 20. * np.ones((36, 72)), np.zeros((35, 72)), config, PLANET), config, PLANET)
    share = abs(np.fft.rfft(flux.x)[:, 30] / np.fft.rfft(flux.x)[:, 0])
    alone = .1 * np.cos(np.pi * 30 / 72) / 2                      # of the means of h between neighbours
    sigma = np.cos(config.latitudes) / (np.cos(config.lat_cut) * np.sin(np.pi * 30 / 72))
    np.testing.assert_allclose(share, alone * np.minimum(1, sigma), rtol=1e-10)


def test_diagnostics_of_rigid_rotation():
    """Against integrals over the sphere, for a layer of uniform depth."""
    config, U, H = SphereConfig(90), 40., 1000.
    r, omega = PLANET.radius, PLANET.omega
    u = U * np.cos(config.latitudes)[:, None] * np.ones((1, config.columns))
    state = from_winds(H + 0 * u, u, np.zeros((config.rows - 1, config.columns)), config, PLANET)
    moment = 8 * np.pi / 3 * r**2 * H                       # integral of h cos^2 over the sphere
    kinetic, potential = energy(state, config, PLANET, ground=100.)
    assert kinetic == pytest.approx(.5 * U**2 * moment, rel=1e-3)
    assert potential == pytest.approx(4 * np.pi * r**2 * PLANET.g0 * H * (.5 * H + 100), rel=1e-3)
    of_winds, of_rotation = total_angular_momentum(state, config, PLANET)
    assert of_winds == pytest.approx(U * r * moment, rel=1e-3)
    assert of_rotation == pytest.approx(omega * r**2 * moment, rel=1e-3)
    zeta = vorticity(state, config, PLANET)
    np.testing.assert_allclose(zeta, 2 * U / r * np.sin(config.grid.lat_edges)[:, None] * np.ones((1, 180)), rtol=0,
                               atol=1e-3 * U / r)
    assert potential_enstrophy(state, config, PLANET) == pytest.approx(
        8 * np.pi / 3 * r**2 * (U / r + omega)**2 / H, rel=1e-3)


def test_step_moves_the_depth_by_its_flux():
    config, state, ground = random_state(wind=3.)
    dt = max_stable_dt(state, config, PLANET)
    new, flux = step(state, config, PLANET, dt, ground)
    outflow = np.roll(flux.x, -1, -1) - flux.x + np.diff(flux.y, axis=0)
    np.testing.assert_allclose(new.h, state.h - dt * outflow / _area(config, PLANET), rtol=1e-13)
    assert not flux.y[[0, -1]].any()


@pytest.mark.parametrize("omega", [0., PLANET.omega])
def test_rest_over_a_mountain_stays_at_rest(omega):
    """Where the sum around a pole is 0/0."""
    planet, case = PLANET._replace(omega=omega), cases.mountain(12)
    zero = np.zeros((12, 24))
    state = from_winds(5000 - case.ground, zero, zero[1:], case.config, planet)
    end = run(state, case.config, planet, max_stable_dt(state, case.config, planet), 20, ground=case.ground).state
    u, v = winds(end, case.config, planet)
    assert max(abs(u).max(), abs(v).max()) < 1e-9
    np.testing.assert_allclose(end.h, state.h, rtol=1e-12)


@pytest.mark.parametrize("upwind", [0., 1.])
def test_flow_over_the_poles_converges(upwind):
    """Its exact tendency is 0. The old upwind term between rows doubled the error at every doubling of the rows."""
    largest = []
    for rows in (16, 32, 64, 128):
        case = cases.steady_flow(rows, over_the_poles=True, upwind=upwind)
        rates, _ = tendency(case.state, case.config, case.planet)
        mass = .5 * (case.state.h + np.roll(case.state.h, 1, -1))
        R = case.planet.radius * np.cos(case.config.latitudes)[:, None]
        a = case.state.angular_momentum / mass
        u_rate = (rates.angular_momentum - a * .5 * (rates.h + np.roll(rates.h, 1, -1))) / (mass * R)
        largest.append((abs(u_rate).max(), abs(rates.v).max()))
    largest = np.array(largest)
    assert np.all(largest[1:-1] / largest[2:] > 1.8), largest


def test_steady_flow_along_the_equator_is_exact():
    case = cases.steady_flow(16)
    dt = max_stable_dt(case.state, case.config, case.planet)
    end = run(case.state, case.config, case.planet, dt, 100).state
    assert cases.height_error(end.h, case.state.h, case.config)[2] < 1e-13


def test_restart_is_bit_for_bit():
    case = cases.mountain(12)
    options = dict(ground=case.ground)
    dt = max_stable_dt(case.state, case.config, case.planet)
    whole = run(case.state, case.config, case.planet, dt, 12, save_every=6, **options)
    half = run(case.state, case.config, case.planet, dt, 6, **options).state
    again = run(half, case.config, case.planet, dt, 6, **options).state
    for a, b, c in zip(again[:3], whole.state[:3], whole.snapshots[:3]):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(c[1], b)


# ------------------------------------------------------------------ what is refused


@pytest.mark.parametrize("options, message", [
    (dict(rows=3), "rows must be"), (dict(rows=8.5), "rows must be"), (dict(rows=8, columns=2), "columns must be"),
    (dict(rows=8, upwind=1.5), "upwind must"), (dict(rows=8, upwind=float("nan")), "upwind must"),
    (dict(rows=8, lat_cut=45.), "radians")])
def test_config_refuses(options, message):
    with pytest.raises(ValueError, match=message):
        SphereConfig(**options)


def test_shapes_that_do_not_fit():
    config, state, ground = random_state()
    dt = 1.
    with pytest.raises(ValueError, match=r"v has shape \(10, 20\).*\(9, 20\)"):
        from_winds(state.h, state.h, state.h, config, PLANET)
    with pytest.raises(ValueError, match=r"h has shape \(10, 20\).*\(12, 24\)"):
        run(state, SphereConfig(12), PLANET, dt, 1)
    with pytest.raises(ValueError, match="ground has shape"):
        run(state, config, PLANET, dt, 1, ground=ground[:, :3])


def test_run_refuses_a_long_step_and_a_dry_cell():
    config, state, _ = random_state()
    limit = max_stable_dt(state, config, PLANET, safety=1.)
    with pytest.raises(ValueError, match="stability limit"):
        run(state, config, PLANET, 1.01 * limit, 1)
    with pytest.raises(ValueError, match="dt must be > 0"):
        run(state, config, PLANET, 0., 1)
    dry = state._replace(h=np.where(np.arange(20) == 3, 0., state.h))
    with pytest.raises(FloatingPointError, match="step 0"):
        run(dry, config, PLANET, 1., 1)


def test_a_cell_that_runs_dry_stops_the_run():
    """Thin water in a wind that leaves a gap."""
    config = SphereConfig(8)
    u = 100. * np.sin(config.longitudes) * np.cos(config.latitudes)[:, None]
    state = from_winds(np.ones(u.shape), u, 0 * u[1:], config, PLANET)
    dt = max_stable_dt(state, config, PLANET)
    with pytest.raises(FloatingPointError, match=r"step \d+: .*ran dry"):
        run(state, config, PLANET, dt, 400, check_every=5)


def test_longest_step_without_a_polar_filter():
    """The filter starts at the pole, so nothing is filtered and the row next to the pole sets the step."""
    open_, narrow = SphereConfig(16, lat_cut=np.pi / 2), np.cos(SphereConfig(16).latitudes.max())
    state = cases.steady_flow(16).state
    steps = [max_stable_dt(state, config, PLANET) for config in (open_, SphereConfig(16, lat_cut=np.arccos(narrow)))]
    np.testing.assert_allclose(steps[0], steps[1], rtol=1e-12)


@pytest.mark.parametrize("depth, g0", [(500., 9.81), (500., .02)])
def test_longest_step_where_rotation_is_faster_than_gravity_waves(depth, g0):
    """On few rows, or with little gravity, the inertial oscillation sets the step."""
    config, planet = SphereConfig(8), PLANET._replace(g0=g0)
    rest = from_winds(np.full((8, 16), depth), np.zeros((8, 16)), np.zeros((7, 16)), config, planet)
    dt = max_stable_dt(rest, config, planet)
    random = np.random.default_rng(0)
    state = from_winds(rest.h, 1e-6 * random.standard_normal((8, 16)), 1e-6 * random.standard_normal((7, 16)), config,
                       planet)
    size = []
    for _ in range(60):
        state, _ = step(state, config, planet, dt)
        size.append(sum((q**2).sum() for q in winds(state, config, planet))**.5)
    assert size[-1] < 1.01 * size[29]


@pytest.mark.parametrize("rows", [4, 5, 8])
def test_short_waves_on_few_rows(rows):
    u = np.random.default_rng(0).standard_normal((rows, 2 * rows))
    assert 0 < cases.short_waves(u) < 1
