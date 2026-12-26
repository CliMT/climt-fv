"""The hydrostatic model on the sphere on NumPy: its rates against the prototype's, its budgets, water that stays
positive, flow over the poles and what it refuses. Design:
docs/superpowers/specs/2026-12-25-hydrostatic-sphere-design.md."""

from pathlib import Path

import numpy as np
import pytest

from climt_fv.dycore.cases import sphere as cases
from climt_fv.dycore.sphere import (
    SphereColumn, SphereConfig, SphereState, air, from_winds, max_stable_dt, rows_of, run, step, tendency, totals,
    winds)
from tests.dycore_sphere_helpers import PLANET, energy_rate, random_state

# ------------------------------------------------------------------ against the prototype


@pytest.mark.parametrize("name, water, options", [
    ("dry", 0, {}), ("moist", 2, {}), ("centred", 1, dict(upwind=0., scalar_scheme="centred2", limiter=None)),
    ("limited", 1, dict(limiter="monotone"))])
def test_rates_are_the_prototypes(name, water, options):
    """The fixture is made by golden.py in docs/superpowers/specs/evidence/2026-12-25-hydrostatic-sphere."""
    with np.load(Path(__file__).parent / "golden/dycore_sphere.npz") as data:
        golden = {key[len(name) + 1:]: data[key] for key in data.files if key.startswith(f"{name}.")}

    def fields(kind):
        return SphereState(*(golden[f"{kind}.{field}"] for field in SphereState._fields[:4]),
                           tuple(golden[f"{kind}.water{n}"] for n in range(water)))

    state, column = fields("state"), SphereColumn(1e4, golden["shares"], golden["ground"])
    room = tuple(w / 2e4 for w in state.water)
    rates, report = tendency(state, SphereConfig(5, 8, 10, **options), PLANET, column, room=room)
    wanted = fields("rate")
    for got, want in zip((*rates[:4], *rates.water, report.heat), (*wanted[:4], *wanted.water, golden["heat"])):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())


# ------------------------------------------------------------------ budgets


OPTIONS = [dict(), dict(upwind=0., scalar_scheme="centred2", limiter=None), dict(limiter="monotone"),
           dict(limiter="colella_sekora")]


@pytest.mark.parametrize("water", [0, 1, 2])
@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_budgets_in_space(options, water):
    """Energy, angular momentum less the ground's torque, mass and water, with the outflow of many cells cut."""
    config, state, column = random_state(water=water, **options)
    room = tuple(w / 2e4 for w in state.water)
    rates, report = tendency(state, config, PLANET, column, room=room)
    area = rows_of(config, PLANET).area
    if water and config.limiters[1]:
        free, _ = tendency(state, config, PLANET, column)
        assert abs(rates.water[0] - free.water[0]).max() > .1 * room[0].max() and (rates.water[0] >= -room[0]).all()
    whole, size = energy_rate(state, rates, config, column)
    assert abs(whole) < 1e-13 * size
    turned = rates.angular_momentum * area
    assert abs(turned.sum() - report.torque) < 1e-13 * abs(turned).sum()
    for rate in (rates.mass, *rates.water):
        assert abs((rate * area).sum()) < 1e-13 * abs(rate * area).sum()


def test_energy_rate_is_the_rate_of_the_total_and_leaks_without_the_heat():
    """The chain rule of ``energy_rate`` against differences of ``totals``, where energy is not conserved."""
    config, state, column = random_state(water=2)
    rates, _ = tendency(state, config, PLANET, column, return_heat=False)

    def energy(t):
        moved = SphereState(*(q + t * d for q, d in zip(state[:4], rates[:4])),
                            tuple(q + t * d for q, d in zip(state.water, rates.water)))
        total = totals(moved, config, PLANET, column)
        return total.kinetic + total.rest

    leak, size = energy_rate(state, rates, config, column)
    assert abs((energy(.1) - energy(-.1)) / .2 - leak) < 1e-6 * size
    assert abs(leak) > 1e-6 * size          # negative control


def test_layers_keep_their_shares():
    """The mass of a column changes in the fixed shares, so layers started on the coordinate stay on it."""
    config, state, column = random_state()
    rates, _ = tendency(state, config, PLANET, column)
    np.testing.assert_allclose(rates.mass, column.shares * rates.mass.sum(axis=0), atol=1e-14 * abs(rates.mass).max())


def test_uniform_composition_stays():
    config, state, column = random_state(water=1, limiter="monotone")
    state = state._replace(water=(.01 * state.mass,))
    rates, _ = tendency(state, config, PLANET, column)
    np.testing.assert_allclose(rates.water[0], .01 * rates.mass, atol=1e-13 * abs(rates.mass).max())


def test_steps_keep_mass_and_angular_momentum_over_flat_ground():
    config, state, column = random_state(wind=5.)
    column = column._replace(ground=0.)
    dt = max_stable_dt(state, config, PLANET, column)
    start = totals(state, config, PLANET, column)
    end = totals(run(state, config, PLANET, column, dt, 5).state, config, PLANET, column)
    assert abs(end.mass / start.mass - 1) < 1e-14
    size = PLANET.omega * PLANET.radius**2 * start.mass
    assert abs(end.wind + end.rotation - start.wind - start.rotation) < 1e-14 * size


def test_energy_changes_at_the_third_order_of_the_step():
    """Over one hour of the baroclinic wave with a strong push. Measured: a factor of 6.9."""
    config, planet, column, state = cases.baroclinic_wave(12, 10, bump=10.)
    first, change = totals(state, config, planet, column), []
    for dt, steps in ((600., 6), (300., 12)):
        last = totals(run(state, config, planet, column, dt, steps).state, config, planet, column)
        change.append(abs(last.kinetic + last.rest - first.kinetic - first.rest))
    assert change[0] / change[1] > 6


def test_mass_changes_by_the_reports_fluxes():
    config, state, column = random_state(wind=5.)
    new, report = step(state, config, PLANET, column, 100.)
    out = np.roll(report.F, -1, -1) - report.F + np.diff(report.G, axis=-2)
    change = -out / rows_of(config, PLANET).area - np.diff(report.down, axis=0)
    np.testing.assert_allclose(new.mass - state.mass, 100. * change, atol=1e-13 * state.mass.max())


def test_winds_and_temperature_come_back():
    config, state, column = random_state(water=2)
    u, v = winds(state, config, PLANET)
    T = air(state, PLANET, column).T
    again = from_winds(state.mass, u, v, T, state.water, config, PLANET, column)
    for a, b in zip((*again[:4], *again.water), (*state[:4], *state.water)):
        np.testing.assert_allclose(a, b, atol=1e-12 * abs(b).max())


# ------------------------------------------------------------------ flow over the poles


def test_wind_over_the_poles_is_not_pushed():
    """Rigid rotation about an axis in the equator's plane, u = -W sin(lat) sin(lon), v = -W cos(lon), over a planet
    that does not turn. With the same pressure everywhere the exact acceleration is the gradient of half the wind's
    square. What is left over next to the poles shrinks with the grid's spacing. Measured: 0.070, 0.036, 0.018 W^2/a."""
    left, W = [], 40.
    for rows in (16, 32, 64):
        config, planet, column, state = cases.held_suarez(rows, 4, planet=cases.PLANET._replace(omega=0.))
        lat, lon = np.meshgrid(config.latitudes, config.longitudes - np.pi / config.columns, indexing="ij")
        edge, middle = np.meshgrid(config.latitude_edges, config.longitudes, indexing="ij")
        u = np.broadcast_to(-W * np.sin(lat) * np.sin(lon), config.shape)
        v = np.broadcast_to(-W * np.cos(middle), (4,) + edge.shape)
        state = from_winds(state.mass, u, v, np.full(config.shape, 280.), (), config, planet, column)
        rates, _ = tendency(state, config, planet, column)
        R, west = rows_of(config, planet).R, .5 * (state.mass + np.roll(state.mass, 1, -1))
        west_rate = .5 * (rates.mass + np.roll(rates.mass, 1, -1))
        du = (rates.angular_momentum - R * u * west_rate) / (west * R)
        exact = -W**2 * np.sin(lon) * np.cos(lon) * np.cos(lat) / planet.radius
        left.append(abs(du - exact).max() / (W**2 / planet.radius))
    print("largest false push, in W2/a:", left)
    assert left[0] > 1.6 * left[1] > 2.5 * left[2]


# ------------------------------------------------------------------ water stays positive


def patches(limiter):
    """(lowest q over 40 steps, change of the vapour's mass) of moist patches in dry air, in noisy winds near the
    longest step."""
    config, state, column = random_state(levels=6, rows=12, columns=24, wind=15., limiter=limiter)
    wet = np.random.default_rng(3).random(config.shape) < .2
    state = state._replace(water=(np.where(wet, .02 * state.mass, 0.),))
    area = rows_of(config, PLANET).area
    dt, first, lowest = float(max_stable_dt(state, config, PLANET, column)), (state.water[0] * area).sum(), 0.
    for _ in range(40):
        state, _ = step(state, config, PLANET, column, dt)
        lowest = min(lowest, (state.water[0] / state.mass).min())
    return lowest, (state.water[0] * area).sum() / first - 1


@pytest.mark.parametrize("limiter", [(None, "monotone"), "monotone", (None, "colella_sekora"),
                                     ("colella_sekora", "monotone")], ids=str)
def test_no_water_becomes_negative(limiter):
    lowest, change = patches(limiter)
    assert lowest == 0. and abs(change) < 1e-13


def test_water_becomes_negative_without_a_limiter():
    lowest, change = patches(None)
    print("lowest vapour without a limiter:", lowest)
    assert lowest < -1e-4 and abs(change) < 1e-13


def test_the_cap_on_the_outflow_leaves_smooth_water_alone():
    config, state, column = random_state(levels=6, rows=12, columns=24)
    lat, lon = np.meshgrid(config.latitudes, config.longitudes, indexing="ij")
    state = state._replace(water=(state.mass * .01 * (1 + .3 * np.cos(lat) * np.cos(lon)),))
    capped, free = [tendency(state, config, PLANET, column, room=room)[0] for room in ((state.water[0] / 600.,), None)]
    np.testing.assert_array_equal(capped.water[0], free.water[0])
    np.testing.assert_array_equal(capped.entropy, free.entropy)


@pytest.mark.parametrize("wind", [0., 10.])
def test_vapour_a_rounding_error_below_zero_does_no_harm(wind):
    """In cells that nothing leaves, the share of the outflow that is allowed is 0/0."""
    config, planet, column, state = cases.held_suarez(8, 4)
    u = np.full(config.shape, wind)
    T, water = np.full(config.shape, 280.), (0 * u - 1e-20,)
    state = from_winds(state.mass, u, 0 * u[:, 1:], T, water, config, planet, column)
    new, _ = step(state, config, planet, column, 300.)
    assert all(np.isfinite(q).all() for q in (*new[:4], *new.water)) and abs(new.water[0]).max() < 1e-18


# ------------------------------------------------------------------ what is refused


@pytest.mark.parametrize("change", [
    dict(columns=13), dict(levels=3), dict(rows=2), dict(upwind=2.), dict(limiter="none"),
    dict(limiter=("positive", None)), dict(scalar_scheme="upwind4"), dict(scalar_scheme="weno5js"),
    dict(lat_cut=0.)], ids=str)
def test_bad_settings_are_refused_by_name(change):
    name, = change
    with pytest.raises(ValueError, match=name):
        SphereConfig(**{**dict(levels=6, rows=10, columns=12), **change})


def test_columns_are_twice_the_rows_unless_given():
    config = SphereConfig(6, 10)
    assert config.shape == (6, 10, 20) and hash(config) == hash(SphereConfig(6, 10, 20))


@pytest.mark.parametrize("name", ["mass", "angular_momentum", "v", "entropy", "water[0]", "column.shares",
                                  "column.ground"])
def test_shapes_that_do_not_fit_are_refused(name):
    config, state, column = random_state(water=1)
    if name.startswith("column."):
        field = name.split(".")[1]
        column = column._replace(**{field: getattr(column, field)[1:]})
    elif name == "water[0]":
        state = state._replace(water=(state.water[0][1:],))
    else:
        state = state._replace(**{name: getattr(state, name)[:, 1:]})
    for call in (lambda: tendency(state, config, PLANET, column), lambda: run(state, config, PLANET, column, 1., 1)):
        with pytest.raises(ValueError, match=name.replace("[", r"\[") + r" has shape .* needs \("):
            call()


def test_three_waters_are_refused():
    config, state, column = random_state(water=2)
    with pytest.raises(ValueError, match="3 waters"):
        tendency(state._replace(water=(*state.water, state.water[0])), config, PLANET, column)


def test_run_refuses_a_step_beyond_the_limit_and_names_the_step_that_fails():
    config, state, column = random_state(wind=5.)
    limit = max_stable_dt(state, config, PLANET, column, safety=1.)
    with pytest.raises(ValueError, match="exceeds the stability limit"):
        run(state, config, PLANET, column, 1.01 * limit, 1)
    with pytest.raises(ValueError, match="dt must be > 0"):
        run(state, config, PLANET, column, 0., 1)
    with pytest.raises(FloatingPointError, match="step 0: the initial state"):
        run(state._replace(mass=0 * state.mass), config, PLANET, column, 1., 1)

    def empties(state, dt, *model):
        return state._replace(mass=0 * state.mass)
    with pytest.raises(FloatingPointError, match="step 2: a field"):
        run(state, config, PLANET, column, .5 * limit, 4, forcing=empties, check_every=2)


def test_forcing_acts_after_every_step_and_snapshots_are_taken():
    config, state, column = random_state(wind=5.)

    def stops_v(state, dt, *model):
        return state._replace(v=0 * state.v)
    out = run(state, config, PLANET, column, 60., 4, forcing=stops_v, save_every=2, snapshot=lambda s: (s.v, s.mass))
    assert not out.snapshots[0].any() and out.snapshots[1].shape == (2, *config.shape)
    np.testing.assert_array_equal(out.snapshots[1][-1], out.state.mass)
    assert out.flux.heat.shape == config.shape
