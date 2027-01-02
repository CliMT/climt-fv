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
from tests.dycore_sphere_helpers import PLANET, energy_rate, over_the_poles, random_state

FILTERS = ("winds", "fluxes")

# ------------------------------------------------------------------ against the prototype


@pytest.mark.parametrize("polar_filter", FILTERS)
@pytest.mark.parametrize("name, water, options", [
    ("dry", 0, {}), ("moist", 2, {}), ("centred", 1, dict(upwind=0., scalar_scheme="centred2", limiter=None)),
    ("limited", 1, dict(limiter="monotone"))])
def test_rates_are_the_prototypes(name, water, options, polar_filter):
    """The fixture is made by golden.py in docs/superpowers/specs/evidence/2026-12-25-hydrostatic-sphere, that of the
    filtered fluxes by golden.py in .../2026-12-27-which-grid at commit df08ac5 (branch design/hexagonal-sphere), with
    free water, on the library of commit a42edd0 with ``angular_momentum.py`` of 796ad7f."""
    file = {"winds": "dycore_sphere.npz", "fluxes": "dycore_sphere_fluxes.npz"}[polar_filter]
    with np.load(Path(__file__).parent / "golden" / file) as data:
        golden = {key[len(name) + 1:]: data[key] for key in data.files if key.startswith(f"{name}.")}

    def fields(kind):
        return SphereState(*(golden[f"{kind}.{field}"] for field in SphereState._fields[:4]),
                           tuple(golden[f"{kind}.water{n}"] for n in range(water)))

    state, column = fields("state"), SphereColumn(1e4, golden["shares"], golden["ground"])
    room = tuple(w / 2e4 for w in state.water) if polar_filter == "winds" else None
    config = SphereConfig(5, 8, 10, polar_filter=polar_filter, **options)
    rates, report = tendency(state, config, PLANET, column, room=room)
    wanted = fields("rate")
    for got, want in zip((*rates[:4], *rates.water, report.heat), (*wanted[:4], *wanted.water, golden["heat"])):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * abs(want).max())


# ------------------------------------------------------------------ budgets


OPTIONS = [dict(), dict(upwind=0., scalar_scheme="centred2", limiter=None), dict(limiter="monotone"),
           dict(limiter="colella_sekora")]


@pytest.mark.parametrize("polar_filter", FILTERS)
@pytest.mark.parametrize("water", [0, 1, 2, 3])
@pytest.mark.parametrize("options", OPTIONS, ids=str)
def test_budgets_in_space(options, water, polar_filter):
    """Energy, angular momentum less the ground's torque, mass and water, with the outflow of many cells cut."""
    config, state, column = random_state(water=water, polar_filter=polar_filter, **options)
    room = tuple(w / 2e4 for w in state.water)
    rates, report = tendency(state, config, PLANET, column, room=room)
    area = rows_of(config, PLANET).area
    if water and config.water.positive:
        free, _ = tendency(state, config, PLANET, column)
        assert abs(rates.water[0] - free.water[0]).max() > .1 * room[0].max()
        rounding = 0. if polar_filter == "winds" else 1e-13 * room[0].max()     # the mending of a row leaves some
        assert (rates.water[0] >= -room[0] - rounding).all()
    whole, size = energy_rate(state, rates, config, column)
    assert abs(whole) < 1e-13 * size
    turned = rates.angular_momentum * area
    assert abs(turned.sum() - report.torque) < 1e-13 * abs(turned).sum()
    for rate in (rates.mass, *rates.water):
        assert abs((rate * area).sum()) < 1e-13 * abs(rate * area).sum()


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_energy_rate_is_the_rate_of_the_total_and_leaks_without_the_heat(polar_filter):
    """The chain rule of ``energy_rate`` against differences of ``totals``, where energy is not conserved."""
    config, state, column = random_state(water=2, polar_filter=polar_filter)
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


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_uniform_composition_stays(polar_filter):
    config, state, column = random_state(water=1, limiter="monotone", polar_filter=polar_filter)
    state = state._replace(water=(.01 * state.mass,))
    rates, _ = tendency(state, config, PLANET, column)
    np.testing.assert_allclose(rates.water[0], .01 * rates.mass, atol=1e-13 * abs(rates.mass).max())


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_steps_keep_mass_and_angular_momentum_over_flat_ground(polar_filter):
    config, state, column = random_state(wind=5., polar_filter=polar_filter)
    column = column._replace(ground=0.)
    dt = max_stable_dt(state, config, PLANET, column)
    start = totals(state, config, PLANET, column)
    end = totals(run(state, config, PLANET, column, dt, 5).state, config, PLANET, column)
    assert abs(end.mass / start.mass - 1) < 1e-14
    size = PLANET.omega * PLANET.radius**2 * start.mass
    assert abs(end.wind + end.rotation - start.wind - start.rotation) < 1e-14 * size


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_energy_changes_at_the_third_order_of_the_step(polar_filter):
    """Over one hour of the baroclinic wave with a strong push. Measured: a factor of 6.9."""
    config, planet, column, state = cases.baroclinic_wave(12, 10, bump=10., polar_filter=polar_filter)
    first, change = totals(state, config, planet, column), []
    for dt, steps in ((600., 6), (300., 12)):
        last = totals(run(state, config, planet, column, dt, steps).state, config, planet, column)
        change.append(abs(last.kinetic + last.rest - first.kinetic - first.rest))
    assert change[0] / change[1] > 6


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_mass_changes_by_the_reports_fluxes(polar_filter):
    config, state, column = random_state(wind=5., polar_filter=polar_filter)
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


def test_a_tracer_crosses_the_poles():
    """The wind of the test above carries c = 2 + cos(lat) cos(lon), smooth and not even across the poles: a row goes on
    beyond a pole half way around. The exact rate is -W sin(lat) / a. Measured in the rows next to the poles, as a share
    of W/a: 0.016, 0.004, 0.001."""
    left, W = [], 40.
    for rows in (16, 32, 64):
        config, planet, column, state = cases.held_suarez(rows, 4, limiter=None)
        lat, lon = np.meshgrid(config.latitudes, config.longitudes, indexing="ij")
        u = np.broadcast_to(-W * np.sin(lat) * np.sin(lon - np.pi / config.columns), config.shape)
        v = np.broadcast_to(-W * np.cos(lon[1:]), (4, rows - 1, config.columns))
        c = 2 + np.cos(lat) * np.cos(lon)
        state = from_winds(state.mass, u, v, np.full(config.shape, 280.), (state.mass * c,), config, planet, column)
        rates, _ = tendency(state, config, planet, column)
        rate = (rates.water[0] - c * rates.mass) / state.mass
        left.append(abs(rate + W * np.sin(lat) / planet.radius)[:, [0, -1]].max() / (W / planet.radius))
    print("largest error next to the poles, in W/a:", left)
    assert left[0] < .02 and left[0] > 3.5 * left[1] > 12 * left[2]


# ------------------------------------------------------------------ the filter of the fluxes


def test_the_two_filters_agree_where_nothing_is_filtered():
    """With a filter that starts at the poles, the bound on the water that leaves a cell included."""
    for water in (0, 2):
        (config, state, column), (other, *_) = [random_state(water=water, lat_cut=np.pi / 2, polar_filter=name)
                                                for name in FILTERS]
        room = tuple(w / 2e4 for w in state.water)
        (want, about), (got, report) = [tendency(state, c, PLANET, column, room=room) for c in (config, other)]
        for a, b in zip((*got[:4], *got.water, report.heat), (*want[:4], *want.water, about.heat), strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * abs(b).max())
        limits = [max_stable_dt(state, c, PLANET, column) for c in (config, other)]
        assert limits[0] == pytest.approx(limits[1], rel=1e-12)


def test_wind_over_the_poles_does_not_shorten_the_step_if_the_fluxes_are_filtered():
    """120 m/s over the poles on 32 rows, 12 hours. The flow is steady, so what the winds change is error. With the
    winds filtered the step that the fluxes allow is far too long: negative control."""
    config, planet, column, state = over_the_poles(32, 120., polar_filter="fluxes")
    still = max_stable_dt(from_winds(state.mass, 0 * state.mass, 0 * state.v, air(state, planet, column).T, state.water,
                                     config, planet, column), config, planet, column, safety=1.)
    dt = max_stable_dt(state, config, planet, column, safety=1.)
    old = SphereConfig(4, 32)
    assert dt > .75 * still and max_stable_dt(state, old, planet, column, safety=1.) < .7 * dt
    steps = int(12 * 3600 / dt)
    end = run(state, config, planet, column, dt, steps).state
    change = [abs(a - b).max() for a, b in zip(winds(end, config, planet), winds(state, config, planet))]
    print(f"steps of {dt:.0f} s; largest change of u and v in 12 hours: {np.round(change, 2)} m/s")
    assert max(change) < 5.
    with np.errstate(all="ignore"):
        for _ in range(steps):
            state, _ = step(state, old, planet, column, dt)
    worst = abs(winds(state, old, planet)[0]).max()
    assert not worst < 200.             # or not a number


# ------------------------------------------------------------------ water stays positive


def patches(limiter, **options):
    """(lowest q over 40 steps, change of the vapour's mass) of moist patches in dry air, in noisy winds near the
    longest step."""
    config, state, column = random_state(levels=6, rows=12, columns=24, wind=15., limiter=limiter, **options)
    wet = np.random.default_rng(3).random(config.shape) < .2
    state = state._replace(water=(np.where(wet, .02 * state.mass, 0.),))
    area = rows_of(config, PLANET).area
    dt, first, lowest = float(max_stable_dt(state, config, PLANET, column)), (state.water[0] * area).sum(), 0.
    for _ in range(40):
        state, _ = step(state, config, PLANET, column, dt)
        lowest = min(lowest, (state.water[0] / state.mass).min())
    return lowest, (state.water[0] * area).sum() / first - 1


@pytest.mark.parametrize("polar_filter", FILTERS)
@pytest.mark.parametrize("limiter", [(None, "monotone"), "monotone", (None, "colella_sekora"),
                                     ("colella_sekora", "monotone")], ids=str)
def test_no_water_becomes_negative(limiter, polar_filter):
    lowest, change = patches(limiter, polar_filter=polar_filter)
    assert lowest == 0. and abs(change) < 1e-13


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_water_becomes_negative_without_a_limiter(polar_filter):
    lowest, change = patches(None, polar_filter=polar_filter)
    print("lowest vapour without a limiter:", lowest)
    assert lowest < -1e-4 and abs(change) < 1e-13


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_the_cap_on_the_outflow_leaves_smooth_water_alone(polar_filter):
    config, state, column = random_state(levels=6, rows=12, columns=24, polar_filter=polar_filter)
    lat, lon = np.meshgrid(config.latitudes, config.longitudes, indexing="ij")
    state = state._replace(water=(state.mass * .01 * (1 + .3 * np.cos(lat) * np.cos(lon)),))
    capped, free = [tendency(state, config, PLANET, column, room=room)[0] for room in ((state.water[0] / 600.,), None)]
    np.testing.assert_array_equal(capped.water[0], free.water[0])
    np.testing.assert_array_equal(capped.entropy, free.entropy)


@pytest.mark.parametrize("polar_filter", FILTERS)
@pytest.mark.parametrize("wind", [0., 10.])
def test_vapour_a_rounding_error_below_zero_does_no_harm(wind, polar_filter):
    """In cells that nothing leaves, the share of the outflow that is allowed is 0/0."""
    config, planet, column, state = cases.held_suarez(8, 4, polar_filter=polar_filter)
    u = np.full(config.shape, wind)
    T, water = np.full(config.shape, 280.), (0 * u - 1e-20,)
    state = from_winds(state.mass, u, 0 * u[:, 1:], T, water, config, planet, column)
    new, _ = step(state, config, planet, column, 300.)
    assert all(np.isfinite(q).all() for q in (*new[:4], *new.water)) and abs(new.water[0]).max() < 1e-18


# ------------------------------------------------------------------ what is refused


@pytest.mark.parametrize("change", [
    dict(columns=13), dict(levels=3), dict(rows=2), dict(upwind=2.), dict(limiter="none"),
    dict(limiter=("positive", None)), dict(scalar_scheme="upwind4"), dict(scalar_scheme="weno5js"),
    dict(lat_cut=0.), dict(polar_filter="mass")], ids=str)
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


def _overturning(thin):
    """(config, column, state): air that turns over at 30 m/s, with a layer of ``thin`` times the others' mass."""
    config, shares = SphereConfig(8, 16), np.ones((8, 1, 1))
    shares[4] = thin
    column = SphereColumn(1e3, shares / shares.sum(), 0.)
    mass = column.shares * 9.9e4 / PLANET.g0 * np.ones(config.shape)
    west = config.longitudes - np.pi / config.columns
    u = (30. * np.where(np.arange(8) < 4, 1., -1.)[:, None, None] * np.cos(4 * west)
         * np.cos(config.latitudes)[:, None]**4)
    p = 1e3 + PLANET.g0 * (np.cumsum(mass, 0) - .5 * mass)
    return config, column, from_winds(mass, u, np.zeros((8, 15, 32)), 300 * (p / 1e5)**.2, (), config, PLANET, column)


def test_air_that_rushes_through_a_thin_layer_shortens_the_step():
    """Without the exchange between layers in the limit it is 1770 s, and at 0.8 of that the fourth step fails."""
    config, column, state = _overturning(.01)
    limit = max_stable_dt(state, config, PLANET, column, safety=1.)
    down, mass = tendency(state, config, PLANET, column)[1].down[1:-1], state.mass
    assert limit * (abs(down) / np.minimum(mass[1:], mass[:-1])).max() < 1
    end = run(state, config, PLANET, column, limit, 60).state
    assert abs(winds(end, config, PLANET)[0]).max() < 100
    config, column, state = _overturning(1.)
    assert max_stable_dt(state, config, PLANET, column, safety=1.) > 5 * limit


def test_sinking_air_takes_the_entropy_at_the_height_of_the_interface():
    """Between the middles of two layers entropy per mass is linear in height, also where one layer is far deeper; the
    mean of the two would let waves grow in air at rest (docs/vertical_slice.md, section 3)."""
    config, column, state = _overturning(.2)
    config = SphereConfig(8, 16, scalar_scheme="centred2", limiter=None)
    rates, report = tendency(state, config, PLANET, column, return_heat=False)
    z, s = air(state, PLANET, column).z[:, 0, 0], (state.entropy / state.mass)[:, 0, 0]     # the same everywhere
    middle, between = .5 * (z[1:] + z[:-1]), np.zeros(9)
    between[1:-1] = np.interp(z[1:-1], middle[::-1], s[::-1])
    along = s[:, None, None] * (rates.mass + np.diff(report.down, axis=0))
    want = along - np.diff(report.down * between[:, None, None], axis=0)
    np.testing.assert_allclose(rates.entropy, want, rtol=0, atol=1e-12 * abs(want).max())


@pytest.mark.parametrize("polar_filter", FILTERS)
def test_the_limit_of_air_at_rest_is_the_longest_stable_step(polar_filter):
    """Not a cautious estimate: at 1.2 times the limit, which ``step`` takes, the air at rest blows up."""
    config, planet, column, state = cases.held_suarez(8, 6, polar_filter=polar_filter)
    limit = max_stable_dt(state, config, planet, column, safety=1.)
    end = run(state, config, planet, column, limit, 200).state
    assert abs(winds(end, config, planet)[0]).max() < 5
    with np.errstate(all="ignore"):
        for _ in range(200):
            state, _ = step(state, config, planet, column, 1.2 * limit)
    assert not np.isfinite(state.mass).all()


def test_a_planet_that_turns_fast_shortens_the_step():
    """Where the planet turns faster than sound crosses two cells, air swings around in circles 2 Omega times a second
    near the poles. No filter holds that back: it is the same all along a row."""
    config, still, column, state = cases.held_suarez(8, 4)
    still = still._replace(omega=0.)
    planet, zero = still._replace(omega=2e-3), np.zeros(config.shape)

    def air_with(v, planet):
        return from_winds(state.mass, zero, v, zero + 280., (), config, planet, column)

    slow, limit = (max_stable_dt(air_with(zero[:, 1:], p), config, p, column, safety=1.) for p in (still, planet))
    assert limit == pytest.approx((slow**-2 + (2 * planet.omega)**2 / 3)**-.5, rel=1e-9) and limit < .3 * slow
    start = air_with(np.random.default_rng(0).uniform(-1, 1, (4, 7, 16)), planet)
    limit = max_stable_dt(start, config, planet, column, safety=1.)
    end = run(start, config, planet, column, limit, 200).state
    assert abs(end.v).max() < 5
    with np.errstate(all="ignore"):
        for _ in range(200):
            start, _ = step(start, config, planet, column, 1.6 * limit)
    assert not abs(start.v).max() < 1e3


def test_the_scheme_of_entropy_and_water_can_shorten_the_step():
    """RK3 allows centred6 a Courant number of 1.09, less than the sqrt(3) of the winds; where sound sets the step, the
    scheme does not matter."""
    def limits(wind):
        found = []
        for scheme in ("centred2", "upwind5", "centred6"):
            config, state, column = random_state(scalar_scheme=scheme, limiter=None, wind=wind)
            found.append(max_stable_dt(state, config, PLANET, column))
        return found

    sound = limits(1.)
    assert sound[0] == sound[1] == sound[2]
    second, fifth, sixth = limits(5e4)
    assert second > fifth > sixth > .6 * second


def test_a_filter_that_starts_at_the_pole_allows_the_step_of_the_narrowest_row():
    limits = []
    for lat_cut in (np.radians(80), np.pi / 2):
        config, planet, column, state = cases.held_suarez(8, 4, lat_cut=lat_cut)
        limits.append(max_stable_dt(state, config, planet, column))
    assert limits[1] == pytest.approx(limits[0], rel=.02)


def test_shares_that_do_not_sum_to_one_are_refused():
    config, planet, column, state = cases.held_suarez(8, 4)
    with pytest.raises(ValueError, match="shares must sum to 1"):
        run(state, config, planet, column._replace(shares=2 * column.shares), 60., 1)


def test_forcing_acts_after_every_step_and_snapshots_are_taken():
    config, state, column = random_state(wind=5.)

    def stops_v(state, dt, *model):
        return state._replace(v=0 * state.v)
    out = run(state, config, PLANET, column, 60., 4, forcing=stops_v, save_every=2, snapshot=lambda s: (s.v, s.mass))
    assert not out.snapshots[0].any() and out.snapshots[1].shape == (2, *config.shape)
    np.testing.assert_array_equal(out.snapshots[1][-1], out.state.mass)
    assert out.flux.heat.shape == config.shape


def test_a_step_takes_a_list_of_tracers():
    for positive in (False, True):
        config, state, column = random_state(tracer_positive=positive)
        fields = [state.mass, 2 * state.mass]
        got = step(state._replace(tracers=fields), config, PLANET, column, 60.)[0].tracers
        np.testing.assert_array_equal(got, step(state._replace(tracers=np.stack(fields)), config, PLANET, column,
                                                60.)[0].tracers)
        assert step(state._replace(tracers=[]), config, PLANET, column, 60.)[0].tracers == []


def test_a_scheme_that_the_faces_of_the_sphere_do_not_take_is_refused():
    from climt_fv import Transport
    from climt_fv.dycore.sphere import SphereConfig

    for field in ("entropy", "water", "tracers"):
        with pytest.raises(ValueError, match="'stable2' is not for"):
            SphereConfig(levels=4, rows=8, **{field: Transport("stable2", None)})
