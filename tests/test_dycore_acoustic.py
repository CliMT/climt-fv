"""The step with acoustic sub-steps: sound at rest, budgets and the agreement with the explicit step."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.dycore import acoustic
from climt_fv.dycore.budgets import totals
from climt_fv.dycore.cases.slice import hill
from climt_fv.dycore.config import DycoreConfig, face_mean
from climt_fv.dycore.energy import balanced_heights
from climt_fv.dycore.model import max_stable_dt, run, step, tendency
from climt_fv.dycore.motion import divergence
from climt_fv.dycore.thermo import mixture, pressure_temperature, sigma
from climt_fv.integrate import ws_rk3
from climt_fv.planet import Planet
from tests.dycore_helpers import held_source, resting_state, rough_state
from tests.dycore_modes import Modes, climts_layers, stage_terms
from tests.test_dycore_model import overturned

PLANET = Planet.earth()
EQUAL = np.linspace(1e3, 1e5, 11)       # 10 layers of equal mass
SIX_CELLS = 2 * np.pi / 6               # a wave 6 cells long

on_all_lattices = pytest.mark.parametrize("shape, lattice", [((4, 1, 6), "squares"), ((4, 4, 5), "squares"),
                                                             ((4, 4, 5), "hexagons")])
layers_of = pytest.mark.parametrize("layers", (EQUAL, climts_layers()), ids=("equal", "climt"))


def fields(state):
    return [*state.wind, state.mass, state.entropy, *state.water, state.z, state.w]


def explicit_limit(state, config, safety=.8):
    return max_stable_dt(state, replace(config, n_acoustic=None), PLANET, safety=safety)


def advance(state, config, column, dt, steps, sources=None):
    for _ in range(steps):
        state, _ = step(state, config, PLANET, column, dt, sources)
    return state


# ------------------------------------------------------------------ small disturbances to air at rest


@layers_of
def test_the_sub_steps_hold_all_of_sound_at_rest(layers):
    """No term is slow at rest: a short sub-step moves as the whole rate says, and the stage's state has no weight."""
    modes = Modes(layers, 1e3, off_centring=0.)
    rate, one = modes.rate(SIX_CELLS), np.eye(5 * modes.nz)
    errors = []
    for dtau in (1e-2, 1e-3):
        own, from_stage = modes.sub_step(SIX_CELLS, dtau)
        errors.append(np.abs((own - one) / dtau - rate).max() / np.abs(rate).max())
        weight = np.abs(from_stage).max() / np.abs(own - one).max()
        print(f"dtau {dtau}: error of the rate {errors[-1]:.2e}, weight of the stage {weight:.2e}")
        assert weight < 1e-6
    assert errors[1] < errors[0] / 5
    assert errors[1] < 1e-2


def step_less_its_sub_steps(layers):
    """The largest difference between a step of 6 s at rest and its four sub-steps, relative."""
    modes = Modes(layers, 1e3)
    whole = modes.step(SIX_CELLS, 6., 4)
    four = np.linalg.matrix_power(modes.sub_step(SIX_CELLS, 1.5)[0], 4)
    error = np.abs(whole - four).max() / np.abs(four).max()
    print(f"a step less its sub-steps: {error:.2e}")
    return error


@layers_of
def test_a_step_at_rest_is_its_sub_steps(layers):
    assert step_less_its_sub_steps(layers) < 1e-5


def test_without_the_heat_of_the_exchange_a_step_at_rest_is_not_its_sub_steps(monkeypatch):
    """Negative control: the heat of the departures is left out of the sub-steps, so that all heat is held over a
    stage."""
    monkeypatch.setattr(acoustic, "_returned_heat", lambda frozen, fluxes, lattice: 0 * frozen.state.mass)
    assert step_less_its_sub_steps(EQUAL) > 1e-2


# ------------------------------------------------------------------ one sub-step


@on_all_lattices
@pytest.mark.parametrize("in_balance", (True, False))
def test_the_sub_steps_hold_the_whole_rate_of_still_air(shape, lattice, in_balance):
    """Over hills and with water: a short sub-step moves departures from still air as the derivative of the whole
    tendency says, by central differences. The horizontal pressures do not balance. Two things are held over the stage
    on purpose: the face mass under the pressure force and, if the columns are out of balance, the heat of the lift."""
    config = DycoreConfig(shape, 2e3, lattice, scalar_scheme="centred2", momentum_scheme="centred2", limiter=None,
                          n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    other, _ = rough_state(config, PLANET, 2, hills=100., seed=5)
    if in_balance:
        state = state._replace(z=balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET, column))
    state = state._replace(wind=tuple(0 * u for u in state.wind), w=0 * state.w)
    departure = tree_map(lambda a, b: a - b, other, state)
    size, dtau = 1e-4, 1e-5

    def rates(sign):
        s = tree_map(lambda a, b: a + sign * size * b, state, departure)
        rate, _ = tendency(s, config, PLANET, column)
        return rate._replace(wind=tuple(face_mean(s.mass, shift) * a
                                        for a, shift in zip(rate.wind, config.geometry.shifts)))

    want = tree_map(lambda a, b: (a - b) / (2 * size), rates(1), rates(-1))
    slow, frozen = stage_terms(state, config, PLANET, column)
    moved, _ = acoustic.sub_step(other, slow, frozen, dtau, config, PLANET, column)
    got = tree_map(lambda new, old, held: (new - old) / dtau - held, moved, other, slow)
    got = got._replace(wind=tuple(m * a for m, a in zip(frozen.parts.fluxes.face_mass, got.wind)))
    errors = tree_map(lambda a, b: np.abs(a - b).max() / np.abs(b).max(), got, want)
    print("errors", errors)
    if not in_balance:
        errors = errors._replace(entropy=0.)
    assert max(fields(errors)) < 1e-4


@on_all_lattices
def test_a_sub_step_has_the_fluxes_and_the_heat_of_its_wind(shape, lattice):
    """With face values that do not depend on the wind, the fluxes and their heat are linear in it. So a sub-step that
    finds another wind than the stage's must return what the whole tendency has at that wind. The column is in balance:
    only the heat of a lift is held over the stage."""
    config = DycoreConfig(shape, 2e3, lattice, scalar_scheme="centred2", momentum_scheme="centred2", limiter=None,
                          n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    state = state._replace(z=balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET, column))
    other = state._replace(wind=rough_state(config, PLANET, 2, seed=5)[0].wind)
    slow, frozen = stage_terms(state, config, PLANET, column)
    _, moved = acoustic.sub_step(other, slow, frozen, 0., config, PLANET, column)
    _, heat = tendency(other, config, PLANET, column)
    _, of_other = stage_terms(other, config, PLANET, column)
    for got, want, before in [(moved.heat, heat, frozen.heat),
                              *zip(moved.across, of_other.parts.fluxes.across, frozen.parts.fluxes.across)]:
        assert np.abs(want - before).max() > .1 * np.abs(want).max()
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-11 * np.abs(want).max())


@on_all_lattices
def test_a_sub_step_can_be_taken_back(shape, lattice):
    """Without off-centring and damping a sub-step is symmetric in time: one of -dtau undoes it. So its error in the
    energy does not grow with what happens between the sub-steps, such as condensation (docs/acoustic_substeps.md,
    section 5)."""
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4, off_centring=0., sound_damping=0.)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    start, _ = rough_state(config, PLANET, 2, hills=100., seed=5)
    slow, frozen = stage_terms(state, config, PLANET, column)
    dtau = explicit_limit(state, config)
    there, _ = acoustic.sub_step(start, slow, frozen, dtau, config, PLANET, column)
    back, _ = acoustic.sub_step(there, slow, frozen, -dtau, config, PLANET, column)
    for a, b, c in zip(fields(back), fields(start), fields(there), strict=True):
        moved = np.abs(c - b).max()
        assert moved > 0
        assert np.abs(a - b).max() < 1e-10 * moved


@on_all_lattices
def test_the_pressure_of_the_departures_pushes_no_net_momentum(shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2)          # flat ground
    other, _ = rough_state(config, PLANET, 2, seed=5)
    _, frozen = stage_terms(state, config, PLANET, column)
    departure = tree_map(lambda a, b: a - b, other, state)
    p = [pressure_temperature(s.mass, s.entropy, s.water, s.z[:-1] - s.z[1:], PLANET)[0] for s in (other, state)]
    pushes = acoustic.wind_departure(frozen, departure, p[0] - p[1], config, PLANET, column)
    for push, face_mass in zip(pushes, frozen.parts.fluxes.face_mass, strict=True):
        force = face_mass * push
        assert np.abs(force).max() > 0
        assert abs(force.sum()) < 1e-13 * np.abs(force).sum()


# ------------------------------------------------------------------ the step


@on_all_lattices
@pytest.mark.parametrize("off_centring, damping", ((0., 0.), (.1, 0.), (.1, .05)))
def test_short_split_steps_approach_explicit_ones(shape, lattice, off_centring, damping):
    """The sub-steps are symmetric in time, so a split step differs from an explicit one by the third order of the step:
    8 times less at half of it. Off-centring leaves the second order in the heights and w, 4 times less, and damping
    leaves it in the winds."""
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4, off_centring=off_centring, sound_damping=damping)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    dt = explicit_limit(state, config, safety=1.) / 16
    differences = []
    for h in (dt, dt / 2):
        split, explicit = [step(state, c, PLANET, column, h)[0] for c in (config, replace(config, n_acoustic=None))]
        differences.append([np.abs(a - b).max() for a, b in zip(fields(split), fields(explicit), strict=True)])
    ratios = np.divide(*differences)
    print("differences fall by", ratios.round(2))
    winds = len(config.geometry.shifts)
    third = np.ones(ratios.size, bool)
    third[:winds], third[-2:] = damping == 0, off_centring == 0
    assert ratios[third].min() > 6
    assert ratios.min() > 3.5


@on_all_lattices
def test_mass_and_water_are_exact(shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    source = held_source(state)
    dt = 2 * explicit_limit(state, config)
    end = advance(state, config, column, dt, 50, source)
    before, after = totals(state, config, PLANET, column), totals(end, config, PLANET, column)
    for name, got, was, rate in [("mass", after.mass, before.mass, source.mass),
                                 *zip(("vapour", "condensate"), after.water, before.water, source.water)]:
        brought = 50 * dt * np.mean(np.sum(rate, axis=0))
        print(f"{name}: relative error {abs(got - was - brought) / was:.1e}")
        assert abs(brought) > 1e-6 * was, name
        assert abs(got - was - brought) < 1e-13 * was, name


def test_momentum_changes_only_by_the_mass_that_the_departures_move():
    """Over flat ground. The sub-steps move mass with the wind's departure from the stage's, but the advection of
    momentum is held over the stage: this mass arrives without the momentum that it had. Over a step the change is
    small, third order in the step, and so is the part of it that has other causes."""
    config = DycoreConfig((4, 4, 5), 2e3, "hexagons", n_acoustic=4)
    state, column = rough_state(config, PLANET, 1)

    def momentum(wind, mass):
        return np.array([(face_mean(mass, shift) * u).sum() for u, shift in zip(wind, config.geometry.shifts)])

    size = momentum([np.abs(u) for u in state.wind], state.mass).sum()
    longest = max_stable_dt(state, config, PLANET, column=column)
    changes, rests = [], []
    for dt in (longest / 8, longest / 16):
        stages = []

        def rhs(stage):
            slow, frozen = stage_terms(stage, config, PLANET, column)
            stages.append((stage, slow))
            return slow, frozen

        new, _ = ws_rk3(state, rhs, dt, n_substeps=4,
                        fast_step=lambda *given: acoustic.sub_step(*given, config, PLANET, column))
        stepped, _ = step(state, config, PLANET, column, dt)
        for a, b in zip(fields(new), fields(stepped), strict=True):
            np.testing.assert_array_equal(a, b)
        last, slow = stages[-1]
        by_departures = momentum(last.wind, new.mass - state.mass - dt * slow.mass) / size
        change = (momentum(new.wind, new.mass) - momentum(state.wind, state.mass)) / size
        changes.append(np.abs(change).max())
        rests.append(np.abs(change - by_departures).max())
        print(f"step of {dt:.2f} s: momentum changes by {changes[-1]:.2e} of the sum of mass x |wind|, {rests[-1]:.2e} "
              "of it not by the departures' mass")
    print(f"half the step: the change falls by {changes[0] / changes[1]:.2f}, the rest by {rests[0] / rests[1]:.1f}")
    assert rests[0] / rests[1] > 6      # third order: 8 in the limit
    assert changes[0] < 1e-6            # measured for this state: 2.3e-7
    assert changes[0] / changes[1] > 6


@on_all_lattices
def test_uniform_water_stays_uniform(shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4)
    dry, column = rough_state(config, PLANET, 0, hills=100.)
    p, T = pressure_temperature(dry.mass, dry.entropy, (), dry.z[:-1] - dry.z[1:], PLANET)
    water = (.3 * dry.mass,)
    # as warm as it takes to have the pressure of the dry air at the same heights
    T = T * PLANET.r_dry / mixture(dry.mass, water, PLANET)[0]
    state = dry._replace(entropy=dry.mass * sigma(T, p, dry.mass, water, PLANET), water=water)
    end = advance(state, config, column, 2 * explicit_limit(state, config), 20)
    assert np.abs(end.mass / state.mass - 1).max() > 1e-3
    print(f"largest error {np.abs(end.water[0] / (.3 * end.mass) - 1).max():.1e}")
    np.testing.assert_allclose(end.water[0], .3 * end.mass, rtol=1e-13)


@on_all_lattices
def test_the_returned_flux_moves_the_mass(shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    dt = 2 * explicit_limit(state, config)
    new, moved = ws_rk3(state, lambda stage: stage_terms(stage, config, PLANET, column), dt, n_substeps=4,
                        fast_step=lambda *given: acoustic.sub_step(*given, config, PLANET, column))
    stepped, returned = step(state, config, PLANET, column, dt)
    for a, b in zip(fields(new), fields(stepped), strict=True):
        np.testing.assert_array_equal(a, b)
    assert returned == pytest.approx(moved.heat.sum(axis=0).mean(), rel=1e-13)
    change = (new.mass - state.mass).sum(axis=0)
    brought = -dt * divergence(moved.across, config.geometry).sum(axis=0)
    terms = state.mass.sum(axis=0).max()
    print(f"error {np.abs(change - brought).max() / terms:.1e} of the terms, {np.abs(change).max() / terms:.1e} moved")
    assert np.abs(change).max() > 1e-4 * terms
    np.testing.assert_allclose(change, brought, rtol=0, atol=1e-13 * terms)


def test_x_and_y_are_alike():
    config = DycoreConfig((4, 4, 5), 2e3, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)

    def turned(s):
        s = tree_map(lambda c: np.swapaxes(c, 1, 2), s)
        return s._replace(wind=s.wind[::-1])

    dt = 2 * explicit_limit(state, config)
    want = turned(advance(state, config, column, dt, 10))
    got = advance(turned(state), replace(config, shape=(4, 5, 4)), column, dt, 10)
    for a, b in zip(fields(got), fields(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * np.abs(b).max())


def test_rest_over_a_hill_stays():
    config, planet, column, state = hill(10)
    config = replace(config, n_acoustic=4)
    largest = 0.
    for _ in range(20):
        state, _ = step(state, config, planet, column, 6.)
        largest = max(largest, np.abs(state.wind[0]).max())
    print(f"largest wind {largest:.3f} m/s")
    assert largest < .70        # the bar of the explicit step, tests/test_dycore_gates.py


@pytest.mark.parametrize("end", (0, -1), ids=("lid", "ground"))
def test_the_limiter_keeps_a_dry_layer_nearly_dry(end):
    """The sub-steps change the mass and its fluxes after the limited face values are fixed, so the bound is not that
    of the limiter alone. A dry layer at the lid or the ground, at the longest step, still stays dry to round-off
    without damping, and to 4e-7 with it."""
    without, limited, damped = [overturned(limiter, end, 0., .01, n_acoustic=4, sound_damping=damping)
                                for limiter, damping in ((None, 0.), ("monotone", 0.), ("monotone", .05))]
    print(f"lowest mass fraction of vapour: without a limiter {without.min():.3e}, monotone {limited.min():.3e}")
    assert without.min() < -1e-4                        # the test can fail
    print(f"monotone with damping {damped.min():.3e}")
    assert limited.min() > -1e-16
    assert damped.min() > -1e-6
    assert np.abs(limited[-1][end]).max() > 1e-4        # moist air did arrive there


# ------------------------------------------------------------------ how long the step may be


def largest_sound(state):
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    R, cp = mixture(state.mass, state.water, PLANET)
    return np.sqrt(cp / (cp - R) * R * T).max()


def exchange_per_mass(state, config, shares):
    """The largest share of a layer's mass that the flux between two layers carries in a second."""
    across = [face_mean(state.mass, shift) * u for u, shift in zip(state.wind, config.geometry.shifts)]
    lost = divergence(across, config.geometry)
    down = -np.cumsum(lost - shares * lost.sum(axis=0), axis=0)[:-1]
    return (np.abs(down) / np.minimum(state.mass[1:], state.mass[:-1])).max()


@pytest.mark.parametrize("shape, lattice, inverse_squares", [((4, 1, 6), "squares", 1.),
                                                             ((4, 4, 6), "squares", 2.),
                                                             ((4, 6, 6), "hexagons", 1.5)])
def test_the_limit_with_sub_steps(shape, lattice, inverse_squares):
    """w does not count. Without the column, each layer's share is that of the box's mass. The damping of sound counts
    with 2 sub-steps, and with 4 only where it is strong."""
    explicit = DycoreConfig(shape, 2e3, lattice)
    state, column = rough_state(explicit, PLANET, 2, hills=100.)
    of_the_box = state.mass.sum(axis=(1, 2), keepdims=True) / state.mass.sum()
    sound, wind = largest_sound(state), max(np.abs(u).max() for u in state.wind)
    for n, damping, longest in ((2, 0., 2.), (2, .05, 2 / 1.1**.5), (4, .05, 2.8), (4, 1., 4 / 3**.5)):
        config = replace(explicit, n_acoustic=n, sound_damping=damping)
        limits = []
        for given, shares in ((column, column.shares), (None, of_the_box)):
            along = (sound + wind) * np.sqrt(inverse_squares) / 2e3 / longest
            down = exchange_per_mass(state, config, shares)
            assert down > .01 * along       # the exchange counts
            want = 1 / (along + down)
            limits.append(max_stable_dt(state, config, PLANET, safety=1., column=given))
            assert limits[-1] == pytest.approx(want, rel=1e-13)
            assert max_stable_dt(state, config, PLANET, column=given) == pytest.approx(.8 * want, rel=1e-13)
        assert abs(limits[0] / limits[1] - 1) > 1e-6
    # the explicit step does not read the column
    assert max_stable_dt(state, explicit, PLANET, column="none") == max_stable_dt(state, explicit, PLANET)


@pytest.mark.parametrize("spacing, times", [(1e3, 50.), (1e4, 500.)])
def test_thin_layers_no_longer_limit_the_step(spacing, times):
    modes = Modes(climts_layers(), spacing, wind=20.)
    config = replace(modes.config, n_acoustic=4)
    split = max_stable_dt(modes.state, config, PLANET, column=modes.column)
    explicit = max_stable_dt(modes.state, modes.config, PLANET)
    print(f"cells of {spacing:g} m: {split:.3g} s, {split / explicit:.0f} times the explicit {explicit:.3g} s")
    assert split > times * explicit


def test_more_sub_steps_do_not_lengthen_the_step():
    config = DycoreConfig((4, 4, 5), 2e3, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    four, twelve = [max_stable_dt(state, replace(config, n_acoustic=n), PLANET, column=column) for n in (4, 12)]
    assert four == twelve


def test_exchange_between_layers_shortens_the_step():
    """An overturning wind of 200 m/s, as in ``tests.test_dycore_model.overturned``."""
    config = DycoreConfig((10, 1, 12), 2e3, n_acoustic=4)
    nz, _, nx = config.shape
    state, column = resting_state(config, PLANET)
    x, height = np.arange(nx) / nx, ((np.arange(nz) + .5) / nz)[:, None, None]
    state = state._replace(wind=(200. * np.cos(np.pi * height) * np.sin(2 * np.pi * x) + 0 * state.mass,))
    along = (largest_sound(state) + np.abs(state.wind[0]).max()) / 2e3 / 2.8
    down = exchange_per_mass(state, config, column.shares)
    limit = max_stable_dt(state, config, PLANET, safety=1., column=column)
    print(f"sound and wind alone {1 / along:.3g} s, with the exchange {limit:.3g} s")
    assert limit == pytest.approx(1 / (along + down), rel=1e-13)
    assert limit < .8 / along


def test_run_refuses_a_longer_step():
    """The message names the call that gives its number, with the column, and both numbers."""
    config = DycoreConfig((4, 3, 5), 2e3, n_acoustic=4)
    state, column = rough_state(config, PLANET, 2)
    limit = max_stable_dt(state, config, PLANET, safety=1., column=column)
    with pytest.raises(ValueError) as error:
        run(state, config, PLANET, column, 1.01 * limit, 1)
    assert "max_stable_dt(state, config, planet, safety=1, column=column)" in str(error.value)
    assert f"= {limit:.6g} s" in str(error.value) and f"dt <= {.8 * limit:.6g} s" in str(error.value)
    run(state, config, PLANET, column, .8 * limit, 1)
