"""The dycore's step, run loop, time-step limit and budgets."""

import re
from dataclasses import replace

import numpy as np
import pytest

from climt_fv._xp import tree_map
from climt_fv.dycore.budgets import totals
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.energy import balanced_heights, slopes, total_energy
from climt_fv.dycore.model import max_stable_dt, run, step, step_with_forces, tendency
from climt_fv.dycore.motion import _mass_fluxes, motion
from climt_fv.dycore.sources import Forces, Sources, source_rates
from climt_fv.dycore.state import Column, DycoreState
from climt_fv.dycore.thermo import mixture, pressure_temperature, sigma
from climt_fv.planet import Planet
from tests.dycore_helpers import held_source, resting_state, rough_state

PLANET = Planet.earth()


def fields(state):
    return [*state.wind, state.mass, state.entropy, *state.water, state.z, state.w]


@pytest.mark.parametrize("lattice", ("squares", "hexagons"))
def test_mass_and_water_are_exact_over_a_run(lattice):
    config = DycoreConfig((4, 4, 5), 2e3, lattice)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    source = held_source(state)

    def processes(*args):
        return source

    dt = max_stable_dt(state, config, PLANET)
    end = run(state, config, PLANET, column, dt, 200, processes=processes).state
    before, after = totals(state, config, PLANET, column), totals(end, config, PLANET, column)
    for name, got, was, rate in [("mass", after.mass, before.mass, source.mass),
                                 *zip(("vapour", "condensate"), after.water, before.water, source.water)]:
        brought = 200 * dt * np.mean(np.sum(rate, axis=0))
        assert abs(brought) > 1e-6 * was, name
        assert abs(got - was - brought) < 1e-13 * was, name


def bubble(hydrostatic):
    """(config, state, column): a 2 K warm bubble in a neutral slice at rest, 20 layers of about 300 m."""
    config = DycoreConfig((20, 1, 20), 300., hydrostatic=hydrostatic)
    nz, _, nx = config.shape
    theta, p_top, p_ground = 300., 4.7e4, 1e5
    column = Column(p_top, np.full((nz, 1, 1), 1 / nz))
    interfaces = np.linspace(p_top, p_ground, nz + 1)[:, None, None] * np.ones((1, 1, nx))
    p = .5 * (interfaces[1:] + interfaces[:-1])
    mass = np.diff(interfaces, axis=0) / PLANET.g0
    T = theta * (p / PLANET.p_ref)**(PLANET.r_dry / PLANET.cp_dry)
    z = balanced_heights(mass, mass * sigma(T, p, mass, (), PLANET), (), 0., PLANET, column)
    x = (np.arange(nx) + .5) * config.spacing
    height = .5 * (z[1:] + z[:-1])
    r = np.sqrt((x - .5 * nx * config.spacing)**2 + (height - 1500.)**2) / 1200.
    T = T + 2. * np.cos(.5 * np.pi * np.minimum(r, 1.))**2
    entropy = mass * sigma(T, p, mass, (), PLANET)
    z = balanced_heights(mass, entropy, (), 0., PLANET, column)
    zero = np.zeros(config.shape)
    return config, DycoreState((zero,), mass, entropy, (), z, zero), column


@pytest.mark.slow
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_energy_error_shrinks_with_the_step(hydrostatic):
    """Energy is exact in space, so what changes over a fixed time is the error of the time scheme, and halving the
    step must shrink it at least fivefold. The ratio is not a measurement of the order: the scheme is third order for
    linear problems and second for others, and terms of the two orders can have opposite signs."""
    config, state, column = bubble(hydrostatic)
    duration = 120.
    n = int(np.ceil(duration / max_stable_dt(state, config, PLANET)))
    start = total_energy(state, config, PLANET, column)
    errors = []
    for steps in (n, 2 * n, 4 * n):
        end = run(state, config, PLANET, column, duration / steps, steps).state
        errors.append(abs(total_energy(end, config, PLANET, column) - start))
    print(f"energy error, J/m2, at {duration / n:.3g} s, half and quarter: {errors}")
    assert np.abs(end.wind[0]).max() > .5                       # the bubble moves
    assert min(errors) > 1e3 * np.finfo(float).eps * start      # far above round-off
    assert errors[1] < errors[0] / 5
    assert errors[2] < errors[1] / 5


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_dry_equals_water_of_zero(hydrostatic):
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    dry, column = rough_state(config, PLANET, 0, hills=100.)
    wet = dry._replace(water=(0 * dry.mass, 0 * dry.mass))
    dt = max_stable_dt(dry, config, PLANET)
    ends = [run(s, config, PLANET, column, dt, 50).state for s in (dry, wet)]
    for got, want in zip(fields(ends[1]._replace(water=())), fields(ends[0]), strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13 * max(np.abs(want).max(), 1e-300))


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_restart_is_bit_for_bit(hydrostatic):
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    dt = max_stable_dt(state, config, PLANET)
    whole = run(state, config, PLANET, column, dt, 20)
    half = run(state, config, PLANET, column, dt, 10).state
    again = run(half, config, PLANET, column, dt, 10)
    for got, want in zip(fields(again.state), fields(whole.state), strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(again.flux, whole.flux)


def test_hydrostatic_run_returns_balanced_heights_and_no_w():
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=True)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    off = moved_off_balance(state)

    def balanced(s):
        return balanced_heights(s.mass, s.entropy, s.water, s.z[-1], PLANET, column)

    seen = []

    def processes(s, t, *args):
        seen.append((t, np.abs(s.z - balanced(s)).max()))
        return Sources.zero(s)

    dt = max_stable_dt(state, config, PLANET)
    end = run(off, config, PLANET, column, dt, 3, processes=processes).state
    np.testing.assert_array_equal(end.z, balanced(end))
    np.testing.assert_array_equal(end.w, 0.)
    assert [t for t, _ in seen] == [0., dt, 2 * dt]
    assert all(error == 0. for _, error in seen)


def moved_off_balance(state):
    """The interfaces but the ground raised by 30 m, and a w."""
    return state._replace(z=state.z + np.concatenate([np.full_like(state.z[:-1], 30.), 0 * state.z[-1:]]),
                          w=state.w + 1.)


def in_balance(state, config, column):
    """What a hydrostatic run makes of ``state``; ``state`` itself in a non-hydrostatic one."""
    if not config.hydrostatic:
        return state
    return state._replace(z=balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET, column),
                          w=0 * state.w)


def test_a_hydrostatic_tendency_is_that_at_the_balanced_heights():
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=True)
    state, column = rough_state(config, PLANET, 2, hills=100.)
    source = held_source(state)
    off, wanted = [tendency(s, config, PLANET, column, source)
                   for s in (moved_off_balance(state), in_balance(state, config, column))]
    for a, b in zip([*fields(off[0]), off[1]], [*fields(wanted[0]), wanted[1]], strict=True):
        np.testing.assert_array_equal(a, b)


def test_tendency_is_motion_plus_the_sources_once():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 2)
    source = held_source(state)
    slope = slopes(state, config, PLANET, column)
    moved, heat = motion(state, slope, source.mass, config, PLANET, column)
    brought = source_rates(source, state, slope, config)
    rates, got_heat = tendency(state, config, PLANET, column, source)
    np.testing.assert_array_equal(got_heat, heat)
    np.testing.assert_array_equal(rates.mass, moved.mass)
    for got, a, b in zip(fields(rates), fields(moved), fields(brought), strict=True):
        np.testing.assert_allclose(got, a + b, rtol=1e-15)


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_step_is_ws_rk3_with_the_sources_held(hydrostatic):
    """A hydrostatic step balances the heights at its start, here off balance, at every stage and at its end."""
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    start, column = rough_state(config, PLANET, 1)
    start = moved_off_balance(start)
    state = in_balance(start, config, column)
    source = held_source(state)
    dt = max_stable_dt(state, config, PLANET)
    held = source_rates(source, state, slopes(state, config, PLANET, column), config)

    def rhs(y):
        y = in_balance(y, config, column)
        moved, heat = motion(y, slopes(y, config, PLANET, column), source.mass, config, PLANET, column)
        return DycoreState(tuple(a + b for a, b in zip(moved.wind, held.wind)), moved.mass,
                           moved.entropy + held.entropy, tuple(a + b for a, b in zip(moved.water, held.water)),
                           moved.z + held.z, moved.w + held.w), heat

    def advance(rates, h):
        return DycoreState(tuple(u + h * r for u, r in zip(state.wind, rates.wind)), state.mass + h * rates.mass,
                           state.entropy + h * rates.entropy,
                           tuple(c + h * r for c, r in zip(state.water, rates.water)), state.z + h * rates.z,
                           state.w + h * rates.w)

    stage = advance(rhs(state)[0], dt / 3)
    stage = advance(rhs(stage)[0], dt / 2)
    rates, heat = rhs(stage)
    got, returned = step(start, config, PLANET, column, dt, source)
    for a, b in zip(fields(got), fields(in_balance(advance(rates, dt), config, column)), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-14)
    assert returned == pytest.approx(heat.sum(axis=0).mean(), rel=1e-14)


def drag(state):
    """(Forces, booked) that follow the state: drag on all winds and cooling by its entropy."""
    momentum = tuple(-2e-3 * state.mass * u for u in state.wind)
    return Forces(momentum, -1e-3 * state.entropy, -1e-3 * state.mass * state.w), {"wind": state.wind[0]}


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_forces_act_at_every_stage(hydrostatic):
    """Without held sources a stage has the tendency with the forces at its own state; booked is that of the last."""
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    state, column = rough_state(config, PLANET, 1)
    state = in_balance(state, config, column)
    dt = max_stable_dt(state, config, PLANET)
    stage = state
    for length in (dt / 3, dt / 2, dt):
        acting, booked = drag(stage)
        everything = Sources.zero(stage)._replace(**acting._asdict())
        rates, heat = tendency(stage, config, PLANET, column, everything)
        stage = in_balance(tree_map(lambda a, r: a + length * r, state, rates), config, column)
    got, returned, last = step_with_forces(state, config, PLANET, column, dt, drag)
    for a, b in zip(fields(got), fields(stage), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13 * np.max(np.abs(b)))
    np.testing.assert_allclose(last["wind"], booked["wind"], rtol=1e-13)
    assert returned == pytest.approx(heat.sum(axis=0).mean(), rel=1e-12)


@pytest.mark.parametrize("n_acoustic", (None, 4))
def test_forces_of_nothing_change_nothing(n_acoustic):
    """Beside held sources, which stay what they are in ``step``, tracers included."""
    config = DycoreConfig((4, 3, 5), 2e3, n_acoustic=n_acoustic)
    state, column = rough_state(config, PLANET, 1)
    state = state._replace(tracers=np.stack([.1 * state.mass]))
    source = held_source(state)._replace(tracers=(1e-3,))
    dt = max_stable_dt(state, config, PLANET, column=column)
    want, returned = step(state, config, PLANET, column, dt, source)
    nothing = Forces(tuple(0. for _ in state.wind), 0., 0.)
    got, same, booked = step_with_forces(state, config, PLANET, column, dt, lambda s: (nothing, 7), source)
    for a, b in zip([*fields(got), got.tracers], [*fields(want), want.tracers], strict=True):
        np.testing.assert_array_equal(a, b)
    assert same == returned and booked == 7


@pytest.mark.parametrize("shape, lattice, inverse_squares", [((4, 1, 6), "squares", 1.),
                                                             ((4, 4, 6), "squares", 2.),
                                                             ((4, 6, 6), "hexagons", 1.5)])
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_the_limit_is_that_of_sound_and_wind(shape, lattice, inverse_squares, hydrostatic):
    config = DycoreConfig(shape, 2e3, lattice, hydrostatic)
    state, column = rough_state(config, PLANET, 2)
    depth = state.z[:-1] - state.z[1:]
    _, T = pressure_temperature(state.mass, state.entropy, state.water, depth, PLANET)
    R, cp = mixture(state.mass, state.water, PLANET)
    sound = np.sqrt(cp / (cp - R) * R * T).max()
    wind = max(np.abs(u).max() for u in (*state.wind, state.w))
    vertical = 0. if hydrostatic else 1 / depth.min()**2
    exchange = largest_exchange(state, config, column) if hydrostatic else 0.
    want = 1 / (2 * (sound + wind) * np.sqrt(inverse_squares / 2e3**2 + vertical) / 1.73 + exchange)
    assert max_stable_dt(state, config, PLANET, column=column) == pytest.approx(.8 * want, rel=1e-14)
    assert max_stable_dt(state, config, PLANET, safety=1., column=column) == pytest.approx(want, rel=1e-14)


def largest_exchange(state, config, column):
    """The mass that passes between two layers in a second over that of the lighter one, 1/s, at most."""
    down = _mass_fluxes(state, 0 * state.mass, config.geometry, column)[0].down[1:-1]
    return np.max(np.abs(down) / np.minimum(state.mass[1:], state.mass[:-1]))


def over_a_thin_layer(wind):
    """(config, state, column): a hydrostatic slice of 6 layers, the fourth with 0.2 % of the mass, in winds of
    ``wind`` m/s that blow against each other above and below it, so that much air passes through it."""
    config = DycoreConfig((6, 1, 16), 1e4, hydrostatic=True)
    shares = np.full((6, 1, 1), .998 / 5)
    shares[3] = .002
    column, zero = Column(1e4, shares), np.zeros(config.shape)
    p = 1e4 + 9e4 * np.concatenate([[0.], np.cumsum(shares)])
    mass = 9e4 * shares / PLANET.g0 + zero
    entropy = mass * sigma(288., .5 * (p[1:] + p[:-1])[:, None, None], mass, (), PLANET)
    u = wind * np.where(np.arange(6) < 3.5, 1., -1.)[:, None, None] * np.sin(2 * np.pi * np.arange(16) / 4 + .3)
    return config, DycoreState((u + zero,), mass, entropy, (), balanced_heights(mass, entropy, (), 0., PLANET, column),
                               zero), column


def test_the_exchange_between_layers_limits_a_hydrostatic_step():
    config, state, column = over_a_thin_layer(30.)
    share = largest_exchange(state, config, column)
    still = max_stable_dt(state._replace(wind=(0 * state.wind[0] + 30.,)), config, PLANET, safety=1., column=column)
    fastest = np.abs(state.wind[0]).max()
    sound = (1.73 / still / (2 / 1e4)) - 30.
    want = 1 / (2 * (sound + fastest) / 1e4 / 1.73 + share)
    assert share * still > 10.
    assert max_stable_dt(state, config, PLANET, safety=1., column=column) == pytest.approx(want, rel=1e-12)
    end = run(state, config, PLANET, column, max_stable_dt(state, config, PLANET, column=column), 40).state
    assert np.abs(end.wind[0]).max() < 100.
    with pytest.raises(ValueError, match=re.escape("safety=1, column=column")), np.errstate(all="ignore"):
        run(state, config, PLANET, column, .8 * still, 40)          # before, this was allowed and failed at step 2


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_the_vertical_wind_counts_in_the_limit(hydrostatic):
    """w is the largest wind here; a hydrostatic run, which has none, leaves it out."""
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    state, _ = rough_state(config, PLANET, 0)
    fastest = max(np.abs(u).max() for u in state.wind)
    w = 0 * state.w
    slow = max_stable_dt(state._replace(w=w), config, PLANET)
    w[2, 1, 3] = -80.
    fast = max_stable_dt(state._replace(w=w), config, PLANET)
    _, T = pressure_temperature(state.mass, state.entropy, (), state.z[:-1] - state.z[1:], PLANET)
    sound = np.sqrt(PLANET.cp_dry / (PLANET.cp_dry - PLANET.r_dry) * PLANET.r_dry * T).max()
    ratio = 1. if hydrostatic else (sound + 80.) / (sound + fastest)
    assert slow / fast == pytest.approx(ratio, rel=1e-13)


@pytest.mark.parametrize("lattice, sum_over_d2", [("squares", 2.), ("hexagons", 1.5)])
def test_the_lattice_sum_is_a_quarter_of_the_laplacians_largest_eigenvalue(lattice, sum_over_d2):
    """The Laplacian that the C-grid's divergence and gradient make, on every Fourier mode of a 12 x 12 box."""
    config = DycoreConfig((3, 12, 12), 2., lattice)
    geometry = config.geometry
    largest = 0.
    for k in range(12):
        for m in range(12):
            y, x = np.meshgrid(np.arange(12), np.arange(12), indexing="ij")
            mode = np.exp(2j * np.pi * (k * y + m * x) / 12)
            fluxes = [(mode - np.roll(mode, s, (0, 1))) / geometry.distance for s in geometry.shifts]
            laplacian = geometry.per_area * sum(np.roll(f, (-s[0], -s[1]), (0, 1)) - f
                                                for f, s in zip(fluxes, geometry.shifts))
            largest = max(largest, np.abs(laplacian / mode).max())
    assert largest / 4 == pytest.approx(sum_over_d2 / 2.**2, rel=1e-12)


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_too_long_a_step_is_refused(hydrostatic):
    config = DycoreConfig((4, 3, 5), 2e3, hydrostatic=hydrostatic)
    state, column = rough_state(config, PLANET, 2)
    if hydrostatic:
        state = state._replace(z=balanced_heights(state.mass, state.entropy, state.water, state.z[-1], PLANET,
                                                  column))
    limit = max_stable_dt(state, config, PLANET, safety=1., column=column)
    with pytest.raises(ValueError) as error:
        run(state, config, PLANET, column, 1.01 * limit, 1)
    for part in (f"{1.01 * limit:.6g}", f"{limit:.6g}", "shorter"):
        assert part in str(error.value)
    run(state, config, PLANET, column, .99 * limit, 1)
    with pytest.raises(ValueError, match="dt must be"):
        run(state, config, PLANET, column, 0., 1)


def test_a_failed_run_names_the_step():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    dt = max_stable_dt(state, config, PLANET)

    def processes(s, t, *args):
        return Sources.zero(s)._replace(energy=0 * s.mass + (np.nan if t > 4.5 * dt else 0.))

    with pytest.raises(FloatingPointError, match=r"^step 8: .*t = .*reduce dt"):
        run(state, config, PLANET, column, dt, 20, processes=processes, check_every=4)


def test_a_bad_initial_state_is_named_as_such():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    crossed, without_mass = state.z.copy(), state.mass.copy()
    crossed[1, 1, 2] = crossed[2, 1, 2] - 1.        # every field stays finite: only the depth is wrong
    without_mass[2, 1, 2] = 0.
    entropy = state.entropy.copy()
    entropy[0, 0, 0] = np.nan
    for bad in (state._replace(z=crossed), state._replace(z=state.z[::-1]), state._replace(mass=without_mass),
                state._replace(entropy=entropy)):
        with pytest.raises(FloatingPointError, match="^step 0: the initial state") as error, np.errstate(all="ignore"):
            run(bad, config, PLANET, column, .1, 5)
        assert "reduce dt" not in str(error.value)


@pytest.mark.parametrize("n_acoustic", (None, 4))
def test_a_wind_that_is_not_finite_is_named_and_not_the_step(n_acoustic):
    config = DycoreConfig((4, 3, 5), 2e3, n_acoustic=n_acoustic)
    state, column = rough_state(config, PLANET, 0)
    u = state.wind[0].copy()
    u[1, 1, 1] = np.inf
    with pytest.raises(FloatingPointError, match="^step 0: the initial state"), np.errstate(all="ignore"):
        run(state._replace(wind=(u, *state.wind[1:])), config, PLANET, column, 1., 1)


def test_shares_that_do_not_sum_to_1_are_refused():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    with pytest.raises(ValueError, match="shares must sum to 1, got 0.9"):
        run(state, config, PLANET, column._replace(shares=.9 * column.shares), 1., 1)


def test_an_emptied_layer_fails_the_run():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 0)
    dt = max_stable_dt(state, config, PLANET)

    def processes(s, *args):
        return Sources.zero(s)._replace(mass=-state.mass / (2.5 * dt))

    with pytest.raises(FloatingPointError, match="^step 3: "):
        run(state, config, PLANET, column, dt, 3, processes=processes, check_every=3)


def test_sources_for_other_waters_are_refused():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 2)
    dry, _ = rough_state(config, PLANET, 0)

    def processes(*args):
        return Sources.zero(dry)

    with pytest.raises(ValueError, match="water tuples differ"):
        run(state, config, PLANET, column, max_stable_dt(state, config, PLANET), 1, processes=processes)


@pytest.mark.parametrize("along", ("x", "height"))
@pytest.mark.parametrize("shape, lattice", [((10, 1, 12), "squares"), ((5, 6, 12), "squares"),
                                            ((5, 12, 12), "hexagons")])
def test_the_limiter_keeps_a_step_of_water_within_its_bounds(shape, lattice, along):
    """The start holds vapour of 0.002 and 0.012 only; the steps lie away from the lid and the ground."""
    if along == "height" and shape[0] < 10:
        shape = (10, *shape[1:])
    nz, _, nx = shape
    x, height = np.arange(nx) / nx, ((np.arange(nz) + .5) / nz)[:, None, None]
    inside = (x > .3) & (x < .7) if along == "x" else height > .5
    beyond = {}
    for limiter in (None, "monotone", (None, "monotone")):
        config = DycoreConfig(shape, 2e3, lattice, limiter=limiter)
        state, column = resting_state(config, PLANET, q=(.002 + .01 * inside,))
        wind = 20. if along == "x" else 20. * np.cos(np.pi * height) * np.sin(2 * np.pi * x)     # overturns the air
        state = state._replace(wind=(state.wind[0] + wind, *state.wind[1:]))
        q = run(state, config, PLANET, column, max_stable_dt(state, config, PLANET), 40, save_every=1,
                snapshot=lambda s: s.water[0] / s.mass).snapshots
        beyond[limiter] = max(.002 - q.min(), q.max() - .012)
        assert np.abs(q[-1] - q[0]).max() > 1e-3        # the steps move
    assert beyond[None] > 1e-4
    assert beyond["monotone"] < 1e-12 and beyond[None, "monotone"] < 1e-12


def overturned(limiter, end, layer, elsewhere, **options):
    """Mass fractions of vapour over 40 steps of an overturning wind: ``layer`` in the layer ``end``, ``elsewhere`` in
    the others."""
    config = DycoreConfig((10, 1, 12), 2e3, limiter=limiter, **options)
    nz, _, nx = config.shape
    q = np.full(config.shape, elsewhere)
    q[end] = layer
    state, column = resting_state(config, PLANET, q=(q,))
    x, height = np.arange(nx) / nx, ((np.arange(nz) + .5) / nz)[:, None, None]
    wind = 20. * np.cos(np.pi * height) * np.sin(2 * np.pi * x)
    state = state._replace(wind=(state.wind[0] + wind,))
    return run(state, config, PLANET, column, max_stable_dt(state, config, PLANET), 40, save_every=1,
               snapshot=lambda s: s.water[0] / s.mass).snapshots


@pytest.mark.parametrize("end", (0, -1), ids=("lid", "ground"))
@pytest.mark.parametrize("scheme", ("upwind3", "upwind5"))
def test_a_dry_layer_at_the_lid_or_the_ground_does_not_become_negative(scheme, end):
    options = {"scalar_scheme": scheme}
    assert overturned(None, end, 0., .01, **options).min() < -1e-4                   # the test can fail
    q = overturned("monotone", end, 0., .01, **options)
    assert q.min() > -1e-16
    assert q[-1].max() > 0 and np.abs(q[-1][end]).max() > 1e-4                        # moist air did arrive there


@pytest.mark.parametrize("end", (0, -1), ids=("lid", "ground"))
def test_a_moist_layer_at_the_lid_or_the_ground_can_exceed_its_bound(end):
    """What the limiter does not hold there, as docs/dycore_box.md says."""
    q = overturned("monotone", end, .01, 0.)
    assert 1e-4 < q.max() - .01 < 1e-3 and q.min() > -1e-16


def calls(state, config, column):
    """tendency, step and run of the state, each to be called."""
    return (lambda: tendency(state, config, PLANET, column), lambda: step(state, config, PLANET, column, .1),
            lambda: run(state, config, PLANET, column, .1, 1))


def test_a_state_of_another_configuration_is_refused():
    squares = DycoreConfig((5, 6, 5), 2e3)
    hexagons = replace(squares, lattice="hexagons")
    for config, other, given, wanted in [
            (squares, hexagons, "2 components", "3"), (hexagons, squares, "3 components", "2"),
            (squares, replace(squares, shape=(9, 9, 9)), "(5, 6, 5)", "(9, 9, 9)"),
            (squares, replace(squares, shape=(5, 1, 5)), "(5, 6, 5)", "(5, 1, 5)"),
            (replace(squares, shape=(5, 1, 5)), squares, "(5, 1, 5)", "(5, 6, 5)")]:
        state, column = rough_state(config, PLANET, 2)
        for call in calls(state, config, column):
            call()
        for call in calls(state, other, column):
            with pytest.raises(ValueError, match=re.escape(given) + ".*" + re.escape(wanted) + ".*build the state"):
                call()


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("name", ("wind", "mass", "entropy", "water", "z", "w"))
def test_every_field_of_the_state_must_have_its_shape(name, hydrostatic):
    config = DycoreConfig((5, 6, 5), 2e3, hydrostatic=hydrostatic)
    state, column = rough_state(config, PLANET, 2)

    def cut(c):
        return c[..., :1]       # broadcasts to the shape it should have

    old = getattr(state, name)
    bad = state._replace(**{name: (*old[:-1], cut(old[-1])) if isinstance(old, tuple) else cut(old)})
    wanted = (6, 6, 5) if name == "z" else config.shape
    message = rf"state\.{name}.*\({wanted[0]}, 6, 1\).*" + re.escape(str(wanted))
    for call in calls(bad, config, column):
        with pytest.raises(ValueError, match=message):
            call()


@pytest.mark.parametrize("shape", [(5,), (4, 1, 1)])
def test_the_pressure_at_the_lid_must_be_scalar(shape):
    config = DycoreConfig((4, 6, 5), 2e3)
    state, column = rough_state(config, PLANET, 2)
    bad = column._replace(p_top=np.full(shape, column.p_top))
    for call in calls(state, config, bad):
        with pytest.raises(ValueError, match=r"column\.p_top.*" + re.escape(str(shape)) + ".*scalar"):
            call()


def test_shares_the_dycore_cannot_use_are_refused():
    config = DycoreConfig((5, 6, 5), 2e3)
    state, column = rough_state(config, PLANET, 2)
    for shares in (np.full(5, .2), .2, np.full((4, 1, 1), .25)):       # the first two broadcast along x
        for call in calls(state, config, column._replace(shares=shares)):
            with pytest.raises(ValueError, match=r"shares.*\(5, 1, 1\).*\[:, None, None\]"):
                call()


def test_snapshots_and_totals():
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 1)
    dt = max_stable_dt(state, config, PLANET)
    result = run(state, config, PLANET, column, dt, 4, save_every=2, snapshot=lambda s: s.mass)
    assert result.snapshots.shape == (2, *config.shape)
    np.testing.assert_array_equal(result.snapshots[-1], result.state.mass)
    assert result.t == 4 * dt
    got = totals(state, config, PLANET, column)
    assert got.mass == pytest.approx(state.mass.sum(axis=0).mean(), rel=1e-15)
    assert got.water[0] == pytest.approx(state.water[0].sum(axis=0).mean(), rel=1e-15)
    for total, u, shift in zip(got.momentum, state.wind, config.geometry.shifts, strict=True):
        on_faces = .5 * (state.mass + np.roll(state.mass, shift, (-2, -1)))
        assert total == pytest.approx((on_faces * u).sum(axis=0).mean(), rel=1e-12)
    assert got.energy == total_energy(state, config, PLANET, column)


def test_forces_that_would_bring_mass_are_refused():
    """``Sources`` have the fields of ``Forces`` and more, and those would be dropped or booked twice."""
    config = DycoreConfig((4, 3, 5), 2e3)
    state, column = rough_state(config, PLANET, 1)
    for wrong in (Sources.zero(state), None):
        with pytest.raises(TypeError, match=r"forces\(state\).*\(Forces, booked\).*sources="):
            step_with_forces(state, config, PLANET, column, 1., lambda at, wrong=wrong: (wrong, None))
