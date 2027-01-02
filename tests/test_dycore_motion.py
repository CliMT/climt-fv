"""Adiabatic motion of the dycore: its budgets, symmetries and limits, and air at rest over a hill."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.dycore import motion as motion_module
from climt_fv.dycore.cases.slice import hill
from climt_fv.dycore.config import DycoreConfig, behind
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.motion import motion, motion_and_parts
from climt_fv.dycore.state import Column, DycoreState, interface_mass
from climt_fv.dycore.thermo import pressure_temperature, sigma
from climt_fv.planet import Planet
from tests.dycore_helpers import resting_state, rotated, rotated_faces, rough_state

PLANET = Planet.earth()
SHAPES = (((5, 6, 7), "squares"), ((5, 6, 7), "hexagons"), ((5, 1, 7), "squares"))
PAIR = ("colella_sekora", "monotone")       # for entropy and for water
SCHEMES = (("centred2", None), ("upwind3", None), ("weno5z", None), ("upwind3", "monotone"), ("upwind3", PAIR),
           ("stable2", None))
CONFIGS = [DycoreConfig(shape, 2e3, lattice, hydrostatic, scheme, scheme, limiter)
           for shape, lattice in SHAPES for hydrostatic in (False, True) for scheme, limiter in SCHEMES]


def name(config):
    pair = config.entropy.limiter, config.water.limiter
    limiter = "+".join(pair) if pair == PAIR else pair[1] or "unlimited"
    return "-".join((config.lattice if config.shape[1] > 1 else "slice",
                     "hydrostatic" if config.hydrostatic else "nonhydrostatic",
                     config.entropy.scheme, limiter))


every_config = pytest.mark.parametrize("config", CONFIGS, ids=name)


def rough(config, species=2, hills=200., seed=0):
    """(state, column, random mass source in kg/m2/s)."""
    state, column = rough_state(config, PLANET, species, hills, seed)
    return state, column, np.random.default_rng(seed + 100).uniform(-1e-3, 1e-3, config.shape)


def move(state, column, source, config, planet=PLANET, **options):
    return motion(state, slopes(state, config, planet, column), source, config, planet, column, **options)


def face_mean(c, shift):
    return .5 * (c + behind(c, shift))


def energy_imbalance(state, rates, source, column, config):
    """Rate of change of the energy without what the mass source brings, over the sum of the terms' magnitudes."""
    slope, lattice = slopes(state, config, PLANET, column), config.geometry
    terms = [slope.mass * rates.mass, -slope.mass * source, slope.entropy * rates.entropy, slope.z * rates.z,
             interface_mass(state.mass) * state.w * rates.w]
    terms += [s * r for s, r in zip(slope.water, rates.water, strict=True)]
    terms += [lattice.weight * face_mean(state.mass, shift) * u * r
              for u, r, shift in zip(state.wind, rates.wind, lattice.shifts, strict=True)]
    return abs(sum(t.sum() for t in terms)) / sum(np.abs(t).sum() for t in terms)


def momentum_terms(state, rates, source, config):
    """Per direction, the rates of change of face mass x wind without what the mass source brings, N/m2."""
    return [np.stack([face_mean(state.mass, s) * r, u * face_mean(rates.mass, s), -u * face_mean(source, s)])
            for u, r, s in zip(state.wind, rates.wind, config.geometry.shifts, strict=True)]


@every_config
@pytest.mark.parametrize("species", (0, 2))
def test_energy_is_exact(species, config):
    state, column, source = rough(config, species)
    rates, heat = move(state, column, source, config)
    assert np.abs(heat).max() > 0
    assert energy_imbalance(state, rates, source, column, config) < 1e-14


@every_config
def test_the_parts_are_those_of_the_motion(config):
    state, column, source = rough(config)
    slope = slopes(state, config, PLANET, column)
    rates, _, parts = motion_and_parts(state, slope, source, config, PLANET, column)
    p, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    np.testing.assert_array_equal(parts.p, p)
    np.testing.assert_array_equal(parts.T, T)
    if config.hydrostatic:
        assert parts.lift is None
    else:
        np.testing.assert_array_equal(parts.lift, slope.z[:-1] / interface_mass(state.mass))
    spread = motion_module.divergence(parts.fluxes.across, config.geometry)
    moved = rates.mass - source
    largest = (np.abs(spread) + np.abs(moved)).sum(0).max()
    np.testing.assert_allclose(spread.sum(0), -moved.sum(0), rtol=0, atol=1e-13 * largest)


@pytest.mark.parametrize("shape, lattice", SHAPES)
def test_entropy_and_water_have_their_own_limiters(shape, lattice):
    """Without the heat, which depends on the face values of both."""
    def rates(limiter):
        config = DycoreConfig(shape, 2e3, lattice, limiter=limiter)
        state, column, source = rough(config)
        return move(state, column, source, config, return_heat=False)[0]

    pair, first, second = (rates(limiter) for limiter in (PAIR, *PAIR))
    np.testing.assert_array_equal(pair.entropy, first.entropy)
    np.testing.assert_array_equal(pair.water, second.water)
    assert not np.array_equal(first.entropy, second.entropy) and not np.array_equal(first.water, second.water)


@every_config
def test_mass_water_and_momentum_are_exact(config):
    state, column, source = rough(config, hills=0.)
    rates, _ = move(state, column, source, config)
    assert abs((rates.mass - source).sum()) < 1e-14 * (np.abs(rates.mass) + np.abs(source)).sum()
    for rate in rates.water:
        assert abs(rate.sum()) < 1e-14 * np.abs(rate).sum()
    for terms in momentum_terms(state, rates, source, config):
        assert abs(terms.sum()) < 1e-14 * np.abs(terms).sum()


@every_config
def test_momentum_over_hills_changes_by_the_ground_pressure_only(config):
    state, column, source = rough(config)
    rates, _ = move(state, column, source, config)
    ground, pressure = state.z[-1], slopes(state, config, PLANET, column).z[-1]
    for terms, shift in zip(momentum_terms(state, rates, source, config), config.geometry.shifts):
        push = -face_mean(pressure, shift) * (ground - behind(ground, shift)) / config.spacing
        assert np.abs(push).max() > 0
        assert abs(terms.sum() - push.sum()) < 1e-14 * (np.abs(terms).sum() + np.abs(push).sum())


@every_config
def test_uniform_water_stays_uniform(config):
    state, column, source = rough(config)
    state = state._replace(water=(.3 * state.mass, .3 * state.mass))
    rates, _ = move(state, column, source, config)
    moved = rates.mass - source
    for rate in rates.water:
        np.testing.assert_allclose(rate, .3 * moved, rtol=0, atol=1e-13 * np.abs(moved).max())


@every_config
def test_layers_keep_their_shares(config):
    state, column, source = rough(config)
    shares = np.arange(1., 6.)[:, None, None] / 15
    rates, _ = move(state, column._replace(shares=shares), source, config)
    np.testing.assert_allclose(rates.mass, shares * rates.mass.sum(0), rtol=0, atol=1e-13 * np.abs(rates.mass).max())


def assert_same(got, expected, rtol):
    """Every field of two sets of rates, against the largest value of the field."""
    for field in DycoreState._fields:
        a, b = getattr(got, field), getattr(expected, field)
        a, b = (a, b) if isinstance(a, tuple) else ((a,), (b,))
        for x, y in zip(a, b, strict=True):
            np.testing.assert_allclose(x, y, rtol=0, atol=rtol * np.abs(y).max(), err_msg=field)


@pytest.mark.parametrize("config", [c for c in CONFIGS if name(c).startswith("squares")], ids=name)
def test_x_and_y_are_alike(config):
    def turned(s):
        swap = [np.swapaxes(c, -2, -1) for c in (s.wind[1], s.wind[0], s.mass, s.entropy, *s.water, s.z, s.w)]
        return DycoreState(tuple(swap[:2]), swap[2], swap[3], tuple(swap[4:-2]), swap[-2], swap[-1])

    state, column, source = rough(config)
    nz, ny, nx = config.shape
    rates, heat = move(state, column, source, config)
    got, got_heat = move(turned(state), column, np.swapaxes(source, -2, -1), replace(config, shape=(nz, nx, ny)))
    assert_same(got, turned(rates), 1e-12)
    np.testing.assert_allclose(got_heat, np.swapaxes(heat, -2, -1), rtol=0, atol=1e-12 * np.abs(heat).max())


@pytest.mark.parametrize("config", [c for c in CONFIGS if name(c).startswith("slice")], ids=name)
def test_left_and_right_are_alike(config):
    def mirrored(s):
        # cell i becomes n - 1 - i, and the face behind it the face n - i
        return DycoreState(tuple(-np.roll(u[..., ::-1], 1, -1) for u in s.wind), s.mass[..., ::-1],
                           s.entropy[..., ::-1], tuple(m[..., ::-1] for m in s.water), s.z[..., ::-1], s.w[..., ::-1])

    state, column, source = rough(config)
    rates, heat = move(state, column, source, config)
    got, got_heat = move(mirrored(state), column, source[..., ::-1], config)
    assert_same(got, mirrored(rates), 1e-12)
    np.testing.assert_allclose(got_heat, heat[..., ::-1], rtol=0, atol=1e-12 * np.abs(heat).max())


@pytest.mark.parametrize("config", [replace(c, shape=(5, 7, 7)) for c in CONFIGS if c.lattice == "hexagons"],
                         ids=name)
def test_the_three_directions_of_hexagons_are_alike(config):
    shifts = config.geometry.shifts

    def turned(s):
        return DycoreState(rotated_faces(s.wind, shifts), rotated(s.mass), rotated(s.entropy),
                           tuple(rotated(m) for m in s.water), rotated(s.z), rotated(s.w))

    state, column, source = rough(config)
    rates, heat = move(state, column, source, config)
    got, got_heat = move(turned(state), column, rotated(source), config)
    assert_same(got, turned(rates), 1e-12)
    np.testing.assert_allclose(got_heat, rotated(heat), rtol=0, atol=1e-12 * np.abs(heat).max())


@every_config
def test_diluted_vapour_moves_like_a_tracer(config):
    state, column, source = rough(config, species=1)
    planet = PLANET.diluted()
    rates, _ = move(state, column, source, config, planet)
    dry, _ = move(state._replace(water=()), column, source, config, planet)
    assert np.abs(rates.water[0]).max() > 0
    assert_same(rates._replace(water=()), dry, 1e-11)


@every_config
def test_leaving_out_the_heat_or_the_waters_force_opens_the_budget(config):
    # the work left out has either sign from cell to cell, and its sum over one random state can vanish by chance:
    # the mean over several states cannot
    no_heat, no_force = [], []
    for seed in range(8):
        state, column, source = rough(config, seed=seed)
        slope = slopes(state, config, PLANET, column)
        _, heat = motion(state, slope, source, config, PLANET, column)
        rates, same_heat = motion(state, slope, source, config, PLANET, column, return_heat=False)
        np.testing.assert_array_equal(same_heat, heat)
        no_heat.append(energy_imbalance(state, rates, source, column, config))

        blind = slope._replace(water=tuple(0 * s for s in slope.water))
        rates, _ = motion(state, blind, source, config, PLANET, column)
        no_force.append(energy_imbalance(state, rates, source, column, config))
    assert np.mean(no_heat) > 1e-6
    assert np.mean(no_force) > 1e-6


@pytest.mark.parametrize("scheme", ("upwind3", "weno5z"))
@pytest.mark.parametrize("noisy", ("wind", "w"))
@pytest.mark.parametrize("along", ("level", "layer"))
@pytest.mark.parametrize("shape, lattice", SHAPES)
def test_upwind_momentum_turns_noise_into_heat(shape, lattice, along, noisy, scheme):
    """The budgets close for upwinding of either sign; only the right one takes energy from noise in the winds."""
    centred = DycoreConfig(shape, 2e3, lattice, momentum_scheme="centred2")
    state, column, source = rough(centred, hills=0.)
    # noise from level to level only, or within the layers only, on a wind of 8 m/s
    noise = np.random.default_rng(2).uniform(-3., 3., (shape[0], 1, 1) if along == "level" else (1,) + shape[1:])
    noise = noise * np.ones(shape)
    state = state._replace(wind=tuple(8. + noise * (noisy == "wind") for _ in state.wind), w=noise * (noisy == "w"))
    _, heat = move(state, column, source, centred)
    _, more = move(state, column, source, replace(centred, momentum_scheme=scheme))
    removed = more - heat
    assert removed.sum() > .1 * np.abs(removed).sum() > 0


@pytest.mark.parametrize("shape, lattice", SHAPES)
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_each_scheme_acts_on_its_own_fields(hydrostatic, shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, hydrostatic, "upwind3", "upwind3")
    state, column, source = rough(config)
    rates, _ = move(state, column, source, config)

    def furthest(a, b):
        return np.abs(a - b).max() / np.abs(b).max()

    scalar, _ = move(state, column, source, replace(config, scalar_scheme="centred2"))
    for got, was in zip((scalar.entropy, *scalar.water), (rates.entropy, *rates.water), strict=True):
        assert furthest(got, was) > 1e-3
    momentum, _ = move(state, column, source, replace(config, momentum_scheme="centred2"))
    for got, was in zip(momentum.water, rates.water, strict=True):
        np.testing.assert_array_equal(got, was)
    assert all(furthest(got, was) > 1e-5 for got, was in zip(momentum.wind, rates.wind, strict=True))


@pytest.mark.parametrize("scheme", ("upwind1", "upwind3", "weno5z"))
@pytest.mark.parametrize("sign", (1, -1))
@pytest.mark.parametrize("across", ("faces", "levels"))
@pytest.mark.parametrize("shape, lattice", SHAPES)
def test_upwind_water_loses_variance(shape, lattice, across, sign, scheme):
    """Taken from the wrong side of the flux, water would gain variance, and no budget would show it."""
    centred = DycoreConfig(shape, 2e3, lattice, scalar_scheme="centred2", limiter=None)
    state, column = resting_state(centred, PLANET)
    rng = np.random.default_rng(3)
    source = 0 * state.mass
    if across == "faces":       # the same wind everywhere: no flux between levels
        q = rng.uniform(.005, .015, (1,) + shape[1:])
        state = state._replace(wind=tuple(u + sign * 8. for u in state.wind))
    else:                       # what arrives at the top and goes at the bottom crosses all levels downward
        q = rng.uniform(.005, .015, (shape[0], 1, 1))
        source[0], source[-1] = sign * 1e-2, -sign * 1e-2
    state = state._replace(water=(q * state.mass,))
    fluxes, _ = motion_module._mass_fluxes(state, source, centred.geometry, column)
    assert np.all(sign * np.stack(fluxes.across) > 0) == (across == "faces")
    assert np.all(sign * fluxes.down[1:-1] > 1e-3) == (across == "levels")
    rates = [move(state, column, source, config)[0].water[0]
             for config in (centred, replace(centred, scalar_scheme=scheme))]
    change = q * (rates[1] - rates[0])      # of half the variance, beyond that of the mean face values
    assert change.sum() < -.1 * np.abs(change).sum() < 0


@pytest.mark.parametrize("shape, lattice", [((5, 12, 12), "squares"), ((5, 12, 12), "hexagons"),
                                            ((5, 1, 12), "squares")])
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_the_returned_heat_stays_where_the_work_was_lost(hydrostatic, shape, lattice):
    config = DycoreConfig(shape, 2e3, lattice, hydrostatic)
    rest, column = resting_state(config, PLANET)
    rng = np.random.default_rng(4)
    here = np.zeros(shape)
    here[:, 0, 0] = 1.
    winds = tuple(here * rng.uniform(-5., 5., shape) for _ in rest.wind)
    state = rest._replace(wind=winds, w=(not hydrostatic) * here * rng.uniform(-5., 5., shape))
    rates, heat = move(state, column, 0 * here, config)

    # columns: beyond the reach of the face values nothing is heated
    y, x = [np.minimum(np.arange(n), n - np.arange(n)) for n in shape[1:]]
    far = np.maximum(y[:, None], x) > 4
    assert far.any() and np.abs(rates.entropy).max() > 0
    assert np.all(rates.entropy[:, far] == 0)

    # layers: the heat of each cell goes into the entropy of that cell
    without, _ = move(state, column, 0 * here, config, return_heat=False)
    _, T = pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], PLANET)
    np.testing.assert_allclose(T * (rates.entropy - without.entropy), heat, rtol=0, atol=1e-11 * np.abs(heat).max())

    # wind in layer 1 alone, with a mass source that keeps the air from crossing levels, heats layer 1 alone
    layer = np.zeros(shape)
    layer[1] = 1.
    state = rest._replace(wind=tuple(layer * u for u in winds))
    across = [face_mean(state.mass, s) * u for u, s in zip(state.wind, config.geometry.shifts, strict=True)]
    _, heat = move(state, column, motion_module.divergence(across, config.geometry), config)
    largest = np.abs(heat).max(axis=(1, 2))
    assert largest[1] > 0 and np.all(np.delete(largest, 1) < 1e-10 * largest[1])


@pytest.mark.parametrize("shape, lattice", SHAPES)
def test_interfaces_move_with_the_air(shape, lattice):
    """Dz/Dt = w (equation set, equation 5): no budget shows an error in it."""
    config = DycoreConfig(shape, 2e3, lattice)
    state, column, _ = rough(config)
    still = state._replace(wind=tuple(0 * u for u in state.wind))
    rates, _ = move(still, column, 0 * state.mass, config)
    np.testing.assert_allclose(rates.z[:-1], state.w, rtol=1e-14)
    assert np.all(rates.z[-1] == 0)

    # the same wind everywhere over layers of uniform mass: nothing crosses the layers
    speeds = (7., -4., 3.)
    even = state._replace(mass=0 * state.mass + state.mass.mean(),
                          wind=tuple(0 * u + speed for u, speed in zip(state.wind, speeds)))
    rates, _ = move(even, column, 0 * state.mass, config)
    lattice = config.geometry
    want = state.w - sum(lattice.per_area * speed * .5 * (np.roll(state.z, (-s[0], -s[1]), (1, 2)) - behind(state.z, s))
                         for speed, s in zip(speeds, lattice.shifts))[:-1]
    assert np.abs(want - state.w).max() > .1
    np.testing.assert_allclose(rates.z[:-1], want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("config", [c for c in CONFIGS if c.hydrostatic], ids=name)
def test_hydrostatic_motion_leaves_heights_and_w_alone(config):
    state, column, source = rough(config)
    rates, _ = move(state, column, source, config)
    assert rates.z.shape == state.z.shape and not rates.z.any()
    assert rates.w.shape == state.w.shape and not rates.w.any()


@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("nz, bar", ((10, 1.3e-2), (20, 4.2e-3), (40, 1.2e-3)))
def test_rest_over_a_hill(nz, bar, hydrostatic):
    config, _, column, state = hill(nz, hydrostatic=hydrostatic)
    slope = slopes(state, config, PLANET, column)
    rates, _ = motion(state, slope, 0 * state.mass, config, PLANET, column)
    assert np.abs(rates.wind[0]).max() < bar

    # negative control: the pressure in the middle of the lowest layer, taken for that at the ground
    half_layer = np.zeros_like(slope.z)
    half_layer[-1] = .5 * PLANET.g0 * state.mass[-1]
    rates, _ = motion(state, slope._replace(z=slope.z - half_layer), 0 * state.mass, config, PLANET, column)
    assert np.abs(rates.wind[0]).max() > .2


def test_the_pressure_between_uneven_layers_is_the_weight_above():
    """In balance, for layers of any thickness; the plain mean of the layers is up to 15 hPa off here."""
    interfaces = np.array([2e2, 6e2, 3e4, 8.4e4, 9.2e4, 9.4e4, 1e5])[:, None, None]
    p, mass = .5 * (interfaces[1:] + interfaces[:-1]), np.diff(interfaces, axis=0) / PLANET.g0
    got = motion_module._interface_pressure(p, mass, interfaces[0, 0, 0], interfaces[-1])
    np.testing.assert_allclose(got, interfaces, rtol=1e-14)
    assert np.abs(.5 * (p[1:] + p[:-1]) - interfaces[1:-1]).max() > 1.5e3


def test_the_entropy_between_uneven_layers_is_that_at_its_height():
    """For an entropy linear in height, whichever way the flux points and for layers of any depth."""
    z = np.array([4e4, 2e4, 1.2e4, 9e3, 8.5e3, 3e3, 0.])[:, None, None]
    c, depth = 7e3 + .01 * .5 * (z[1:] + z[:-1]), z[:-1] - z[1:]
    got = motion_module.by_height(.5 * (c[1:] + c[:-1]), c, depth, None)
    np.testing.assert_allclose(got, 7e3 + .01 * z[1:-1], rtol=1e-14)


def test_the_entropy_between_layers_keeps_the_bounds_of_its_limiter():
    """The move to the interface's height goes no further than the two layers, or than the limiter went."""
    c = np.array([0., 1., 1., 5.])[:, None, None]
    depth = np.array([100., 1., 100., 1.])[:, None, None]
    limited = np.array([.9, 1., 5.2])[:, None, None]
    got = motion_module.by_height(limited, c, depth, "monotone")
    np.testing.assert_allclose(got.ravel(), [1., 1., 5.2], rtol=1e-14)


def test_the_heat_of_the_exchange_warms_each_kilogram_alike():
    mass, heat = np.array([1., 3., 2.])[:, None, None], np.array([4., 10.])[:, None, None]
    got = motion_module.by_mass(heat, mass)
    np.testing.assert_allclose(got.ravel(), [1., 3. + 6., 4.], rtol=1e-14)
    np.testing.assert_allclose(got.sum(), heat.sum(), rtol=1e-14)


def smooth_slice_out_of_balance(nz):
    """(state, column, config): smooth fields in x and height, the interfaces up to 100 m from balance.

    The displacement leaves the depth of the air next to the lid alone, so its pressure stays p_top."""
    config = DycoreConfig((nz, 1, 16), 2e3)
    x = 2 * np.pi * (np.arange(16) + .5) / 16
    share = np.linspace(0, 1, nz + 1)[:, None, None]
    mid = .5 * (share[1:] + share[:-1])
    p_top, p_ground = 2e4, 1e5
    p = p_top + share * (p_ground - p_top)
    mass = np.diff(p, axis=0) / PLANET.g0 * np.ones(config.shape)
    T = 250. + 40. * mid + 2. * np.sin(np.pi * mid) * np.cos(x)
    entropy = mass * sigma(T, .5 * (p[1:] + p[:-1]), mass, (), PLANET)
    column = Column(p_top, np.full((nz, 1, 1), 1 / nz))
    z = balanced_heights(mass, entropy, (), 0., PLANET, column) + 100. * np.cos(.5 * np.pi * share) * np.cos(x)
    wind = 10. * np.cos(np.pi * mid) * np.sin(x - np.pi / 16)
    return DycoreState((wind,), mass, entropy, (), z, np.zeros(config.shape)), column, config


def test_out_of_balance_the_exchange_moves_heights_with_the_mass(monkeypatch):
    """Relabelling moves no air: with thin layers an interface moves by flux/density, in balance or not."""
    seen, original = [], motion_module._exchange_of_heights

    def watched(*args):
        seen.append(original(*args))
        return seen[-1]

    monkeypatch.setattr(motion_module, "_exchange_of_heights", watched)
    for nz in (10, 20, 40, 80):
        state, column, config = smooth_slice_out_of_balance(nz)
        lift = slopes(state, config, PLANET, column).z[:-1] / interface_mass(state.mass)
        assert np.abs(lift).max() > .5              # m/s2, out of balance at every resolution
        move(state, column, 0 * state.mass, config)
    gaps = [np.abs(balanced - with_the_mass) for balanced, with_the_mass in seen]
    everywhere = [gap.max() for gap in gaps]
    assert all(fine < .6 * coarse for coarse, fine in zip(everywhere, everywhere[1:])), everywhere
    # first order comes from the lid only, where flux/density is taken half a layer below it
    below_the_lid = [gap[1:].max() for gap in gaps]
    assert all(fine < .4 * coarse for coarse, fine in zip(below_the_lid, below_the_lid[1:])), below_the_lid
