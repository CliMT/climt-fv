"""Adiabatic motion of the dycore: its budgets, symmetries and limits, and air at rest over a hill."""

from dataclasses import replace

import numpy as np
import pytest

from climt_fv.dycore import motion as motion_module
from climt_fv.dycore.config import DycoreConfig, behind
from climt_fv.dycore.energy import balanced_heights, slopes
from climt_fv.dycore.motion import motion
from climt_fv.dycore.state import Column, DycoreState, interface_mass
from climt_fv.dycore.thermo import sigma
from climt_fv.planet import Planet
from tests.dycore_helpers import hill_at_rest, rough_state

PLANET = Planet.earth()
SHAPES = (((5, 6, 7), "squares"), ((5, 6, 7), "hexagons"), ((5, 1, 7), "squares"))
SCHEMES = (("centred2", None), ("upwind3", None), ("weno5z", None), ("upwind3", "monotone"))
CONFIGS = [DycoreConfig(shape, 2e3, lattice, nonhydrostatic, scheme, scheme, limiter)
           for shape, lattice in SHAPES for nonhydrostatic in (True, False) for scheme, limiter in SCHEMES]


def name(config):
    return "-".join((config.lattice if config.shape[1] > 1 else "slice",
                     "nonhydrostatic" if config.nonhydrostatic else "hydrostatic",
                     config.scalar_scheme, config.limiter or "unlimited"))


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


@pytest.mark.parametrize("config", [c for c in CONFIGS if not c.nonhydrostatic], ids=name)
def test_hydrostatic_motion_leaves_heights_and_w_alone(config):
    state, column, source = rough(config)
    rates, _ = move(state, column, source, config)
    assert rates.z.shape == state.z.shape and not rates.z.any()
    assert rates.w.shape == state.w.shape and not rates.w.any()


@pytest.mark.parametrize("nonhydrostatic", (True, False))
@pytest.mark.parametrize("nz, bar", ((10, 1.3e-2), (20, 4.2e-3), (40, 1.2e-3)))
def test_rest_over_a_hill(nz, bar, nonhydrostatic):
    config = DycoreConfig((nz, 1, 6 * nz), 1.2e5 / (6 * nz), nonhydrostatic=nonhydrostatic)
    state, column = hill_at_rest(config, PLANET)
    slope = slopes(state, config, PLANET, column)
    rates, _ = motion(state, slope, 0 * state.mass, config, PLANET, column)
    assert np.abs(rates.wind[0]).max() < bar

    # negative control: the pressure in the middle of the lowest layer, taken for that at the ground
    half_layer = np.zeros_like(slope.z)
    half_layer[-1] = .5 * PLANET.g0 * state.mass[-1]
    rates, _ = motion(state, slope._replace(z=slope.z - half_layer), 0 * state.mass, config, PLANET, column)
    assert np.abs(rates.wind[0]).max() > .2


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
