"""Planet constants and the thermodynamics of dry air, vapour and condensate (equation set, section 4)."""

import ast
import tokenize
from pathlib import Path

import numpy as np
import pytest

from climt_fv.dycore.thermo import (balanced_temperature, enthalpies, gibbs, latent_heat, mixture,
                                    pressure_temperature, sigma)
from climt_fv.planet import Planet

PLANET = Planet.earth()
SHAPE = (4, 5, 6)
RNG = np.random.default_rng(3)
T = RNG.uniform(180., 350., SHAPE)
PRESSURE = RNG.uniform(1e3, 1e5, SHAPE)
M = RNG.uniform(10., 1000., SHAPE)
R_C = RNG.uniform(0., .02, SHAPE)
Q = RNG.uniform(0., 1., SHAPE) * (1 - R_C)


def water_of(species):
    return (M * Q, M * R_C)[:species]


def state_of(water, planet=PLANET):
    """(entropy, thickness) of the layers at T and PRESSURE."""
    R, _ = mixture(M, water, planet)
    return M * sigma(T, PRESSURE, M, water, planet), M * R * T / PRESSURE


def test_earth_and_diluted():
    assert PLANET == (6.371e6, 7.292e-5, 9.81, 287., 1004., 461.5, 1860., 4186., 2.5e6, 300., 1e5)
    assert PLANET.diluted() == PLANET._replace(r_vap=287., cp_vap=1004., cp_cond=1004.)


@pytest.mark.parametrize("species", (0, 1, 2))
def test_equation_of_state_round_trip(species):
    water = water_of(species)
    entropy, thickness = state_of(water)
    p2, T2 = pressure_temperature(M, entropy, water, thickness, PLANET)
    np.testing.assert_allclose(T2, T, rtol=1e-12)
    np.testing.assert_allclose(p2, PRESSURE, rtol=1e-12)


@pytest.mark.parametrize("species", (0, 1, 2))
def test_balanced_temperature_inverts_sigma(species):
    water = water_of(species)
    entropy, _ = state_of(water)
    np.testing.assert_allclose(balanced_temperature(M, entropy, water, PRESSURE, PLANET), T, rtol=1e-12)


def test_dry_sigma_is_potential_temperature():
    theta = T * (PLANET.p_ref / PRESSURE) ** (PLANET.r_dry / PLANET.cp_dry)
    np.testing.assert_allclose(sigma(T, PRESSURE, M, (), PLANET), PLANET.cp_dry * np.log(theta / PLANET.t_ref),
                               rtol=1e-13)


@pytest.mark.parametrize("species", (1, 2))
def test_no_vapour_matches_dry_bit_for_bit(species):
    nothing = (0 * M,) * species
    entropy, thickness = state_of(())
    np.testing.assert_array_equal(sigma(T, PRESSURE, M, nothing, PLANET), sigma(T, PRESSURE, M, (), PLANET))
    for a, b in zip(pressure_temperature(M, entropy, nothing, thickness, PLANET),
                    pressure_temperature(M, entropy, (), thickness, PLANET)):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(balanced_temperature(M, entropy, nothing, PRESSURE, PLANET),
                                  balanced_temperature(M, entropy, (), PRESSURE, PLANET))


def test_only_the_sum_of_the_condensates_counts():
    parts = M * Q, .25 * M * R_C, .75 * M * R_C
    for got, want in zip(mixture(M, parts, PLANET), mixture(M, (M * Q, M * R_C), PLANET)):
        np.testing.assert_allclose(got, want, rtol=1e-15)


def test_latent_heat_is_the_difference_of_enthalpies():
    h_dry, h_vapour, h_condensate = enthalpies(T, PLANET)
    np.testing.assert_allclose(h_vapour - h_condensate, latent_heat(T, PLANET), rtol=1e-12)
    np.testing.assert_allclose(h_dry, PLANET.cp_dry * T, rtol=1e-15)
    np.testing.assert_allclose(np.diff(h_condensate.ravel()), PLANET.cp_cond * np.diff(T.ravel()), rtol=1e-9)
    assert latent_heat(PLANET.t_ref, PLANET) == PLANET.latent_ref


def test_mixture_sigma_is_the_weighted_sum():
    h = enthalpies(T, PLANET)
    g = gibbs(T, PRESSURE, PLANET)
    fractions = (1 - Q - R_C, Q, R_C)
    total = sum(x * (h_i - g_i) / T for x, h_i, g_i in zip(fractions, h, g))
    np.testing.assert_allclose(sigma(T, PRESSURE, M, water_of(2), PLANET), total, rtol=1e-12)


def test_diluted_vapour_changes_no_thermodynamics():
    diluted = PLANET.diluted()
    entropy, thickness = state_of(())
    for a, b in zip(pressure_temperature(M, entropy, (M * Q,), thickness, diluted),
                    pressure_temperature(M, entropy, (), thickness, PLANET)):
        np.testing.assert_allclose(a, b, rtol=1e-14)
    np.testing.assert_array_equal(latent_heat(T, diluted), np.full(SHAPE, PLANET.latent_ref))


@pytest.mark.parametrize("q", (1., -1e-6))
def test_pure_vapour_and_slightly_negative_vapour_are_finite(q):
    water = (M * q,)
    entropy, thickness = state_of(water)
    p, temperature = pressure_temperature(M, entropy, water, thickness, PLANET)
    np.testing.assert_allclose(p, PRESSURE, rtol=1e-12)
    np.testing.assert_allclose(temperature, T, rtol=1e-12)
    assert np.all(np.isfinite(entropy))
    assert np.all(np.isfinite(balanced_temperature(M, entropy, water, PRESSURE, PLANET)))


def test_diluted_condensate_still_loads_the_air():
    """It has weight and no volume, so it lowers R, as the docstring of ``Planet.diluted`` says."""
    diluted = PLANET.diluted()
    R, cp = mixture(M, (M * Q, M * R_C), diluted)
    np.testing.assert_allclose(R, (1 - R_C) * diluted.r_dry, rtol=1e-14)
    np.testing.assert_allclose(cp, diluted.cp_dry, rtol=1e-14)


def test_no_constants_in_the_package():
    """No literal in climt_fv/dycore, cases/ excepted, has the value of a planet constant."""
    constants = {9.81, 9.80665, 6.371e6, 7.292e-5, 287., 1004., 461.5, 1860., 4186., 2.5e6}
    package = Path(__file__).resolve().parents[1] / "climt_fv" / "dycore"
    paths = [path for path in package.rglob("*.py") if "cases" not in path.relative_to(package).parts]
    assert paths
    found = []
    for path in paths:
        with path.open("rb") as source:
            for token in tokenize.tokenize(source.readline):
                if token.type == tokenize.NUMBER and ast.literal_eval(token.string) in constants:
                    found.append(f"{path.name}:{token.start[0]} {token.string}")
    assert not found
