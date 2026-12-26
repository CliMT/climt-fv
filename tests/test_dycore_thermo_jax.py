"""Mixture thermodynamics: NumPy against JAX, with the planet traced."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.dycore.thermo import (balanced_temperature, enthalpies, gibbs, latent_heat, mixture,  # noqa: E402
                                    pressure_slopes, pressure_temperature, sigma)
from climt_fv.planet import Planet  # noqa: E402

PLANET = Planet.earth()
SHAPE = (3, 4, 5)
RNG = np.random.default_rng(4)
T = RNG.uniform(180., 350., SHAPE)
PRESSURE = RNG.uniform(1e3, 1e5, SHAPE)
M = RNG.uniform(10., 1000., SHAPE)
R_C = RNG.uniform(0., .02, SHAPE)
Q = RNG.uniform(0., 1., SHAPE) * (1 - R_C)


def everything(T, p, mass, water, planet):
    R, cp = mixture(mass, water, planet)
    entropy = mass * sigma(T, p, mass, water, planet)
    return (R, cp, entropy, pressure_temperature(mass, entropy, water, mass * R * T / p, planet),
            balanced_temperature(mass, entropy, water, p, planet), latent_heat(T, planet),
            enthalpies(T, planet), gibbs(T, p, planet))


@pytest.mark.parametrize("species", (0, 1, 2))
def test_numpy_and_jax_agree(species):
    water = (M * Q, M * R_C)[:species]
    expected = everything(T, PRESSURE, M, water, PLANET)
    got = jax.jit(everything)(jnp.asarray(T), jnp.asarray(PRESSURE), jnp.asarray(M),
                              tuple(map(jnp.asarray, water)), PLANET)
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected)):
        assert a.dtype == jnp.float64
        np.testing.assert_allclose(a, b, rtol=1e-12)


def test_single_precision_is_refused():
    single = jnp.asarray(T, dtype=jnp.float32)
    with pytest.raises(JaxPrecisionError):
        sigma(single, jnp.asarray(PRESSURE), jnp.asarray(M), (), PLANET)


@pytest.mark.parametrize("species", (0, 1, 2))
def test_pressure_slopes_are_the_derivatives_of_the_pressure(species):
    mass, water = jnp.asarray(M), tuple(map(jnp.asarray, (M * Q, M * R_C)[:species]))
    R, _ = mixture(M, (M * Q, M * R_C)[:species], PLANET)
    entropy = mass * sigma(jnp.asarray(T), jnp.asarray(PRESSURE), mass, water, PLANET)
    depth = jnp.asarray(M * R * T / PRESSURE)

    def total(mass, entropy, water, depth):
        return pressure_temperature(mass, entropy, water, depth, PLANET)[0].sum()

    p, _ = pressure_temperature(mass, entropy, water, depth, PLANET)
    got = pressure_slopes(mass, entropy, water, depth, p, PLANET)
    expected = jax.grad(total, argnums=(0, 1, 2, 3))(mass, entropy, water, depth)
    assert len(got.water) == species
    for a, b in zip(jax.tree_util.tree_leaves(got), jax.tree_util.tree_leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-11)
