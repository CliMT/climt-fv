"""The stacked array of tracers under JAX."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv import tracers  # noqa: E402
from climt_fv._xp import JaxPrecisionError  # noqa: E402

FIELDS = np.random.default_rng(0).random((2, 3, 4))


def smooth(c, flux):
    return c * flux[1:] + c**2


FLUX = np.random.default_rng(1).random((4, 4))


def test_each_agrees_with_numpy_whichever_side_is_a_jax_array():
    expected = tracers.each(lambda c: smooth(c, FLUX), FIELDS)
    fields, wind = jnp.asarray(FIELDS), jnp.asarray(FLUX)
    for c, flux in ((fields, FLUX), (FIELDS, wind), (fields, wind)):
        got = tracers.each(lambda one: smooth(one, flux), c)
        assert isinstance(got, jax.Array)
        np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_gradients_by_the_flux_and_by_the_tracers():
    def total(c, flux):
        return tracers.each(lambda one: smooth(one, flux), c).sum()

    by_flux = jax.grad(total, argnums=1)(FIELDS, jnp.asarray(FLUX))
    np.testing.assert_allclose(by_flux[1:], FIELDS.sum(axis=0), rtol=1e-12)
    np.testing.assert_allclose(jax.grad(total)(jnp.asarray(FIELDS), FLUX), FLUX[1:] + 2 * FIELDS, rtol=1e-12)


def test_no_tracers_pass_through_a_scan():
    assert tracers.prepared(jnp.zeros((0,)), (3, 4)) == ()
    end, _ = jax.lax.scan(lambda t, _: (tracers.each(lambda c: 2 * c, t), None), (), None, 3)
    assert end == ()


def test_prepared_takes_jax_arrays_and_works_under_vmap_and_grad():
    got = tracers.prepared(tuple(jnp.asarray(FIELDS)), (3, 4), positive=True)
    np.testing.assert_array_equal(got, FIELDS)
    assert got.dtype == jnp.float64
    prepare = lambda c: tracers.prepared(c, (3, 4), positive=True)                      # noqa: E731
    np.testing.assert_array_equal(jax.vmap(prepare)(jnp.asarray(FIELDS)[None]), FIELDS[None])
    np.testing.assert_array_equal(jax.grad(lambda c: prepare(c).sum())(jnp.asarray(FIELDS)), np.ones_like(FIELDS))
    with pytest.raises(ValueError, match="tracer 0"):
        prepare(-jnp.asarray(FIELDS))


def test_finite_can_be_traced():
    finite = jax.jit(tracers.finite)
    assert finite(jnp.asarray(FIELDS)) and not finite(jnp.asarray(FIELDS).at[1, 0, 0].set(jnp.nan))


def test_single_precision_is_refused():
    with pytest.raises(JaxPrecisionError):
        tracers.each(lambda c: 2 * c, jnp.asarray(FIELDS, dtype=jnp.float32))
