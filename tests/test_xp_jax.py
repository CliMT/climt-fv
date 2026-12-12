import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import JaxPrecisionError, namespace, require_x64  # noqa: E402
from tests.helpers import numpy_vs_jax  # noqa: E402


def test_namespace_jax():
    assert namespace(jnp.zeros(2)) is jax.numpy


def test_require_x64_rejects_float32():
    with pytest.raises(JaxPrecisionError, match="jax_enable_x64"):
        require_x64(jnp.zeros(2, dtype=jnp.float32))


def test_require_x64_rejects_x64_off():
    try:
        jax.config.update("jax_enable_x64", False)
        with pytest.raises(JaxPrecisionError, match='jax.config.update\\("jax_enable_x64", True\\)'):
            require_x64()
    finally:
        jax.config.update("jax_enable_x64", True)


def test_namespace_enforces_x64():
    with pytest.raises(JaxPrecisionError):
        namespace(jnp.zeros(2, dtype=jnp.float32))


def test_numpy_vs_jax_helper_smoke():
    numpy_vs_jax(lambda x: x**2, (np.arange(3.),), {})
