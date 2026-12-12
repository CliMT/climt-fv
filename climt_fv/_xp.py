"""Array-namespace selection, JAX precision checks and tree helpers.

This module never imports ``jax`` at module level: JAX is detected through
``sys.modules`` so that ``import climt_fv`` stays JAX-free.
"""

import sys
import types

import numpy as np


class JaxPrecisionError(RuntimeError):
    """Raised when a JAX path is used without 64-bit floating-point precision."""


def is_jax_array(x) -> bool:
    """True for a ``jax.Array`` (including tracers). Never imports jax."""
    jax = sys.modules.get("jax")
    if jax is None:
        return False
    return isinstance(x, jax.Array)


def require_x64(*arrays) -> None:
    """Raise JaxPrecisionError unless JAX x64 mode is on and every floating JAX
    array among ``arrays`` is float64. Dtypes and the x64 flag are static, so
    this is safe under ``jit`` and ``vmap``."""
    import jax
    import jax.numpy as jnp

    if not jax.config.jax_enable_x64:
        raise JaxPrecisionError(
            "climt-fv's JAX paths require 64-bit floating-point precision, "
            "but JAX x64 mode is disabled. Enable it before creating JAX "
            'arrays with: jax.config.update("jax_enable_x64", True)'
        )
    for array in arrays:
        if not is_jax_array(array):
            continue
        if jnp.issubdtype(array.dtype, jnp.floating) and array.dtype != jnp.float64:
            raise JaxPrecisionError(
                f"climt-fv's JAX paths require float64 arrays, got {array.dtype}. "
                "Enable 64-bit mode before creating JAX arrays with: "
                'jax.config.update("jax_enable_x64", True), and do not pass an '
                "explicit lower-precision dtype."
            )


def namespace(*arrays) -> types.ModuleType:
    """Return ``jax.numpy`` if any argument is a JAX array, else ``numpy``.

    On the JAX path ``require_x64(*arrays)`` is called first."""
    if any(is_jax_array(a) for a in arrays):
        require_x64(*arrays)
        return sys.modules["jax"].numpy
    return np


def _is_namedtuple(x) -> bool:
    return isinstance(x, tuple) and hasattr(x, "_fields")


def tree_map(fn, *trees):
    """Apply ``fn`` leafwise over trees of matching structure.

    Containers are tuple, list, dict and NamedTuple (structure preserved);
    everything else (arrays, scalars) is a leaf."""
    first = trees[0]
    if isinstance(first, dict):
        return {k: tree_map(fn, *(t[k] for t in trees)) for k in first}
    if _is_namedtuple(first):
        return type(first)(*(tree_map(fn, *xs) for xs in zip(*trees)))
    if isinstance(first, (tuple, list)):
        return type(first)(tree_map(fn, *xs) for xs in zip(*trees))
    return fn(*trees)
