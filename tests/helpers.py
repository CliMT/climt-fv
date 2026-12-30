"""Test helpers: exact cell means and NumPy/JAX comparison utilities."""

import functools

import numpy as np

from climt_fv._xp import tree_map

_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def cell_means(F, edges) -> np.ndarray:
    """12-point Gauss-Legendre mean of ``F`` over each cell [edges[i], edges[i+1]]."""
    edges = np.asarray(edges, dtype=float)
    a, b = edges[:-1], edges[1:]
    half = 0.5 * (b - a)
    x = 0.5 * (a + b)[:, None] + half[:, None] * _GL_X[None, :]
    return 0.5 * np.sum(_GL_W[None, :] * np.asarray(F(x), dtype=float), axis=1)


def _leaves(tree):
    out = []
    tree_map(lambda x: out.append(x), tree)
    return out


def assert_tree_allclose(a, b, rtol=1e-12, atol_scale=1e-14):
    """Leafwise allclose with atol = atol_scale * max|b| per leaf. NaN is never close, not to NaN either."""
    la, lb = _leaves(a), _leaves(b)
    assert len(la) == len(lb), f"tree sizes differ: {len(la)} vs {len(lb)}"
    for x, y in zip(la, lb):
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape, f"shapes differ: {x.shape} vs {y.shape}"
        atol = atol_scale * (float(np.max(np.abs(y))) if y.size else 0.0)
        np.testing.assert_allclose(x, y, rtol=rtol, atol=atol, equal_nan=False)


def compiled_chunks():
    """The number of chunks that the run loop has compiled, counted from empty caches.

    All jitted functions with static arguments share one cache of 8192 entries in JAX. Late in a full run of the tests
    it is full, and JAX 0.10, the last for Python 3.11, then adds no entry for what it compiles."""
    import jax
    from climt_fv.driver import _jax_chunk
    jax.clear_caches()
    return _jax_chunk()._cache_size()


def numpy_vs_jax(fn, args, static_kwargs, rtol=1e-12):
    """Compare ``fn`` on NumPy args with ``jax.jit(partial(fn, **static_kwargs))``
    on jnp copies of the same args."""
    import jax
    import jax.numpy as jnp

    expected = fn(*args, **static_kwargs)
    jargs = tree_map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, args)
    got = jax.jit(functools.partial(fn, **static_kwargs))(*jargs)
    assert_tree_allclose(got, expected, rtol=rtol)
    return got


def check_vmap(fn, args, static_kwargs, batch=3):
    """Stack ``batch`` perturbed copies of ``args`` on a new axis 0 and compare
    ``jax.vmap`` against a Python loop."""
    import jax
    import jax.numpy as jnp

    f = functools.partial(fn, **static_kwargs)

    def perturbed(k):
        return tree_map(lambda x: x * (1.0 + 0.01 * k) if isinstance(x, np.ndarray) else x, args)

    copies = [perturbed(k) for k in range(batch)]
    stacked = tree_map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *copies)
    got = jax.vmap(f)(*stacked)
    looped = [f(*tree_map(jnp.asarray, c)) for c in copies]
    expected = tree_map(lambda *xs: np.stack([np.asarray(x) for x in xs]), *looped)
    assert_tree_allclose(got, expected)
    return got
