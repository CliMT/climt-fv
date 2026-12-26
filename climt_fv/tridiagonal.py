"""Tridiagonal systems along axis 0, one for every column."""

import numpy as np

from climt_fv._xp import namespace


def solve(below, diagonal, above, right):
    """The x of ``below[k] x[k-1] + diagonal[k] x[k] + above[k] x[k+1] = right[k]``, with k along axis 0.

    All four arrays have the shape of ``right``; ``below[0]`` and ``above[-1]`` are not read. There is no pivoting,
    so the diagonal must dominate: ``|diagonal| > |below| + |above|`` in every row. NumPy and JAX arrays are accepted.
    """
    xp = namespace(below, diagonal, above, right)
    if xp is np:
        return _loop(below, diagonal, above, right)
    # float64 as in _loop: the values that a scan carries keep the type they start with
    return _scan(*(xp.asarray(a, dtype=float) for a in (below, diagonal, above, right)))


def _loop(below, diagonal, above, right):
    # ratio[k] is the entry above the diagonal of row k, after row k - 1 is eliminated and row k divided by its pivot
    # float64 whatever the type of ``right``: integers would be truncated
    ratio, x = np.empty(np.shape(right)), np.empty(np.shape(right))
    for k in range(len(right)):
        pivot = diagonal[k] - (below[k] * ratio[k - 1] if k else 0.)
        ratio[k] = above[k] / pivot
        x[k] = (right[k] - (below[k] * x[k - 1] if k else 0.)) / pivot
    for k in range(len(right) - 2, -1, -1):
        x[k] -= ratio[k] * x[k + 1]
    return x


def _scan(below, diagonal, above, right):
    from jax import lax
    from jax import numpy as jnp

    # Zero the two entries outside the matrix: nan times the zero that starts a scan would still be nan.
    below, above = below.at[0].set(0.), above.at[-1].set(0.)

    def eliminate(previous, row):
        ratio, value = previous
        lo, di, up, b = row
        pivot = di - lo * ratio
        new = up / pivot, (b - lo * value) / pivot
        return new, new

    def substitute(after, row):
        ratio, value = row
        x = value - ratio * after
        return x, x

    zero = jnp.zeros_like(right[0])
    _, eliminated = lax.scan(eliminate, (zero, zero), (below, diagonal, above, right))
    _, x = lax.scan(substitute, zero, eliminated, reverse=True)
    return x
