"""Finds the numba kernels, which run in place of the array code when every argument is NumPy's.

The array code of each operator defines it; its kernel is the same arithmetic, faster. Callers do not see which ran.
numba is loaded by the first call that can use it, never by ``import climt_fv``.
"""

import functools

import numpy as np


_PLAIN = {np.ndarray, float}
_FLOAT64 = np.dtype(float)


@functools.lru_cache(maxsize=None)
def kernels():
    """The module of the numba kernels, or None without a numba that works here."""
    try:
        from climt_fv import _air_column_numba
    except ImportError:
        return None
    return _air_column_numba


@functools.lru_cache(maxsize=None)
def layer_kernels():
    """The module of the kernels of ``climt_fv.layers``, or None as above."""
    try:
        from climt_fv import _layers_numba
    except ImportError:
        return None
    return _layers_numba


def numpy_only(*values):
    """Whether all values are NumPy arrays or plain numbers. A quick test that says False where it is not sure."""
    others = set(map(type, values)) - _PLAIN
    return not others or all(issubclass(kind, (int, np.number)) for kind in others)


def single(*values):
    """Whether each value is one number. The kernels take a constant only so, not one value for every column."""
    return all(type(x) is float or np.ndim(x) == 0 for x in values)


def ready(x, shape):
    """``x`` as the kernels take it: float64, contiguous, writeable, of ``shape``. It is copied only if it is not."""
    if type(x) is np.ndarray and x.dtype is _FLOAT64 and x.shape == shape and x.flags.carray:
        return x
    ready_x = np.empty(shape)
    ready_x[...] = x
    return ready_x
