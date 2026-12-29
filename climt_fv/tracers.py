"""Any number of passive tracers in one array, the tracers along its first axis.

A model keeps in ``state.tracers`` what it moves: the amount per area, or in a model of constant density the
concentration. ``()`` stands for no tracers, and so does any array of length 0, which ``jnp.asarray(())`` gives.
"""

import numpy as np

from climt_fv._xp import is_jax_array, namespace


def none(tracers):
    """Whether there are no tracers."""
    return len(tracers) == 0


def prepared(tracers, shape, *, positive=False):
    """``tracers`` as one float64 array (n, *shape), ``shape`` being that of the cells; ``()`` if there are none.

    A tuple or list of fields is stacked. Raises ValueError for another shape and, with ``positive``, for a tracer that
    is negative somewhere. Under ``jax.vmap`` the values are not known, and their sign is not checked."""
    wanted = f"tracers must have the shape (n, {', '.join(map(str, shape))}), n tracers on the cells of the config"
    if not isinstance(tracers, (tuple, list)) and np.ndim(tracers) == 0:
        raise ValueError(f"{wanted}; got a scalar")
    if none(tracers):
        return ()
    if isinstance(tracers, (tuple, list)):
        shapes = [np.shape(c) for c in tracers]
        if any(found != tuple(shape) for found in shapes):
            raise ValueError(f"{wanted}; got {len(shapes)} fields of the shapes {shapes}")
        tracers = namespace(*tracers).stack(tracers)
    if np.shape(tracers)[1:] != tuple(shape):
        raise ValueError(f"{wanted}; got {np.shape(tracers)}")
    tracers = namespace(tracers).asarray(tracers, dtype=float)
    if positive:
        _refuse_negative(tracers)
    return tracers


def _refuse_negative(tracers):
    for n, tracer in enumerate(tracers):
        least = tracer.min()
        try:
            negative = bool(least < 0)
        except Exception:       # a value that JAX does not know yet
            return
        if negative:
            raise ValueError(f"tracer {n} is {_number(least)} somewhere, but with positive=True in the config's "
                             "tracers none may start below 0: correct it, or leave positive out for one that may be "
                             "negative")


def _number(x):
    try:
        return f"{float(x):.6g}"
    except Exception:           # traced by jax.grad: it can be compared but not converted
        return "negative"


def each(function, tracers, *more):
    """``function(tracer, *partners)`` for every tracer, stacked. ``function`` returns one array.

    ``more`` are arrays with the same first axis as ``tracers``, which give each tracer its partners. A JAX array of
    tracers goes through ``jax.vmap``, so that compile time hardly grows with their number; NumPy tracers go one by one.
    Without tracers ``tracers`` itself comes back, since a JAX scan must return the kind it was given."""
    if none(tracers):
        return tracers
    namespace(tracers, *more)           # refuses single precision
    if is_jax_array(tracers):
        import jax

        return jax.vmap(function)(tracers, *more)
    out = [function(*fields) for fields in zip(tracers, *more, strict=True)]
    return namespace(*out).stack(out)


def without_rounding(after, before):
    """``after`` with 0 where it is below 0 by no more than 1e-14 of ``before``, what the cell held before the step.

    A sink that takes all of a tracer leaves rounding of either sign, and a run that keeps its tracers at or above 0
    must be able to start from what is left. A sink that took more than there was still shows."""
    xp = namespace(after, before)
    return xp.where((after < 0) & (after >= -1e-14 * xp.abs(before)), 0., after)


def finite(tracers):
    """Whether every value of every tracer is finite."""
    if none(tracers):
        return True
    xp = namespace(tracers)
    return xp.all(xp.isfinite(tracers))


def check_options(limiter, positive, limiters):
    """Raise ValueError unless a config's ``tracer_limiter`` is in ``limiters`` and ``tracer_positive`` a boolean."""
    if isinstance(limiter, (tuple, list)) or limiter not in limiters:
        raise ValueError(f"tracer_limiter must be one of {limiters}, for all tracers, got {limiter!r}")
    if not isinstance(positive, (bool, np.bool_)):
        raise ValueError(f"tracer_positive must be True or False, got {positive!r}")
