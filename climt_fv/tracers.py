"""Any number of passive tracers in one array, the tracers along its first axis.

A model keeps in ``state.tracers`` what it moves: the amount per area, or in a model of constant density the
concentration. ``()`` stands for no tracers, and so does any array of length 0, which ``jnp.asarray(())`` gives.
"""

import numpy as np

from climt_fv._xp import is_jax_array, namespace


def none(tracers):
    """Whether there are no tracers."""
    return len(tracers) == 0


def choices(transports, count):
    """A ``climt_fv.Transport`` for each of ``count`` tracers. ``transports``, the ``tracers`` of a configuration, is
    one for all or a tuple with one for each, in the order of the tracers; ValueError for another length."""
    if not isinstance(transports, tuple):
        return (transports,) * count
    _one_for_each(transports, count)
    return transports


def _one_for_each(given, count):
    if len(given) != count:
        raise ValueError(f"the tracers of the configuration have {len(given)} Transports, but the state has {count} "
                         "tracers: give one Transport for all, or a tuple with one for each tracer")


def positive(transports):
    """Whether tracers carried as ``transports`` say are kept at or above 0: a bool, or a tuple of them."""
    if isinstance(transports, tuple):
        return tuple(how.positive for how in transports)
    return transports.positive


def kinds(transports):
    """The different ones of ``transports``, a list."""
    return list(dict.fromkeys(transports)) if isinstance(transports, tuple) else [transports]


def by_choice(function, transports, tracers, *more):
    """``function(transport, group, *partners)`` for every group of ``tracers`` that have the same ``Transport``.

    ``function`` returns an array with the first axis of its group, or a tuple of such arrays, and their entries come
    back in the order of ``tracers``. ``more`` are arrays with the same first axis, which give each tracer its partners;
    ``transports`` is that of :func:`choices`. If all have the same, ``function`` gets the arrays as they are, so the
    cost, and under JAX the time to compile, grows with the number of choices and not of tracers. Without tracers
    ``tracers`` itself comes back."""
    transports = choices(transports, len(tracers))
    if none(tracers):
        return tracers
    groups = {}
    for n, how in enumerate(transports):
        groups.setdefault(how, []).append(n)
    if len(groups) == 1:
        return function(transports[0], tracers, *more)
    parts = [function(how, *(field[np.array(group)] for field in (tracers, *more))) for how, group in groups.items()]
    back = np.argsort(np.concatenate(list(groups.values())))

    def joined(arrays):
        return namespace(*arrays).concatenate(arrays)[back]

    return tuple(map(joined, zip(*parts, strict=True))) if isinstance(parts[0], tuple) else joined(parts)


def prepared(tracers, shape, *, positive=False):
    """``tracers`` as one float64 array (n, *shape), ``shape`` being that of the cells; ``()`` if there are none.

    A tuple or list of fields is stacked. ``positive`` is one bool for all tracers or a tuple with one for each. Raises
    ValueError for another shape, for a tuple of another length and for a tracer with ``positive`` that is negative
    somewhere. Under ``jax.vmap`` the values are not known, and their sign is not checked."""
    wanted = f"tracers must have the shape (n, {', '.join(map(str, shape))}), n tracers on the cells of the config"
    if not isinstance(tracers, (tuple, list)) and np.ndim(tracers) == 0:
        raise ValueError(f"{wanted}; got a scalar")
    if isinstance(positive, tuple):
        _one_for_each(positive, len(tracers))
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
    for n, kept in enumerate(positive if isinstance(positive, tuple) else (positive,) * len(tracers)):
        if kept:
            _refuse_negative(n, tracers[n])
    return tracers


def _refuse_negative(n, tracer):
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


def mended(transports, after, before, rounding=without_rounding):
    """``rounding(after, before)`` for the tracers whose ``Transport`` has ``positive=True``; the others stay."""
    return by_choice(lambda how, end, start: rounding(end, start) if how.positive else end, transports, after, before)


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
