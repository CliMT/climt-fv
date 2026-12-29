"""How the configurations take a ``Transport`` for each field, and their old options, which go after one release."""

import sys
import warnings
from dataclasses import replace
from typing import NamedTuple

from climt_fv.tracers import check_options
from climt_fv.transport import Transport


class OldName:
    """The default of an old option. It counts as not given, and reading the option from a configuration raises an
    AttributeError that names the fields to read instead: a value handed on to another configuration would otherwise
    pass for one that is not given, and the defaults would come in silence."""

    def __init__(self, name, read):
        self._words = f"{name} is an old name and holds no value; read {read}"

    def __repr__(self):
        return self._words

    def __get__(self, config, owner=None):
        # dataclasses reads it from the class, and dataclasses.replace from a configuration, to hand it on
        if config is None or sys._getframe(1).f_globals.get("__name__") == "dataclasses":
            return self
        raise AttributeError(self._words)


class Allowed(NamedTuple):
    """What a model can do with a field."""

    schemes: tuple
    limiters: tuple
    positive: bool
    instead: str = ""       # why it cannot be kept at or above 0, or what to do instead


def settle(config, defaults, allowed, old, stacklevel=4):
    """Set the fields of the frozen ``config`` that say how it carries what it moves; call it in ``__post_init__``.

    ``defaults`` has the ``Transport`` of every such field, for those that ``config`` holds as None, and ``allowed`` the
    :class:`Allowed` of each. ``old[name] = (value, edit)`` is an old option, in the order in which they apply:
    ``edit(fields, value)`` gives the fields, a dict like ``defaults``, that it makes of ``fields``. One that is an
    :class:`OldName` was not given. The others give one DeprecationWarning, which shows the fields that they change.

    ``dataclasses.replace`` gives all fields of the old configuration beside a new option. So an old option beside some
    of the fields is refused, but beside all of them it edits what is there."""
    given = {name: getattr(config, name) for name in defaults if getattr(config, name) is not None}
    used = {name: how for name, how in old.items() if not isinstance(how[0], OldName)}
    if used and 0 < len(given) < len(defaults):
        raise ValueError(f"{', '.join(used)} cannot stand beside {', '.join(given)}: give each field its Transport")
    fields = before = {**defaults, **given}
    for name, how in fields.items():
        if not isinstance(how, Transport):
            raise ValueError(f"{name} must be a climt_fv.transport.Transport, got {how!r}")
    for value, edit in used.values():
        fields = edit(fields, value)
    for name, how in fields.items():
        _check(name, how, allowed[name])
        object.__setattr__(config, name, how)
    if used:
        _warn(type(config).__name__, used, {name: how for name, how in fields.items() if how != before[name]},
              stacklevel)


def changed(fields, names, **changes):
    """``fields`` with ``changes`` made to the ``Transport`` of each of ``names``."""
    return {**fields, **{name: replace(fields[name], **changes) for name in names}}


def scheme_edit(option, names, schemes, no_eps=None):
    """The edit of an old ``option`` that is the scheme of the fields ``names``. ``no_eps`` is what to say of
    "weno5js"; without, it is one of the unknown."""
    def edit(fields, scheme):
        if scheme == "weno5js" and no_eps is not None:
            raise ValueError(no_eps)
        if scheme not in schemes:
            raise ValueError(f"{option} must be one of {schemes}, got {scheme!r}")
        return changed(fields, names, scheme=scheme)
    return edit


def tracer_options(limiter, positive, limiters):
    """The old options ``tracer_limiter`` and ``tracer_positive`` as :func:`settle` takes them. Every model has them."""
    def limit(fields, name):
        check_options(name, False, limiters)
        return changed(fields, ("tracers",), limiter=name)

    def keep_positive(fields, flag):
        check_options(None, flag, limiters)
        return changed(fields, ("tracers",), positive=flag)
    return {"tracer_limiter": (limiter, limit), "tracer_positive": (positive, keep_positive)}


def _check(name, how, allowed):
    if how.scheme not in allowed.schemes:
        raise ValueError(f"{name}={how!r}: the scheme {how.scheme!r} is not for {name}; use one of {allowed.schemes}")
    if how.limiter not in allowed.limiters:
        raise ValueError(f"{name}={how!r}: the limiter {how.limiter!r} is not for {name}; use one of "
                         f"{allowed.limiters}")
    if how.positive and not allowed.positive:
        raise ValueError(f"{name}={how!r}: {name} cannot have positive=True: {allowed.instead}")


def _warn(config, used, changed, stacklevel):
    # dataclasses.replace, or a case of the library, can stand between the caller and the configuration
    while sys._getframe(stacklevel).f_globals.get("__name__", "").partition(".")[0] in ("dataclasses", "climt_fv"):
        stacklevel += 1
    names = ", ".join(used)
    line = ", ".join(f"{name}={how!r}" for name, how in changed.items())
    warnings.warn(f"{config}: {names} will go after one release. " + (
        f"Write {config}(..., {line}) with climt_fv.Transport" if changed else
        "It changes nothing here, so leave it out"), DeprecationWarning, stacklevel + 1)
