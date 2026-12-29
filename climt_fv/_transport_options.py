"""How the configurations take a ``Transport`` for each field, and their old options, which go after one release."""

import sys
import warnings
from typing import NamedTuple

from climt_fv.transport import Transport


class OldName:
    """The default of an old option, and what reading it from a configuration gives: no value, but words that name the
    fields to read instead. Whatever compares it, counts on it or looks it up raises them as a TypeError."""

    def __init__(self, name, read):
        self._words = f"{name} is an old name and holds no value; read {read}"

    def __repr__(self):
        return self._words

    def _refuse(self, *_):
        raise TypeError(self._words)

    __bool__ = __eq__ = __ne__ = __hash__ = __iter__ = __len__ = __getitem__ = __contains__ = _refuse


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
    :class:`OldName` was not given. The others give one DeprecationWarning, which shows the line to write.

    ``dataclasses.replace`` gives all fields of the old configuration beside a new option. So an old option beside some
    of the fields is refused, but beside all of them it edits what is there."""
    given = {name: getattr(config, name) for name in defaults if getattr(config, name) is not None}
    used = {name: how for name, how in old.items() if not isinstance(how[0], OldName)}
    if used and 0 < len(given) < len(defaults):
        raise ValueError(f"{', '.join(used)} cannot stand beside {', '.join(given)}: give each field its Transport")
    fields = {**defaults, **given}
    for name, how in fields.items():
        if not isinstance(how, Transport):
            raise ValueError(f"{name} must be a climt_fv.transport.Transport, got {how!r}")
    for value, edit in used.values():
        fields = edit(fields, value)
    for name, how in fields.items():
        _check(name, how, allowed[name])
        object.__setattr__(config, name, how)
    if used:
        _warn(type(config).__name__, used, {name: how for name, how in fields.items() if how != defaults[name]},
              stacklevel)


def _check(name, how, allowed):
    if how.scheme not in allowed.schemes:
        raise ValueError(f"{name}={how!r}: the scheme {how.scheme!r} is not for {name}; use one of {allowed.schemes}")
    if how.limiter not in allowed.limiters:
        raise ValueError(f"{name}={how!r}: the limiter {how.limiter!r} is not for {name}; use one of "
                         f"{allowed.limiters}")
    if how.positive and not allowed.positive:
        raise ValueError(f"{name}={how!r}: {name} cannot have positive=True: {allowed.instead}")


def _warn(config, used, changed, stacklevel):
    # dataclasses.replace stands between the caller and the configuration
    while sys._getframe(stacklevel).f_globals.get("__name__") == "dataclasses":
        stacklevel += 1
    names = ", ".join(used)
    line = ", ".join(f"{name}={how!r}" for name, how in changed.items())
    warnings.warn(f"{config}: {names} will go after one release. " + (
        f"Write {config}(..., {line}) with climt_fv.Transport" if changed else
        f"The fields have their default Transport, so leave {names} out"), DeprecationWarning, stacklevel + 1)
