"""The configuration of the Boussinesq box: its grid and its switches. Static under ``jax.jit``."""

import numbers
from dataclasses import InitVar, dataclass

import numpy as np

from climt_fv._transport_options import Allowed, OldName, changed, scheme_edit, settle, tracer_options
from climt_fv.reconstruct import SCHEMES
from climt_fv.transport import BOUNDED, UNLIMITED, Transport

_SCHEMES = tuple(scheme for scheme in SCHEMES if scheme != "weno5js")   # it needs an eps, which a Transport lacks
_LIMITERS = (None, "monotone", "positive", "colella_sekora")
_OLD_LIMITERS = (None, "monotone", "positive")
_LOWER = ("plate", "bulk")
_FIELDS = ("b", "q", "winds")


def _limit(fields, limiter):
    """The old option ``limiter``. "positive" would make b, which has no sign, first order wherever it is negative."""
    if limiter not in _OLD_LIMITERS:
        raise ValueError(f"limiter must be one of {_OLD_LIMITERS}, got {limiter!r}")
    fields = changed(fields, ("b",), limiter=None if limiter == "positive" else limiter)
    return changed(fields, ("q",), limiter=limiter)


@dataclass(frozen=True)
class BoussinesqConfig:
    """Grid and switches of the Boussinesq box.

    ``shape`` is (nz, ny, nx) cells and ``size`` the lengths in x and y over the depth between the plates.
    ``b``, ``q``, ``momentum`` and ``tracers``, each a ``climt_fv.Transport``, say how these are carried; None is
    ``BOUNDED`` for the tracers and ``UNLIMITED`` for the others. ``tracers`` can also be a tuple with one for each
    tracer. The limiter "positive" is for q and the tracers only,
    because b has no sign and would become first order wherever it is negative; momentum takes no limiter. With
    ``positive=True``, for the tracers only, none falls below 0; leave it off for one that may be negative. The face
    values of the tracers always drop to first order at a plate.
    ``moist`` adds vapour and rain. ``lower`` is "plate" (b and q diffuse from the lower plate) or "bulk" (a bulk
    formula gives their fluxes there), and ``slip`` says whether the (lower, upper) plate is free-slip.

    ``extrapolate`` names the fields, of "b", "q" and "winds", whose face values next to the plates come from values
    extrapolated beyond them (``walls="extrapolate"`` of ``climt_fv.face_value``). The others drop to first order where
    an upwind-biased scheme carries air out of the cell at a plate. For b that gives the air an excess of buoyancy which
    can keep up a weak flow below the onset of convection; ("b",) removes it. For q the limiter then no longer keeps
    the face values within bounds next to the plates.

    ``scalar_scheme`` (of b, q and the tracers), ``momentum_scheme``, ``limiter`` (of b and q; "positive" of q alone),
    ``tracer_limiter`` and ``tracer_positive`` are old names, for one release. They can be given and not read."""

    shape: tuple
    size: tuple = (1.0, 1.0)
    hydrostatic: bool = False
    scalar_scheme: InitVar[str] = OldName("scalar_scheme", "config.b, .q and .tracers")
    momentum_scheme: InitVar[str] = OldName("momentum_scheme", "config.momentum.scheme")
    limiter: InitVar[str | None] = OldName("limiter", "config.b.limiter and config.q.limiter")
    moist: bool = False
    lower: str = "plate"
    slip: tuple = (False, False)
    extrapolate: tuple = ()
    tracer_limiter: InitVar[str | None] = OldName("tracer_limiter", "config.tracers.limiter")
    tracer_positive: InitVar[bool] = OldName("tracer_positive", "config.tracers.positive")
    b: Transport = None
    q: Transport = None
    momentum: Transport = None
    tracers: Transport = None

    def __post_init__(self, scalar_scheme, momentum_scheme, limiter, tracer_limiter, tracer_positive):
        if isinstance(self.extrapolate, str):
            raise ValueError(f"extrapolate must be a tuple of names out of {_FIELDS}, got {self.extrapolate!r}")
        for name in ("shape", "size", "slip", "extrapolate"):
            try:
                object.__setattr__(self, name, tuple(getattr(self, name)))
            except TypeError:
                raise ValueError(f"{name} must be a sequence, got {getattr(self, name)!r}") from None
        if len(self.shape) != 3 or not all(
                isinstance(n, numbers.Integral) and not isinstance(n, bool) and n >= 1 for n in self.shape):
            raise ValueError(f"shape must be three integers (nz, ny, nx) >= 1, got {self.shape!r}")
        if len(self.size) != 2 or not all(
                isinstance(length, numbers.Real) and 0 < length < np.inf for length in self.size):
            raise ValueError(f"size must be two finite lengths > 0 (x, y), got {self.size!r}")
        if len(self.slip) != 2 or not all(isinstance(free, (bool, np.bool_)) for free in self.slip):
            raise ValueError(f"slip must be two booleans (lower, upper), got {self.slip!r}")
        if not all(field in _FIELDS for field in self.extrapolate):
            raise ValueError(f"extrapolate must hold names out of {_FIELDS}, got {self.extrapolate!r}")
        for name in ("hydrostatic", "moist"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False, got {getattr(self, name)!r}")
        if self.lower not in _LOWER:
            raise ValueError(f"lower must be one of {_LOWER}, got {self.lower!r}")
        no_eps = ("{} cannot be 'weno5js': it needs an eps in the units of the field squared, which the configuration "
                  "does not hold; use 'weno5z'")
        of_signed = (None, "monotone", "colella_sekora")
        settle(self, {"b": UNLIMITED, "q": UNLIMITED, "momentum": UNLIMITED, "tracers": BOUNDED},
               {"b": Allowed(_SCHEMES, of_signed, False, "it has either sign"),
                "q": Allowed(_SCHEMES, _LIMITERS, False, "the box cannot cut vapour yet; the limiter \"positive\" "
                                                         "keeps its face values at or above 0"),
                "momentum": Allowed(_SCHEMES, (None,), False, "it has either sign"),
                "tracers": Allowed(_SCHEMES, _LIMITERS, True)},
               {"scalar_scheme": (scalar_scheme, scheme_edit("scalar_scheme", ("b", "q", "tracers"), SCHEMES,
                                                             no_eps.format("scalar_scheme"))),
                "momentum_scheme": (momentum_scheme, scheme_edit("momentum_scheme", ("momentum",), SCHEMES,
                                                                 no_eps.format("momentum_scheme"))),
                "limiter": (limiter, _limit),
                **tracer_options(tracer_limiter, tracer_positive, _OLD_LIMITERS)})

    @property
    def spacing(self):
        """(dz, dy, dx), in units of the depth."""
        nz, ny, nx = self.shape
        return 1.0 / nz, self.size[1] / ny, self.size[0] / nx
