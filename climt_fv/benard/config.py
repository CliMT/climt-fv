"""The configuration of the Boussinesq box: its grid and its switches. Static under ``jax.jit``."""

import numbers
from dataclasses import dataclass

import numpy as np

from climt_fv.reconstruct import SCHEMES

_LIMITERS = (None, "monotone", "positive")
_LOWER = ("plate", "bulk")


@dataclass(frozen=True)
class BoussinesqConfig:
    """Grid and switches of the Boussinesq box.

    ``shape`` is (nz, ny, nx) cells and ``size`` the lengths in x and y over the depth between the plates.
    ``scalar_scheme`` and ``momentum_scheme`` are schemes of ``climt_fv.reconstruct`` other than "weno5js"; ``limiter``
    is one of ``climt_fv.limiters`` and acts on b and q, not on the winds; "positive" acts on q only, because b has no
    sign and would become first order wherever it is negative, so without ``moist`` "positive" limits nothing.
    ``moist`` adds vapour and rain. ``lower`` is "plate" (b and q diffuse from the lower plate) or "bulk" (a bulk
    formula gives their fluxes there), and ``slip`` says whether the (lower, upper) plate is free-slip."""

    shape: tuple
    size: tuple = (1.0, 1.0)
    hydrostatic: bool = False
    scalar_scheme: str = "upwind3"
    momentum_scheme: str = "upwind3"
    limiter: str | None = None
    moist: bool = False
    lower: str = "plate"
    slip: tuple = (False, False)

    def __post_init__(self):
        for name in ("shape", "size", "slip"):
            try:
                object.__setattr__(self, name, tuple(getattr(self, name)))
            except TypeError:
                raise ValueError(f"{name} must be a sequence, got {getattr(self, name)!r}") from None
        if len(self.shape) != 3 or not all(isinstance(n, numbers.Integral) and n >= 1 for n in self.shape):
            raise ValueError(f"shape must be three integers (nz, ny, nx) >= 1, got {self.shape!r}")
        if len(self.size) != 2 or not all(isinstance(length, numbers.Real) and length > 0 for length in self.size):
            raise ValueError(f"size must be two lengths > 0 (x, y), got {self.size!r}")
        if len(self.slip) != 2 or not all(isinstance(free, (bool, np.bool_)) for free in self.slip):
            raise ValueError(f"slip must be two booleans (lower, upper), got {self.slip!r}")
        for name in ("hydrostatic", "moist"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False, got {getattr(self, name)!r}")
        for name, allowed in (("scalar_scheme", SCHEMES), ("momentum_scheme", SCHEMES), ("limiter", _LIMITERS),
                              ("lower", _LOWER)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        for name in ("scalar_scheme", "momentum_scheme"):
            if getattr(self, name) == "weno5js":
                raise ValueError(f"{name} cannot be 'weno5js': it needs an eps in the units of the field squared, "
                                 "which the configuration does not hold; use 'weno5z'")

    @property
    def spacing(self):
        """(dz, dy, dx), in units of the depth."""
        nz, ny, nx = self.shape
        return 1.0 / nz, self.size[1] / ny, self.size[0] / nx
