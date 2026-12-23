"""The configuration of the Boussinesq box: its grid and its switches. Static under ``jax.jit``."""

import numbers
from dataclasses import dataclass

from climt_fv.reconstruct import SCHEMES

_LIMITERS = (None, "monotone", "positive")
_LOWER = ("plate", "bulk")


@dataclass(frozen=True)
class BoussinesqConfig:
    """Grid and switches of the Boussinesq box.

    ``shape`` is (nz, ny, nx) cells and ``size`` the lengths in x and y over the depth between the plates.
    ``scalar_scheme`` and ``momentum_scheme`` are schemes of ``climt_fv.reconstruct``; ``limiter`` is one of
    ``climt_fv.limiters``. ``lower`` is "plate" or "bulk" (a bulk formula at the lower plate), and ``slip`` says
    whether the (lower, upper) plate is free-slip."""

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
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if len(self.shape) != 3 or not all(isinstance(n, numbers.Integral) and n >= 1 for n in self.shape):
            raise ValueError(f"shape must be three integers (nz, ny, nx) >= 1, got {self.shape!r}")
        if len(self.size) != 2 or not all(length > 0 for length in self.size):
            raise ValueError(f"size must be two lengths > 0 (x, y), got {self.size!r}")
        if len(self.slip) != 2:
            raise ValueError(f"slip must be (lower, upper), got {self.slip!r}")
        for name, allowed in (("scalar_scheme", SCHEMES), ("momentum_scheme", SCHEMES), ("limiter", _LIMITERS),
                              ("lower", _LOWER)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")

    @property
    def spacing(self):
        """(dz, dy, dx), in units of the depth."""
        nz, ny, nx = self.shape
        return 1.0 / nz, self.size[1] / ny, self.size[0] / nx
