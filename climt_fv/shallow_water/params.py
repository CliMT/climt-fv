"""Parameters, state and C-grid geometry of the shallow-water core.

Grid convention: face k lies between cells k - 1 and k; h (ny, nx) at
centres, u on x-faces, v on y-faces, vorticity and PV at corners.
Bounded axes have n + 1 faces, periodic axes n.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv.grids.cartesian import CartesianGrid

_WINDS = ("single", "double", "none")
_WALLS = ("no-slip", "free-slip")
_PV_SCHEMES = ("energy", "enstrophy")


@dataclass(frozen=True)
class SWParams:
    """Physical and numerical parameters (SI units); hashable for JAX."""

    Lx: float = 2.0e6
    Ly: float = 2.0e6
    nx: int = 100
    ny: int = 100
    periodic_x: bool = False
    periodic_y: bool = False
    f0: float = 1.0e-4
    beta: float = 2.0e-11
    gprime: float = 0.02
    H: float = 500.0
    rho0: float = 1025.0
    tau0: float = 0.1
    wind: str = "single"
    r: float = 2.0e-6
    A: float = 2.0e4
    gamma_h: float = 0.0
    walls: str = "no-slip"
    nonlinear: bool = False
    pv_scheme: str = "energy"

    def __post_init__(self):
        if self.wind not in _WINDS:
            raise ValueError(f"wind must be one of {_WINDS}, got {self.wind!r}")
        if self.walls not in _WALLS:
            raise ValueError(f"walls must be one of {_WALLS}, got {self.walls!r}")
        if self.pv_scheme not in _PV_SCHEMES:
            raise ValueError(f"pv_scheme must be one of {_PV_SCHEMES}, got {self.pv_scheme!r}")
        for name in ("H", "gprime", "Lx", "Ly", "rho0"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        for name in ("nx", "ny"):
            n = getattr(self, name)
            if not isinstance(n, numbers.Integral) or isinstance(n, bool):
                raise ValueError(f"{name} must be an integer, got {n!r}")
            if n < 4:
                raise ValueError(f"{name} must be >= 4, got {getattr(self, name)!r}")
        for name in ("r", "A", "gamma_h"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if self.periodic_y and self.beta != 0:
            raise ValueError("periodic_y requires beta == 0 (f must be periodic in y)")

    def phys(self) -> "SWPhys":
        """The physical scalars of ``self`` as an ``SWPhys``."""
        return SWPhys(gprime=self.gprime, H=self.H, r=self.r, gamma_h=self.gamma_h, A=self.A)


class SWPhys(NamedTuple):
    """The physical scalars a run may change without recompiling under JAX.

    Each field is a Python float or a 0-d array: g′ (m s⁻²), H (m), r (s⁻¹),
    gamma_h (s⁻¹, damping of h − H) and A (m² s⁻¹). ``SWParams.phys()``
    gives the values of a parameter set; functions that take ``phys=None``
    read these scalars from it instead of from ``p``."""

    gprime: Any
    H: Any
    r: Any
    gamma_h: Any
    A: Any


def resolve_phys(p, phys):
    """``phys`` if given, else ``p.phys()``."""
    return p.phys() if phys is None else phys


class SWState(NamedTuple):
    """Prognostic fields: u (ny, nxu), v (nyv, nx), h (ny, nx)."""

    u: Any
    v: Any
    h: Any


class SWGeometry(NamedTuple):
    """Spacings, coordinates, Coriolis, wind stress and wall masks."""

    dx: float
    dy: float
    x_c: np.ndarray
    y_c: np.ndarray
    x_f: np.ndarray
    y_f: np.ndarray
    f_u: np.ndarray
    f_v: np.ndarray
    f_q: np.ndarray
    tau_u: np.ndarray
    wall_u: np.ndarray
    wall_v: np.ndarray
    grid: CartesianGrid


def _face_counts(p):
    nxu = p.nx + (0 if p.periodic_x else 1)
    nyv = p.ny + (0 if p.periodic_y else 1)
    return nxu, nyv


def geometry(p: SWParams) -> SWGeometry:
    """C-grid geometry for ``p`` (NumPy arrays)."""
    nxu, nyv = _face_counts(p)
    dx = p.Lx / p.nx
    dy = p.Ly / p.ny
    x_c = (np.arange(p.nx) + 0.5) * dx
    y_c = (np.arange(p.ny) + 0.5) * dy
    x_f = np.arange(nxu) * dx
    y_f = np.arange(nyv) * dy

    def coriolis(y):
        return (p.f0 + p.beta * (y - p.Ly / 2))[:, None]

    f_u = coriolis(y_c)
    f_v = coriolis(y_f)
    f_q = coriolis(y_f)  # corners share the rows of v
    k = {"single": 1.0, "double": 2.0, "none": 0.0}[p.wind]
    if k == 0.0:
        tau_u = np.zeros((p.ny, 1))
    else:
        tau_u = (-p.tau0 * np.cos(k * math.pi * y_c / p.Ly))[:, None]
    wall_u = np.zeros(nxu, bool)
    wall_v = np.zeros(nyv, bool)
    if not p.periodic_x:
        wall_u[[0, -1]] = True
    if not p.periodic_y:
        wall_v[[0, -1]] = True
    grid = CartesianGrid((p.ny, p.nx), (dy, dx), (p.periodic_y, p.periodic_x))
    return SWGeometry(dx, dy, x_c, y_c, x_f, y_f, f_u, f_v, f_q, tau_u, wall_u, wall_v, grid)


def rest_state(p: SWParams, xp=np, phys=None) -> SWState:
    """State at rest: u = v = 0, h = H (float64 arrays from ``xp``); H from
    ``phys`` if given."""
    nxu, nyv = _face_counts(p)
    H = resolve_phys(p, phys).H
    return SWState(
        u=xp.zeros((p.ny, nxu), dtype=xp.float64),
        v=xp.zeros((nyv, p.nx), dtype=xp.float64),
        h=xp.full((p.ny, p.nx), H, dtype=xp.float64),
    )
