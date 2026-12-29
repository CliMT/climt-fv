"""Parameters, state and C-grid geometry of the shallow-water core.

Grid convention: face k lies between cells k - 1 and k; h (ny, nx) at
centres, u on x-faces, v on y-faces, vorticity and PV at corners.
Bounded axes have n + 1 faces, periodic axes n.
"""

import math
import numbers
from dataclasses import InitVar, dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv._transport_options import Allowed, OldName, scheme_edit, settle, tracer_options
from climt_fv.cgrid import CGridMetrics
from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.reconstruct import SCHEMES
from climt_fv.transport import BOUNDED, Transport

_WINDS = ("single", "double", "none")
_WALLS = ("no-slip", "free-slip")
_PV_SCHEMES = ("energy", "enstrophy")
_SCALAR_SCHEMES = tuple(s for s in SCHEMES if s != "weno5js")   # weno5js needs an eps, which a Transport lacks
_TRACER_LIMITERS = (None, "monotone", "colella_sekora")
_COMPONENTS = ("x", "y")
_TIMES = ("step", "sin")
_FLATS = ("none", "west", "east")
_SIDES = ("west", "east")


@dataclass(frozen=True)
class WindSpec:
    """One wind-stress term τ₀ X(x) Y(y) T(t) of book eq. (C.7) (SI units).

    X = ½[1 + cos(2π(x − x_m)/dx)] for |x − x_m| < dx/2 and 0 outside
    (X ≡ 1 if ``x_m`` is None); ``x_flat`` = "west"/"east" sets X ≡ 1 on
    that side of x_m. Y has the same form about y_m with width dy, except
    that Y ≡ 1 for |y − y_m| < ``y_plateau`` and the cosine taper of width
    dy/2 starts there: Y = ½[1 + cos(2π(|y − y_m| − y_plateau)/dy)].
    T = 1 for ``time`` = "step" (switched on at t = 0), or sin(2πt/period)
    for "sin". ``component`` "x" forces u, "y" forces v.

    On a periodic axis the distance is that to the nearest image of the
    centre, so that a patch may lie across the seam; ``x_flat`` needs closed
    east and west walls."""

    component: str
    tau0: float
    x_m: float | None = None
    dx: float | None = None
    y_m: float | None = None
    dy: float | None = None
    x_flat: str = "none"
    y_plateau: float = 0.0
    time: str = "step"
    period: float | None = None

    def __post_init__(self):
        if self.component not in _COMPONENTS:
            raise ValueError(f"WindSpec.component must be one of {_COMPONENTS}, got {self.component!r}")
        if self.time not in _TIMES:
            raise ValueError(f"WindSpec.time must be one of {_TIMES}, got {self.time!r}")
        if self.x_flat not in _FLATS:
            raise ValueError(f"WindSpec.x_flat must be one of {_FLATS}, got {self.x_flat!r}")
        if self.time == "sin" and not (self.period is not None and self.period > 0):
            raise ValueError(f"WindSpec.time='sin' needs a period > 0, got {self.period!r}")
        for c, w in (("x_m", "dx"), ("y_m", "dy")):
            centre, width = getattr(self, c), getattr(self, w)
            if (centre is None) != (width is None):
                raise ValueError(f"WindSpec.{c} and WindSpec.{w} must be given together")
            if width is not None and not width > 0:
                raise ValueError(f"WindSpec.{w} must be > 0, got {width!r}")
        if self.x_m is None and self.x_flat != "none":
            raise ValueError("WindSpec.x_flat needs x_m and dx")
        if not self.y_plateau >= 0:
            raise ValueError(f"WindSpec.y_plateau must be >= 0, got {self.y_plateau!r}")
        if self.y_m is None and self.y_plateau != 0:
            raise ValueError("WindSpec.y_plateau needs y_m and dy")

    @property
    def omega(self) -> float:
        """2π/period for "sin", else 0."""
        return 2.0 * math.pi / self.period if self.time == "sin" else 0.0


@dataclass(frozen=True)
class SpongeSpec:
    """A double-ramp sponge of book eq. (C.3) next to one closed wall.

    The damping rate is c·Σⱼ rateⱼ (xⱼ − d)/xⱼ over the ramps with d < xⱼ,
    where d is the distance from the ``side`` wall, c = √(g′H) the mode's
    wave speed, and each ramp is (xⱼ in m, rateⱼ per unit c in m⁻¹). It damps
    u and h − H; v is untouched."""

    side: str
    ramps: tuple

    def __post_init__(self):
        if self.side not in _SIDES:
            raise ValueError(f"SpongeSpec.side must be one of {_SIDES}, got {self.side!r}")
        if len(self.ramps) == 0:
            raise ValueError("SpongeSpec.ramps must hold at least one (x_j, rate_j) pair")
        for ramp in self.ramps:
            if len(ramp) != 2 or not ramp[0] > 0 or not ramp[1] >= 0:
                raise ValueError(f"each sponge ramp must be (x_j > 0, rate_j >= 0), got {ramp!r}")


@dataclass(frozen=True)
class SWParams:
    """Physical and numerical parameters (SI units); hashable for JAX.

    ``tracers``, a ``climt_fv.Transport`` or a tuple with one for each tracer,
    says how their concentration is carried; None is ``BOUNDED``. The limiters are None, "monotone"
    and "colella_sekora". With ``positive=True`` no tracer falls below 0; it is
    not for one that may be negative. ``scalar_scheme``, ``tracer_limiter`` and
    ``tracer_positive`` are its old names, for one release: they can be given
    and not read."""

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
    winds: tuple = ()
    y0: float | None = None
    sponges: tuple = ()
    scalar_scheme: InitVar[str] = OldName("scalar_scheme", "p.tracers.scheme")
    tracer_limiter: InitVar[str | None] = OldName("tracer_limiter", "p.tracers.limiter")
    tracer_positive: InitVar[bool] = OldName("tracer_positive", "p.tracers.positive")
    tracers: Transport = None

    def __post_init__(self, scalar_scheme, tracer_limiter, tracer_positive):
        if self.wind not in _WINDS:
            raise ValueError(f"wind must be one of {_WINDS}, got {self.wind!r}")
        if self.walls not in _WALLS:
            raise ValueError(f"walls must be one of {_WALLS}, got {self.walls!r}")
        if self.pv_scheme not in _PV_SCHEMES:
            raise ValueError(f"pv_scheme must be one of {_PV_SCHEMES}, got {self.pv_scheme!r}")
        settle(self, {"tracers": BOUNDED}, {"tracers": Allowed(_SCALAR_SCHEMES, _TRACER_LIMITERS, True)},
               {"scalar_scheme": (scalar_scheme, scheme_edit("scalar_scheme", ("tracers",), _SCALAR_SCHEMES)),
                **tracer_options(tracer_limiter, tracer_positive, _TRACER_LIMITERS)})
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
        if not isinstance(self.winds, tuple) or not all(isinstance(w, WindSpec) for w in self.winds):
            raise ValueError(f"winds must be a tuple of WindSpec, got {self.winds!r}")
        if self.winds and self.wind != "none":
            raise ValueError(f"winds needs wind='none' (got wind={self.wind!r}); "
                             "the legacy wind and WindSpec terms do not combine")
        if self.periodic_x and any(w.x_flat != "none" for w in self.winds):
            raise ValueError("WindSpec.x_flat needs closed east/west walls (periodic_x=False): with periodic_x its "
                             "flat side would end in a jump; leave x_m out for a wind that is the same at every x")
        if not isinstance(self.sponges, tuple) or not all(isinstance(s, SpongeSpec) for s in self.sponges):
            raise ValueError(f"sponges must be a tuple of SpongeSpec, got {self.sponges!r}")
        if self.sponges and self.periodic_x:
            raise ValueError("sponges need closed east/west walls (periodic_x=False)")
        sides = [s.side for s in self.sponges]
        if len(set(sides)) != len(sides):
            raise ValueError(f"at most one sponge per side, got sides {sides}")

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
    """Prognostic fields: u (ny, nxu), v (nyv, nx), h (ny, nx), and any number n of passive tracers, (n, ny, nx).

    ``tracers`` holds amounts per area, h times the concentration; ``()`` is none."""

    u: Any
    v: Any
    h: Any
    tracers: Any = ()


class SWGeometry(NamedTuple):
    """Spacings, coordinates, Coriolis, wind stress, sponges and wall masks.

    ``tau_terms`` holds one ``(component, τ array in N m⁻², time, omega)``
    per ``WindSpec``: the array lives on u faces (ny, nxu) for "x" and on v
    faces (nyv, nx) for "y". ``sponge_u`` (1, nxu) and ``sponge_h`` (1, nx)
    hold Σ rateⱼ (xⱼ − d)/xⱼ in m⁻¹ (multiply by c for s⁻¹). ``metrics`` is
    what the operators read; ``geometry`` always fills it."""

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
    tau_terms: tuple = ()
    sponge_u: np.ndarray | None = None
    sponge_h: np.ndarray | None = None
    metrics: CGridMetrics | None = None


def _face_counts(p):
    nxu = p.nx + (0 if p.periodic_x else 1)
    nyv = p.ny + (0 if p.periodic_y else 1)
    return nxu, nyv


def _cgrid_metrics(p: SWParams) -> CGridMetrics:
    """The metrics of ``p``'s uniform grid, for the operators of ``climt_fv.cgrid``."""
    return CGridMetrics.cartesian(p.Lx / p.nx, p.Ly / p.ny, p.periodic_x, p.periodic_y)


def geometry(p: SWParams) -> SWGeometry:
    """C-grid geometry for ``p`` (NumPy arrays)."""
    nxu, nyv = _face_counts(p)
    dx = p.Lx / p.nx
    dy = p.Ly / p.ny
    x_c = (np.arange(p.nx) + 0.5) * dx
    y_c = (np.arange(p.ny) + 0.5) * dy
    x_f = np.arange(nxu) * dx
    y_f = np.arange(nyv) * dy

    y0 = p.Ly / 2 if p.y0 is None else p.y0

    def coriolis(y):
        return (p.f0 + p.beta * (y - y0))[:, None]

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
    tau_terms = tuple(_tau_term(w, p, x_f, y_c, x_c, y_f) for w in p.winds)
    sponge_u = np.zeros((1, nxu))
    sponge_h = np.zeros((1, p.nx))
    for sp in p.sponges:
        sponge_u = sponge_u + _sponge_profile(sp, x_f, p.Lx)[None, :]
        sponge_h = sponge_h + _sponge_profile(sp, x_c, p.Lx)[None, :]
    return SWGeometry(dx, dy, x_c, y_c, x_f, y_f, f_u, f_v, f_q, tau_u, wall_u, wall_v, grid,
                      tau_terms, sponge_u, sponge_h, _cgrid_metrics(p))


def wind_profile(s, centre, width, flat="none", plateau=0.0, period=None):
    """The (C.7b) window at positions ``s`` (m): 1 for |s − centre| < plateau,
    ½[1 + cos(2π(|s − centre| − plateau)/width)] up to plateau + width/2, 0
    beyond; ``flat`` "west"/"east" sets 1 for s ≤ centre / s ≥ centre.
    ``centre`` None gives 1 everywhere. With ``period`` (m) the distance is that
    to the nearest of the centres centre + n·period."""
    s = np.asarray(s, dtype=np.float64)
    if centre is None:
        return np.ones_like(s)
    d = s - centre
    if period is not None:
        d = d - period * np.round(d / period)
    a = np.abs(d) - plateau
    prof = np.where(a < 0, 1.0,
                    np.where(a < width / 2, 0.5 * (1.0 + np.cos(2.0 * math.pi * a / width)), 0.0))
    if flat == "west":
        prof = np.where(d <= 0, 1.0, prof)
    elif flat == "east":
        prof = np.where(d >= 0, 1.0, prof)
    return prof


def _tau_term(w, p, x_f, y_c, x_c, y_f):
    if w.component == "x":
        xs, ys = x_f, y_c  # u faces
    else:
        xs, ys = x_c, y_f  # v faces
    X = wind_profile(xs, w.x_m, w.dx, w.x_flat, period=p.Lx if p.periodic_x else None)
    Y = wind_profile(ys, w.y_m, w.dy, "none", w.y_plateau, period=p.Ly if p.periodic_y else None)
    return (w.component, w.tau0 * Y[:, None] * X[None, :], w.time, w.omega)


def _sponge_profile(sp, x, Lx):
    """Σ rateⱼ (xⱼ − d)/xⱼ for d < xⱼ, d the distance from ``sp.side``'s wall."""
    d = x if sp.side == "west" else Lx - x
    out = np.zeros_like(x, dtype=np.float64)
    for xj, rate in sp.ramps:
        out = out + np.where(d < xj, rate * (xj - d) / xj, 0.0)
    return out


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
