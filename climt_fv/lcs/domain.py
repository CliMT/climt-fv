"""Vertical modes, degree-based basins and winds in degrees for the LCS model.

Each vertical mode n of the book's linear continuously stratified (LCS)
model (McCreary & Shetye, App. C, eq. C.1) is the linear 1½-layer shallow
water of ``climt_fv.shallow_water`` with g′ = cₙ²/Hₙ, H = Hₙ, momentum drag
r = A/cₙ² and h damping γ_h = A′/cₙ²; the mode's pressure is
pₙ = g′(h − H) and its sea level dₙ = pₙ/g.

Basins are given in degrees and mapped to a Cartesian plane with
x = Re·λ, y = Re·φ and no cos φ factor (book App. C). An open side extends
the basin by L_d degrees and adds the double-ramp sponge (C.3) there; the
interior is cut back out with the ``crop_*`` slices.
"""

import math
from dataclasses import dataclass

import numpy as np

from climt_fv.shallow_water import SpongeSpec, SWParams, SWPhys, WindSpec

RE = 6.37e6
"""Earth radius used by the book's model (App. C), m."""
OMEGA = 7.292e-5
"""Earth's rotation rate, s⁻¹."""
G = 9.81
"""Gravity, m s⁻²."""
BETA_EQ = 2.0 * OMEGA / RE
"""β on the equator, m⁻¹ s⁻¹ (2.29e-11; the book prints 2.28e-11)."""
# Ch. 5.2 replaces ρ by "a constant background value" (Boussinesq) without
# giving a number; elsewhere the book uses 1 g cm⁻³ (Ch. 4, eq. 4.1; Ch. 13,
# Fig. 13.1). The plan fixes 1025 kg m⁻³ for the code: wind-driven currents
# are 2.4% weaker than with 1000 kg m⁻³, well inside the ±30% bar of the
# book-read gates and irrelevant to the analytic ones, which use the same ρ₀.
RHO0 = 1025.0
"""Reference density, kg m⁻³ (see the comment above)."""

_KM = 1.0e3
BOOK_SPONGE = (20.0, ((500.0 * _KM, 1.0 / (86.2 * _KM)), (1500.0 * _KM, 1.0 / (750.0 * _KM))))
"""(L_d in degrees, ramps (xⱼ in m, γⱼ/cₙ in m⁻¹)) of the book's open boundaries (C.3)."""
SMOOTH_SPONGE = (40.0, ((500.0 * _KM, 1.0 / (500.0 * _KM)), (4000.0 * _KM, 1.0 / (2000.0 * _KM))))
"""The smoothed variant some equatorial runs use: L_d = 40°, gentler ramps."""
_SPONGES = {"book": BOOK_SPONGE, "smooth": SMOOTH_SPONGE}

MIN_CELLS_PER_DEFORMATION_RADIUS = 3.1
"""Fewest cells per deformation radius c/|f| (at the poleward interior edge)
at which a coastal Kelvin wave keeps its speed and offshore decay within the
bars of gate 5 (tests/test_lcs_wave_gates.py, Video 7.4a at 0.25°: speed
−0.108% to −0.036%, e-fold |err| ≤ 0.87%).

Measured 2026-12-17 on the 7.4a set-up at res = 0.25°, moving the f-plane
(and the wall) in latitude to change c/f; relative errors (speed: the
x-centroid of p² on the wall row):

| wall lat. | cells per c/f | speed    | e-fold  |
|-----------|---------------|----------|---------|
| 5°N       | 7.50          | −0.0730% | −0.171% |
| 7.5°N     | 5.01          | −0.0725% | −0.285% |
| 10°N      | 3.76          | −0.0723% | −0.580% |
| 11°N      | 3.43          | −0.0721% | −0.704% |
| 12°N      | 3.14          | −0.0719% | −0.831% |
| 12.5°N    | 3.02          | −0.0717% | −0.901% |
| 13°N      | 2.91          | −0.0716% | −0.976% |
| 15°N      | 2.53          | −0.0711% | −1.30%  |
| 20°N      | 1.91          | −0.0701% | −2.31%  |
| 30°N      | 1.31          | −0.0605% | −5.06%  |

The speed error is set by the packet's cells in x, not by c/f, and stays in
its bar throughout. The e-fold error reaches its bar between 3.14 and 3.02
cells (3.07 by linear interpolation); the constant rounds that up. The res
sweep of the gate (0.94, 1.88, 3.76 cells at 1°, 0.5°, 0.25°: e-fold −7.9%,
−2.1%, −0.58%) agrees with the latitude sweep at equal cells."""

MIN_CELLS_PER_EQUATORIAL_RADIUS = 11.0
"""Fewest cells per equatorial deformation radius R₀ = (c/β)^{1/2} at which an
equatorial Kelvin wave keeps its speed and meridional decay within the bars of
gate 5 (Video 8.3a at 0.25°: speed −0.0278% to −0.0093%, R₀ |err| ≤ 0.094%).

Measured 2026-12-17 on the 8.3a set-up at res = 0.25°, changing c to change
R₀; relative errors (speed: the x-centroid of p² over |y| ≤ R₀):

| c (m s⁻¹) | cells per R₀ | speed    | R₀       |
|-----------|--------------|----------|----------|
| 0.283     | 4.0          | +0.0356% | −0.350%  |
| 0.637     | 6.0          | −0.0310% | −0.308%  |
| 1.132     | 8.0          | −0.0166% | −0.155%  |
| 1.433     | 9.0          | −0.0180% | −0.124%  |
| 1.596     | 9.5          | −0.0182% | −0.108%  |
| 1.769     | 10.0         | −0.0183% | −0.0939% |
| 1.950     | 10.5         | −0.0183% | −0.0936% |
| 2.140     | 11.0         | −0.0184% | −0.0784% |
| 2.650     | 12.24        | −0.0185% | −0.0624% |

The speed leaves its bar below 8 cells; the R₀ error sits on its bar at
10–10.5 cells and is inside it from 11 cells up, which sets the constant.
Mode 1 at 0.25° has 12.2 cells; at 0.5° it has 6.1 (R₀ error 0.29%, past
the bar)."""

_CORIOLIS = ("f", "beta", "equatorial")
_DAY = 86400.0


def _deg_to_m(deg):
    return deg * (RE * math.pi / 180.0)


def _lat_label(lat):
    return f"{abs(lat):g}°{'N' if lat >= 0 else 'S'}"


# ------------------------------------------------------------------ modes


@dataclass(frozen=True)
class Mode:
    """One vertical mode: wave speed c (m s⁻¹), coupling depth H (m), and the
    book's mixing coefficients A (momentum) and A′ (density), m² s⁻³, which
    give the damping rates A/c² and A′/c²."""

    c: float
    H: float
    A: float = 0.0
    A_prime: float = 0.0

    def __post_init__(self):
        for name in ("c", "H"):
            if not getattr(self, name) > 0:
                raise ValueError(f"Mode.{name} must be > 0, got {getattr(self, name)!r}")
        for name in ("A", "A_prime"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"Mode.{name} must be >= 0, got {getattr(self, name)!r}")

    @property
    def gprime(self) -> float:
        """Reduced gravity c²/H, m s⁻²."""
        return self.c**2 / self.H

    def phys(self, nu_h: float) -> SWPhys:
        """The shallow-water scalars (c²/H, H, A/c², A′/c², ν_h) of this mode."""
        c2 = self.c**2
        return SWPhys(gprime=c2 / self.H, H=self.H, r=self.A / c2, gamma_h=self.A_prime / c2,
                      A=nu_h)


MODE1 = Mode(2.65, 1.0 / 3.59e-3)
"""Mode 1 of the book's realistic stratification (Table 5.1): c₁ = 2.65 m s⁻¹,
H₁ = 1/(3.59 km⁻¹) = 278.6 m, no mixing."""


def p_from_h(h, mode):
    """The mode's pressure pₙ = (h − H)c²/H, m² s⁻²."""
    return (h - mode.H) * mode.c**2 / mode.H


def h_from_p(p, mode):
    """The layer thickness H + pₙH/c² that carries pressure ``p``."""
    return mode.H + p * mode.H / mode.c**2


def sea_level(p):
    """Sea level d = p/g, m."""
    return p / G


# ------------------------------------------------------------------ domain


def _whole(value, res, what):
    """``value``/``res`` as an int, or ValueError if it is not a whole number."""
    n = value / res
    k = round(n)
    if abs(n - k) > 1e-9 * max(1.0, abs(n)):
        raise ValueError(f"{what} ({value:g}°) is not a whole number of cells of {res:g}°")
    return k


@dataclass(frozen=True)
class Domain:
    """A basin in degrees on the book's Cartesian plane (x = Re·λ, y = Re·φ).

    ``lon_w``…``lat_n`` bound the interior; ``res`` is the cell size in
    degrees. ``coriolis``:

    - "f": f = 2Ω sin θ₀;
    - "beta": f = 2Ω sin θ₀ + (2Ω cos θ₀/Re)(y − y(θ₀));
    - "equatorial": f = β_eq·y(0°) with β_eq = 2Ω/Re.

    θ₀ is ``lat0`` (default mid-basin); "equatorial" does not use it. The equatorial plane puts the equator
    on a row of v faces (the book's placement, caption of Video 16.3), so the
    southern edge must be a whole number of cells from 0°.

    ``open_west``/``open_east`` extend the basin by L_d degrees on that side
    and add the double-ramp sponge (C.3) there (``sponge`` "book" or
    "smooth"); ``periodic_x`` makes it cyclic east–west instead. Other walls
    are closed and no-slip."""

    lon_w: float
    lon_e: float
    lat_s: float
    lat_n: float
    res: float
    coriolis: str
    lat0: float | None = None
    open_west: bool = False
    open_east: bool = False
    periodic_x: bool = False
    sponge: str = "book"

    def __post_init__(self):
        if self.coriolis not in _CORIOLIS:
            raise ValueError(f"coriolis must be one of {_CORIOLIS}, got {self.coriolis!r}")
        if self.sponge not in _SPONGES:
            raise ValueError(f"sponge must be one of {tuple(_SPONGES)}, got {self.sponge!r}")
        if not self.res > 0:
            raise ValueError(f"res must be > 0, got {self.res!r}")
        if not (self.lon_e > self.lon_w and self.lat_n > self.lat_s):
            raise ValueError("need lon_e > lon_w and lat_n > lat_s")
        if self.periodic_x and (self.open_west or self.open_east):
            raise ValueError("an open side needs a closed basin: periodic_x excludes open_west/open_east")
        _whole(self.lon_e - self.lon_w, self.res, "the interior width lon_e − lon_w")
        _whole(self.lat_n - self.lat_s, self.res, "the interior height lat_n − lat_s")
        if self.open_west or self.open_east:
            _whole(self.L_d, self.res, "the sponge width L_d")
        if self.coriolis == "equatorial":
            try:
                _whole(-self.lat_s, self.res, "the distance from lat_s to the equator")
            except ValueError as err:
                raise ValueError(f"the equatorial β-plane puts the equator on a v row: {err}") from None

    # -------------------------------------------------- sizes and coordinates

    @property
    def L_d(self) -> float:
        """Width of each open side's extension, degrees."""
        return _SPONGES[self.sponge][0]

    @property
    def _lon_W(self) -> float:
        return self.lon_w - (self.L_d if self.open_west else 0.0)

    @property
    def _lon_E(self) -> float:
        return self.lon_e + (self.L_d if self.open_east else 0.0)

    @property
    def nx_interior(self) -> int:
        return _whole(self.lon_e - self.lon_w, self.res, "")

    @property
    def ny(self) -> int:
        return _whole(self.lat_n - self.lat_s, self.res, "")

    @property
    def _i0(self) -> int:
        return _whole(self.L_d, self.res, "") if self.open_west else 0

    @property
    def nx(self) -> int:
        """Cells across the extended basin."""
        sides = self.open_west + self.open_east
        return self.nx_interior + (sides * _whole(self.L_d, self.res, "") if sides else 0)

    def x_of(self, lon):
        """x (m) of longitude ``lon``: 0 on the extended basin's western wall."""
        return _deg_to_m(np.asarray(lon, dtype=np.float64) - self._lon_W) if np.ndim(lon) \
            else _deg_to_m(lon - self._lon_W)

    def y_of(self, lat):
        """y (m) of latitude ``lat``: 0 on the southern wall."""
        return _deg_to_m(np.asarray(lat, dtype=np.float64) - self.lat_s) if np.ndim(lat) \
            else _deg_to_m(lat - self.lat_s)

    def _y_row(self, lat):
        """y of ``lat``, snapped to the grid's own v-row value when ``lat`` lies
        on a v row, so that f there is exactly the intended value."""
        k = (lat - self.lat_s) / self.res
        j = round(k)
        if abs(k - j) <= 1e-9 * max(1.0, abs(k)):
            return j * (_deg_to_m(self.lat_n - self.lat_s) / self.ny)
        return self.y_of(lat)

    @property
    def lon_c(self) -> np.ndarray:
        """Longitudes of the interior cell centres."""
        return self.lon_w + (np.arange(self.nx_interior) + 0.5) * self.res

    @property
    def lat_c(self) -> np.ndarray:
        """Latitudes of the cell centres."""
        return self.lat_s + (np.arange(self.ny) + 0.5) * self.res

    @property
    def lon_u(self) -> np.ndarray:
        """Longitudes of the interior u faces (both bounding faces when not cyclic)."""
        n = self.nx_interior + (0 if self.periodic_x else 1)
        return self.lon_w + np.arange(n) * self.res

    @property
    def lat_v(self) -> np.ndarray:
        """Latitudes of the v faces (walls included)."""
        return self.lat_s + np.arange(self.ny + 1) * self.res

    @property
    def crop_c(self) -> tuple:
        """Slices that cut the interior out of a (ny, nx) centre field."""
        return (slice(0, self.ny), slice(self._i0, self._i0 + self.nx_interior))

    @property
    def crop_u(self) -> tuple:
        """Slices that cut the interior out of a u-face field."""
        n = self.nx_interior + (0 if self.periodic_x else 1)
        return (slice(0, self.ny), slice(self._i0, self._i0 + n))

    @property
    def crop_v(self) -> tuple:
        """Slices that cut the interior out of a (ny + 1, nx) v-face field."""
        return (slice(0, self.ny + 1), slice(self._i0, self._i0 + self.nx_interior))

    # -------------------------------------------------- parameters and winds

    @property
    def _theta0(self) -> float:
        return 0.5 * (self.lat_s + self.lat_n) if self.lat0 is None else self.lat0

    def _sponges(self) -> tuple:
        ramps = _SPONGES[self.sponge][1]
        sides = [s for s, on in (("west", self.open_west), ("east", self.open_east)) if on]
        return tuple(SpongeSpec(s, ramps) for s in sides)

    def params(self, mode: Mode, nu_h: float = 0.0, winds=(), rho0: float = RHO0) -> SWParams:
        """Linear shallow-water parameters of ``mode`` on the extended basin."""
        if self.coriolis == "equatorial":
            f0, beta, y0 = 0.0, BETA_EQ, self._y_row(0.0)
        else:
            th = math.radians(self._theta0)
            f0 = 2.0 * OMEGA * math.sin(th)
            beta = 2.0 * OMEGA * math.cos(th) / RE if self.coriolis == "beta" else 0.0
            y0 = self._y_row(self._theta0)
        ph = mode.phys(nu_h)
        return SWParams(
            Lx=_deg_to_m(self._lon_E - self._lon_W), Ly=_deg_to_m(self.lat_n - self.lat_s),
            nx=self.nx, ny=self.ny, periodic_x=self.periodic_x, periodic_y=False,
            f0=f0, beta=beta, gprime=ph.gprime, H=ph.H, rho0=rho0, wind="none",
            r=ph.r, A=ph.A, gamma_h=ph.gamma_h, walls="no-slip", nonlinear=False,
            winds=tuple(winds), y0=y0, sponges=self._sponges())

    def wind(self, component, tau0=0.15, lon_m=None, dlon=None, lat_m=None, dlat=None,
             x_flat="none", lat_plateau=0.0, time="step", period_days=None) -> WindSpec:
        """A (C.7) wind term τ₀ X(x) Y(y) T(t) given in degrees and days
        (τ₀ in N m⁻²; 0.15 N m⁻² = 1.5 dyn cm⁻² is the book's default)."""
        return WindSpec(
            component=component, tau0=tau0,
            x_m=None if lon_m is None else self.x_of(lon_m),
            dx=None if dlon is None else _deg_to_m(dlon),
            y_m=None if lat_m is None else self.y_of(lat_m),
            dy=None if dlat is None else _deg_to_m(dlat),
            x_flat=x_flat, y_plateau=_deg_to_m(lat_plateau), time=time,
            period=None if period_days is None else period_days * _DAY)

    # -------------------------------------------------- regime checks

    def _resolution_warnings(self, mode):
        cell = _deg_to_m(self.res)
        if self.coriolis == "equatorial":
            R0 = math.sqrt(mode.c / BETA_EQ)
            cells = R0 / cell
            if cells < MIN_CELLS_PER_EQUATORIAL_RADIUS:
                return [f"the equatorial deformation radius R₀ = (c/β)^½ = {R0 / _KM:.0f} km is "
                        f"{cells:.1f} cells of {self.res:g}°, fewer than the "
                        f"{MIN_CELLS_PER_EQUATORIAL_RADIUS:g} at which equatorial Kelvin waves keep "
                        "their speed and meridional decay within the validated bars; use a finer res."]
            return []
        th = math.radians(self._theta0)
        f0 = 2.0 * OMEGA * math.sin(th)
        if self.coriolis == "f":
            lat, f = self._theta0, f0
        else:
            beta, y0 = 2.0 * OMEGA * math.cos(th) / RE, self._y_row(self._theta0)
            edges = ((self.lat_s, f0 + beta * (0.0 - y0)),
                     (self.lat_n, f0 + beta * (_deg_to_m(self.lat_n - self.lat_s) - y0)))
            lat, f = max(edges, key=lambda e: abs(e[1]))
        if f == 0.0:
            return []
        R = mode.c / abs(f)
        cells = R / cell
        if cells >= MIN_CELLS_PER_DEFORMATION_RADIUS:
            return []
        where = "" if self.coriolis == "f" else ", or move the poleward edge equatorward"
        return [f"the deformation radius c/|f| = {R / _KM:.0f} km at {_lat_label(lat)} is "
                f"{cells:.1f} cells of {self.res:g}°, fewer than the {MIN_CELLS_PER_DEFORMATION_RADIUS:g} "
                "at which coastal Kelvin waves keep their speed and offshore decay within the "
                f"validated bars; use a finer res{where}."]

    def _sponge_warnings(self):
        if not (self.open_west or self.open_east):
            return []
        L_d, ramps = _SPONGES[self.sponge]
        book_L, book_ramps = BOOK_SPONGE
        reach = max(xj for xj, _ in ramps)
        book_reach = max(xj for xj, _ in book_ramps)
        if L_d >= book_L and reach >= book_reach:
            if self.sponge == "book" and self.open_west:
                return ["the 'book' sponge on the open west side reflects about 8% of an "
                        "intraseasonal (P = 45 d) Rossby packet, above the 5% target (gate 3); "
                        "use sponge='smooth' (1.2%) when short-period Rossby waves reach it."]
            return []
        return [f"the {self.sponge!r} sponge ({L_d:g}° wide, damping over {reach / _KM:.0f} km) is "
                f"narrower than the book's ({book_L:g}°, {book_reach / _KM:.0f} km): waves leaving "
                "the open side may reflect more than with the book's sponge."]

    def regime_warnings(self, mode: Mode, nu_h: float = 0.0, winds=()) -> list:
        """Plain-language warnings about a run's set-up (empty when none apply).

        - Resolution: the deformation radius c/|f| at the poleward interior
          edge ("f", "beta"; f is constant on the f-plane) below
          ``MIN_CELLS_PER_DEFORMATION_RADIUS`` cells, or R₀ = (c/β)^{1/2}
          ("equatorial") below ``MIN_CELLS_PER_EQUATORIAL_RADIUS`` cells. Below
          these, Kelvin-wave speeds and decay scales are off by more than the
          measured bars of gate 5.
        - A sponge narrower (L_d or ramp reach) than the book's, on an open side;
          or the book sponge on an open west side, which reflects ~8% of
          intraseasonal Rossby waves (gate 3).
        - Wind patches: a patch that reaches into a sponge is damped there,
          and one that misses the interior forces nothing that is shown.

        ``nu_h`` is accepted as in ``params``, but no check uses it."""
        out = self._resolution_warnings(mode) + self._sponge_warnings()
        x_lo, x_hi = self.x_of(self.lon_w), self.x_of(self.lon_e)
        y_lo, y_hi = 0.0, _deg_to_m(self.lat_n - self.lat_s)
        Lx = _deg_to_m(self._lon_E - self._lon_W)
        reach = max(xj for xj, _ in _SPONGES[self.sponge][1])
        zones = []
        if self.open_west:
            zones.append(("western", 0.0, reach))
        if self.open_east:
            zones.append(("eastern", Lx - reach, Lx))
        for k, w in enumerate(winds):
            name = f"wind {k} (τ{w.component})"
            if w.x_m is None or self.periodic_x:    # a patch of a cyclic basin is inside, wherever its centre
                xa, xb = -math.inf, math.inf
            else:
                xa, xb = w.x_m - w.dx / 2, w.x_m + w.dx / 2
                if w.x_flat == "west":
                    xa = -math.inf
                elif w.x_flat == "east":
                    xb = math.inf
            if w.y_m is None:
                ya, yb = -math.inf, math.inf
            else:
                ya, yb = w.y_m - w.y_plateau - w.dy / 2, w.y_m + w.y_plateau + w.dy / 2
            if xb <= x_lo or xa >= x_hi or yb <= y_lo or ya >= y_hi:
                out.append(f"{name} lies outside the interior "
                           f"({self.lon_w:g}–{self.lon_e:g}°E, {self.lat_s:g}–{self.lat_n:g}°N): "
                           "it forces nothing that is shown.")
                continue
            for side, za, zb in zones:
                if xa < zb and xb > za:
                    out.append(f"{name} reaches into the {side} sponge, where its response is "
                               "damped; narrow the patch or move it away from the open side.")
        return out
