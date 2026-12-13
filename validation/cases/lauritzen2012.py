"""Flows and initial conditions of Lauritzen, Skamarock, Prather and Taylor
(2012), "A standard test case suite for two-dimensional linear transport on the
sphere", Geosci. Model Dev. 5, 887-901 (LSPT2012). Equation numbers are that
paper's.

Notation of the paper: λ longitude, θ latitude, R the sphere's radius, T the
period. "Earth" units T = 12 days and R = a (the grid radius, 6.371e6 m; the
paper's R = 6.3712e6 m cancels in every Courant number). Initial conditions are
point values at cell centres (the paper's Sect. 2.2 practice). Positions on the
unit sphere X = (cos θ cos λ, cos θ sin λ, sin θ), eq. (8) with R = 1.

Moved here from ``tests/test_sphere_transport.py`` (which imports them back),
so that the library's own tests and the validation suite share one copy. Also
here: the resolution map from CAM-FV's Δλ to the Gauss–Legendre grid (spec
2026-12-13 §5.2). NumPy, float64.
"""

import numpy as np

from validation.mixing import psi as _psi

DAY = 86400.0
PERIOD = 12 * DAY  # T, Sect. 3
LAMBDA_C = (5 * np.pi / 6, 7 * np.pi / 6)  # eqs. (5)-(6): centres at θ = 0

# Spec §5.2: CAM-FV's Δλ (degrees) → the GL grid (L) whose equatorial
# Δλ = 360°/(2L − 1) is nearest it.
GL_L = {2.0: 90, 1.5: 120, 1.25: 144, 1.0: 180, 0.75: 240, 0.5: 360, 0.25: 720, 0.125: 1440}


def cell_centres(grid):
    """(λ, θ) of every cell centre of a ``LatLonGrid``, each of shape (nlat, nlon)."""
    lat, lon = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    return lon, lat


def _unit(lon, lat):
    """Eq. (8) with R = 1."""
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def gaussian_hill(lon, lat, lon0, lat0, hmax=0.95, b=5.0):
    """Eq. (7): h = hmax·exp(−b|X − X_i|²), hmax = 0.95, b = 5, centred at (lon0, lat0)."""
    d = _unit(lon, lat) - _unit(np.asarray(lon0), np.asarray(lat0))[:, None, None]
    return hmax * np.exp(-b * np.sum(d**2, axis=0))


def _great_circle(lon, lat, lon0, lat0):
    """r_i of Sect. 2.2.2 on the unit sphere: arccos[sin θ_i sin θ + cos θ_i cos θ cos(λ − λ_i)]."""
    c = np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)
    return np.arccos(np.clip(c, -1.0, 1.0))


def gaussian_hills(lon, lat):
    """Eq. (9): φ = h1 + h2 with h_i of eq. (7) centred at eqs. (5)-(6)."""
    return sum(gaussian_hill(lon, lat, lc, 0.0) for lc in LAMBDA_C)


def cosine_bells(lon, lat, b=0.1, c=0.9, hmax=1.0, r=0.5):
    """Eqs. (10)-(11): h_i = (hmax/2)[1 + cos(π r_i/r)] for r_i < r (r = R/2);
    φ = b + c·h_i inside bell i, b elsewhere. The paper's b = 0.1, c = 0.9."""
    out = np.full(lon.shape, float(b))
    for lc in LAMBDA_C:
        ri = _great_circle(lon, lat, lc, 0.0)
        h = 0.5 * hmax * (1.0 + np.cos(np.pi * ri / r))
        out = np.where(ri < r, b + c * h, out)
    return out


def correlated_cosine_bells(lon, lat, psi=_psi):
    """Eq. (13): ξ = ψ(χ), χ the cosine bells of eqs. (10)-(11) (b = 0.1, c = 0.9),
    with ψ(χ) = a_ψ χ² + b_ψ, a_ψ = −0.8, b_ψ = 0.9, eqs. (14)-(15) (the default
    ``psi`` is ``validation.mixing.psi``). ξ lies in [0.1, 0.892]."""
    return psi(cosine_bells(lon, lat))


def slotted_cylinders(lon, lat, b=0.1, c=1.0, r=0.5):
    """Eq. (12) (Zalesak 1979), R = 1 so r = 1/2:
    c if r_i ≤ r and |λ − λ_i| ≥ r/6 (i = 1, 2);
    c if r_1 ≤ r and |λ − λ_1| < r/6 and θ − θ_1 < −(5/12) r;
    c if r_2 ≤ r and |λ − λ_2| < r/6 and θ − θ_2 > (5/12) r;
    b otherwise; b = 0.1, c = 1."""
    out = np.full(lon.shape, float(b))
    for i, lc in enumerate(LAMBDA_C):
        ri = _great_circle(lon, lat, lc, 0.0)
        inside = ri <= r
        slot = np.abs(lon - lc) < r / 6
        tail = (lat < -5 / 12 * r) if i == 0 else (lat > 5 / 12 * r)
        out = np.where(inside & (~slot | tail), c, out)
    return out


def nondivergent_winds(lon, lat, t, R):
    """Eqs. (18)-(19), λ' = λ − 2πt/T:
    u = (10R/T) sin²(λ') sin(2θ) cos(πt/T) + (2πR/T) cos θ,
    v = (10R/T) sin(2λ') cos θ cos(πt/T)."""
    T = PERIOD
    lp = lon - 2 * np.pi * t / T
    ct = np.cos(np.pi * t / T)
    u = 10 * R / T * np.sin(lp) ** 2 * np.sin(2 * lat) * ct + 2 * np.pi * R / T * np.cos(lat)
    v = 10 * R / T * np.sin(2 * lp) * np.cos(lat) * ct
    return u, v


def nondivergent_streamfunction(lon, lat, t, R):
    """Eq. (20), λ' = λ − 2πt/T:
    ψ = (10R/T) sin²(λ') cos²θ cos(πt/T) − (2πR/T) sin θ,
    the stream function of the flow of eqs. (18)-(19) in the paper's
    convention, eqs. (16)-(17): u = −∂ψ/∂θ, v = (1/cos θ) ∂ψ/∂λ (u eastward,
    v northward). ψ so defined has units of a velocity (m/s); the area swept
    per unit time through a curve on the sphere of radius R is R times the
    difference of ψ between its ends (e.g. ∫u R dθ = −R Δψ along a meridian)."""
    T = PERIOD
    lp = lon - 2 * np.pi * t / T
    return (10 * R / T * np.sin(lp) ** 2 * np.cos(lat) ** 2 * np.cos(np.pi * t / T)
            - 2 * np.pi * R / T * np.sin(lat))


def divergent_winds(lon, lat, t, R):
    """Eqs. (21)-(22), λ' = λ − 2πt/T:
    u = −(5R/T) sin²(λ'/2) sin(2θ) cos²θ cos(πt/T) + (2πR/T) cos θ,
    v = (5R/2T) sin(λ') cos³θ cos(πt/T)."""
    T = PERIOD
    lp = lon - 2 * np.pi * t / T
    ct = np.cos(np.pi * t / T)
    u = (-5 * R / T * np.sin(lp / 2) ** 2 * np.sin(2 * lat) * np.cos(lat) ** 2 * ct
         + 2 * np.pi * R / T * np.cos(lat))
    v = 5 * R / (2 * T) * np.sin(lp) * np.cos(lat) ** 3 * ct
    return u, v


FLOWS = {"nondivergent": nondivergent_winds, "divergent": divergent_winds}
TRACERS = {
    "gaussian_hills": gaussian_hills,
    "cosine_bells": cosine_bells,
    "slotted_cylinders": slotted_cylinders,
    "correlated_cosine_bells": correlated_cosine_bells,
}
