"""Tests 1-1 and 1-2 of the 2012 Dynamical Core Model Intercomparison Project, 3-D transport by a prescribed flow.

Equation and table numbers are those of Kent, Ullrich and Jablonowski (2014), "Dynamical core model intercomparison
project: Tracer transport test cases", Q. J. R. Meteorol. Soc. 140, 1279-1293. λ is longitude, ϕ latitude (radians), z
height (m), t time (s), w the upward wind. The air is isothermal, so ρ depends on z only, and every flow satisfies
∇·(ρV) = 0. The arguments of the winds and tracers broadcast against each other. NumPy, float64.
"""

import numpy as np

# Table 1
A, G, P0, RD, T0, Z_TOP = 6.37122e6, 9.80616, 1e5, 287.0, 300.0, 12000.0
H = RD * T0 / G  # eq. (8)
P_TOP = P0 * np.exp(-Z_TOP / H)  # eqs. (6), (21)
RHO0 = P0 / (RD * T0)

# Table 2, test 1-1
TAU_11 = 12 * 86400.0
OMEGA0, B = 23000 * np.pi / TAU_11, 0.2
LAMBDA_C, PHI_C, Z_C = (5 * np.pi / 6, 7 * np.pi / 6), 0.0, 5000.0
R_T, Z_T = 0.5, 1000.0  # R_t in units of a

# Table 5, test 1-2
TAU_12 = 86400.0
K, U0, W0, Z1, Z2 = 5, 40.0, 0.15, 2000.0, 5000.0


def levels(nlev):
    """Heights of the ``nlev + 1`` level interfaces, evenly spaced from the ground up (Sects. 3.1, 4.1)."""
    return np.linspace(0.0, Z_TOP, nlev + 1)


def pressure(z):
    """Eq. (6)."""
    return P0 * np.exp(-np.asarray(z) / H)


def density(z):
    """Eq. (10)."""
    return RHO0 * np.exp(-np.asarray(z) / H)


def winds_1_1(lon, lat, z, t):
    """(u, v, w): the deformational flow of eqs. (22)-(26), w from the pressure velocity, eqs. (19), (20), (28)."""
    p, lp = pressure(z), lon - 2 * np.pi * t / TAU_11
    swing, pulse = np.cos(np.pi * t / TAU_11), np.cos(2 * np.pi * t / TAU_11)
    low, high = np.exp((p - P0) / (B * P_TOP)), np.exp((P_TOP - p) / (B * P_TOP))
    u = (10 * A / TAU_11 * np.sin(lp) ** 2 * np.sin(2 * lat) * swing + 2 * np.pi * A / TAU_11 * np.cos(lat)
         + OMEGA0 * A / (B * P_TOP) * np.cos(lp) * np.cos(lat) ** 2 * pulse * (high - low))
    v = 10 * A / TAU_11 * np.sin(2 * lp) * np.cos(lat) * swing
    taper = 1 + np.exp((P_TOP - P0) / (B * P_TOP)) - low - high
    omega = OMEGA0 * np.sin(lp) * np.cos(lat) * pulse * taper
    return u, v, -omega / (G * density(z))


def winds_1_2(lon, lat, z, t):
    """(u, v, w) of the overturning cells, eqs. (36)-(38)."""
    swing, thin = np.cos(np.pi * t / TAU_12), RHO0 / density(z)
    u = U0 * np.cos(lat)
    v = -(A * W0 * np.pi * thin / (K * Z_TOP) * np.cos(lat) * np.sin(K * lat) * np.cos(np.pi * z / Z_TOP) * swing)
    w = (W0 * thin / K * (-2 * np.sin(K * lat) * np.sin(lat) + K * np.cos(lat) * np.cos(K * lat))
         * np.sin(np.pi * z / Z_TOP) * swing)
    return u, v, w


def tracers_1_1(lon, lat, z):
    """q1 (cosine bells, eqs. 29-31), q2 (a quadratic of q1, eq. 32), q3 (slotted ellipses, eqs. 33-34) and q4, which
    makes (3/10)(q1 + q2 + q3) + q4 = 1 (eq. 35)."""
    d = []
    for lon0 in LAMBDA_C:
        r = np.arccos(np.clip(np.sin(PHI_C) * np.sin(lat) + np.cos(PHI_C) * np.cos(lat) * np.cos(lon - lon0), -1, 1))
        d.append(np.minimum(1.0, (r / R_T) ** 2 + ((z - Z_C) / Z_T) ** 2))
    q1 = sum(0.5 * (1 + np.cos(np.pi * di)) for di in d)
    q2 = 0.9 - 0.8 * q1 ** 2
    slot = (z > Z_C) & (np.abs(lat - PHI_C) < 0.125)
    q3 = np.where((np.minimum(*d) < 0.5) & ~slot, 1.0, 0.1)
    return {"q1": q1, "q2": q2, "q3": q3, "q4": 1 - 0.3 * (q1 + q2 + q3)}


def tracers_1_2(lon, lat, z):
    """q1, a layer between ``Z1`` and ``Z2``, eq. (41)."""
    layer = np.where((z > Z1) & (z < Z2), 0.5 * (1 + np.cos(2 * np.pi * (z - 0.5 * (Z1 + Z2)) / (Z2 - Z1))), 0.0)
    return {"q1": layer * np.ones(np.broadcast_shapes(np.shape(lon), np.shape(lat)))}


CASES = {"1-1": (winds_1_1, tracers_1_1, TAU_11), "1-2": (winds_1_2, tracers_1_2, TAU_12)}
