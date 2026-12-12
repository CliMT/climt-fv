"""Nair–Lauritzen non-divergent deformational flow on a Gauss-Legendre grid.

Lauritzen et al. (2012), "A standard test case suite for two-dimensional linear
transport on the sphere", Geosci. Model Dev. 5, 887–901 (equation numbers are
theirs). Winds, eqs. (18)-(19), with λ' = λ − 2πt/T and period T = 12 days:
    u = (10R/T) sin²(λ') sin(2θ) cos(πt/T) + (2πR/T) cos θ,
    v = (10R/T) sin(2λ') cos θ cos(πt/T).
The flow deforms two Gaussian hills (eqs. 5-7, 9) and returns them to their
start after one period. Winds are evaluated at the middle of each step, the
sweep order alternates every step, and air mass is the cell area (δp ≡ 1).

    python examples/deformational_flow.py --L 32 --days 12 --plot
"""

import argparse

import numpy as np

from climt_fv import LatLonGrid, split_sweeps

DAY = 86400.0
PERIOD = 12 * DAY
LAMBDA_C = (5 * np.pi / 6, 7 * np.pi / 6)  # eqs. (5)-(6), centres at θ = 0


def _unit(lon, lat):
    """Eq. (8) with R = 1."""
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def gaussian_hills(lon, lat, hmax=0.95, b=5.0):
    """Eq. (9): sum of two hills h = hmax·exp(−b|X − X_i|²), eq. (7)."""
    out = 0.0
    for lc in LAMBDA_C:
        d = _unit(lon, lat) - _unit(np.asarray(lc), np.asarray(0.0))[:, None, None]
        out = out + hmax * np.exp(-b * np.sum(d**2, axis=0))
    return out


def winds(lon, lat, t, R):
    """Eqs. (18)-(19)."""
    lp = lon - 2 * np.pi * t / PERIOD
    ct = np.cos(np.pi * t / PERIOD)
    u = (10 * R / PERIOD * np.sin(lp) ** 2 * np.sin(2 * lat) * ct
         + 2 * np.pi * R / PERIOD * np.cos(lat))
    v = 10 * R / PERIOD * np.sin(2 * lp) * np.cos(lat) * ct
    return u, v


def main(L=32, days=12.0, plot=False, c_max=0.5):
    grid = LatLonGrid.from_sampling("gl", L)
    lat, lon = np.meshgrid(grid.lat, grid.lon, indexing="ij")

    def courant(t, dt):
        u_x, v_y = grid.faces_from_centres(*winds(lon, lat, t, grid.radius), order=4)
        return grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)

    # Δt: max |c_y| = c_max at t = 0 (where the winds peak), whole steps per period.
    _, cy1 = courant(0.0, 1.0)
    dt = PERIOD / int(np.ceil(PERIOD * np.abs(cy1).max() / c_max))
    nsteps = int(round(days * DAY / dt))

    q0 = gaussian_hills(lon, lat)
    m0 = grid.cell_measure * np.ones_like(q0)
    m, q = m0, q0
    for n in range(nsteps):
        cx, cy = courant((n + 0.5) * dt, dt)
        m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(n % 2))

    whole_periods = float(days / 12.0).is_integer()
    A = grid.cell_measure
    l2 = (np.sqrt(np.sum(A * (q - q0) ** 2) / np.sum(A * q0**2)) if whole_periods else np.nan)
    out = {"l2": float(l2), "min": float(q.min()), "max": float(q.max()),
           "mass_drift": float(np.sum(m * q) / np.sum(m0 * q0) - 1.0)}
    if plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        cs = ax.contourf(np.degrees(grid.lon), np.degrees(grid.lat), q, levels=20)
        fig.colorbar(cs, ax=ax)
        ax.set(xlabel="longitude (°)", ylabel="latitude (°)",
               title=f"deformational flow, day {days:g}")
        plt.show()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--days", type=float, default=12.0)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    print(main(L=a.L, days=a.days, plot=a.plot))
