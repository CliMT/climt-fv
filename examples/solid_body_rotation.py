"""Solid-body rotation of a Gaussian hill on a Gauss-Legendre grid.

Williamson et al. (1992), test 1: u = u0(cos θ cos α + sin θ cos λ sin α),
v = −u0 sin λ sin α, with u0 = 2πa/12 days, so one revolution takes 12 days.
The hill is eq. (7) of Lauritzen et al. (2012), Geosci. Model Dev. 5, 887–901:
q0 = 0.95·exp(−5|X − X0|²), X the position on the unit sphere (their eq. 8),
centred at (λ, θ) = (3π/2, 0). Air mass is the cell area (δp ≡ 1).

    python examples/solid_body_rotation.py --L 32 --days 12 --plot
"""

import argparse

import numpy as np

from climt_fv import LatLonGrid, split_sweeps

DAY = 86400.0
PERIOD = 12 * DAY


def _unit(lon, lat):
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def gaussian_hill(lon, lat, lon0, lat0, hmax=0.95, b=5.0):
    d = _unit(lon, lat) - _unit(np.asarray(lon0), np.asarray(lat0))[:, None, None]
    return hmax * np.exp(-b * np.sum(d**2, axis=0))


def winds(lon, lat, alpha, u0):
    u = u0 * (np.cos(lat) * np.cos(alpha) + np.sin(lat) * np.cos(lon) * np.sin(alpha))
    v = -u0 * np.sin(lon) * np.sin(alpha) + 0.0 * lat
    return u, v


def main(L=32, days=12.0, plot=False, alpha=np.pi / 2, c_max=0.5):
    grid = LatLonGrid.from_sampling("gl", L)
    lat, lon = np.meshgrid(grid.lat, grid.lon, indexing="ij")
    u0 = 2 * np.pi * grid.radius / PERIOD
    u_x, v_y = grid.faces_from_centres(*winds(lon, lat, alpha, u0), order=4)
    # Δt: max |c_y| = c_max for the flow over the poles, rounded up to whole steps per 12-day period. Any other
    # alpha takes the same steps: along the equator (alpha = 0) no wind blows to a pole.
    _, v_over_poles = grid.faces_from_centres(*winds(lon, lat, np.pi / 2, u0), order=4)
    steps_per_period = int(np.ceil(PERIOD * np.abs(grid.courant_y(v_over_poles, 1.0)).max() / c_max))
    dt = PERIOD / steps_per_period
    nsteps = int(round(days * DAY / dt))
    cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)

    q0 = gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
    m0 = grid.cell_measure * np.ones_like(q0)
    m, q = m0, q0
    for n in range(nsteps):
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
               title=f"solid-body rotation, day {days:g}")
        plt.show()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--days", type=float, default=12.0)
    p.add_argument("--plot", action="store_true")
    a = p.parse_args()
    print(main(L=a.L, days=a.days, plot=a.plot))
