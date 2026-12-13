"""Error against time for solid-body rotation, alpha = π/2, against the exact
rotated hill. Usage: python track.py method L [L ...]"""

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import departure as D  # noqa: E402

T = D.T


def axis_of(alpha):
    return np.array([-np.sin(alpha), 0.0, np.cos(alpha)])


def check_axis(alpha, u0, R):
    """Velocity Ω×X with Ω = (u0/R)·axis must equal Williamson's (u, v)."""
    rng = np.random.default_rng(0)
    lon = rng.uniform(0, 2 * np.pi, 5)
    lat = rng.uniform(-1.4, 1.4, 5)
    X = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]) * R
    V = np.cross((u0 / R) * axis_of(alpha), X.T).T
    e_lon = np.stack([-np.sin(lon), np.cos(lon), 0 * lon])
    e_lat = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)])
    u, v = T.solid_body_winds(alpha, u0)(lon, lat, 0.0, R)
    assert np.allclose(np.sum(V * e_lon, 0), u) and np.allclose(np.sum(V * e_lat, 0), v)


def rotate(X, k, ang):
    """Rodrigues rotation of unit vectors X (3, ...) about unit axis k by ang."""
    kx = np.cross(k[:, None], X.reshape(3, -1).T.T, axis=0).reshape(X.shape)
    kd = np.tensordot(k, X, axes=1)
    return X * np.cos(ang) + kx * np.sin(ang) + k.reshape(3, *[1] * (X.ndim - 1)) * kd * (1 - np.cos(ang))


def exact(grid, t, alpha):
    lon, lat = T._coords(grid)
    X = T._unit(lon, lat)
    Xb = rotate(X, axis_of(alpha), -2 * np.pi * t / T.PERIOD)  # departure point
    lonb = np.arctan2(Xb[1], Xb[0])
    latb = np.arcsin(np.clip(Xb[2], -1, 1))
    return T._gaussian_hill(lonb, latb, 3 * np.pi / 2, 0.0)


if __name__ == "__main__":
    method = sys.argv[1]
    alpha = np.pi / 2
    for L in map(int, sys.argv[2:]):
        grid = D.LatLonGrid.from_sampling("gl", L)
        u0 = 2 * np.pi * grid.radius / T.PERIOD
        check_axis(alpha, u0, grid.radius)
        nsteps = T._steps_for(grid, T.solid_body_winds(alpha, u0))
        dt = T.PERIOD / nsteps
        lon, lat = T._coords(grid)
        q = T._gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
        m = grid.cell_measure * np.ones_like(q)
        cx, cy = D.courants(grid, T.solid_body_winds(alpha, u0), 0.0, dt, method)
        A = grid.cell_measure
        rows = []
        for n in range(nsteps):
            m, q = D.split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                                  reverse=bool(n % 2), limiter=None)
            t = (n + 1) * dt
            if n % 2 == 1 or n == nsteps - 1:
                qe = exact(grid, t, alpha)
                rows.append((t / T.DAY, np.sqrt(np.sum(A * (q - qe) ** 2) / np.sum(A * qe**2))))
        rows = np.array(rows)
        for d in (1, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 8.5, 9, 9.5, 10, 11, 12):
            i = np.argmin(np.abs(rows[:, 0] - d))
            print(f"{method} L={L} day {rows[i, 0]:5.2f} l2 {rows[i, 1]:.3e}", flush=True)
        np.save(f"track_{method}_{L}.npy", rows)
