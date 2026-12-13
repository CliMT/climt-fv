"""B5 time-order experiment: Courant numbers from departure points.

Each sweep of the split step solves a 1-D problem along its axis (fixed
latitude for x, fixed longitude for y). Its exact air-mass flux sweeps the
region between the face and the face's departure point under the 1-D wind
along that axis. The face-wind Courant number c = u_f·Δt·L/A takes the swept
length as u_f·Δt; the true one is u_f·Δt − ½u·∂u/∂x·Δt² + O(Δt³).

Variants (method=):
  face   c = u_f Δt L/A (the library before 2026-12-13)
  rk2    midpoint rule: s_mid = s_f − ½Δt w(s_f), s_d = s_f − Δt w(s_mid)
  exact  RK4 with 16 substeps (near-exact 1-D trajectories)

Zonal coordinate: cell index along the row (equal cells), wind w = u·L_x/A
cells per second, linearly interpolated between faces (periodic).
Meridional coordinate: σ = sin φ (area ∝ σ in a column), dσ/dt = v cos φ / a,
interpolated linearly in φ between face latitudes; c = (σ_f − σ_d)/Δσ_upwind
in index direction.
"""

import sys

import numpy as np

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[5]  # the climt-fv checkout
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from climt_fv.grids.latlon import LatLonGrid  # noqa: E402
from climt_fv.transport import split_sweeps  # noqa: E402
import test_sphere_transport as T  # noqa: E402


def _interp_periodic(w, s):
    """Linear interpolation of face values w[..., k] (k = 0..n-1, periodic) at
    fractional index s (same shape as w)."""
    n = w.shape[-1]
    i0 = np.floor(s)
    f = s - i0
    i0 = i0.astype(int) % n
    i1 = (i0 + 1) % n
    return (1 - f) * np.take_along_axis(w, i0, -1) + f * np.take_along_axis(w, i1, -1)


def courant_x(grid, u_x, dt, method):
    w = u_x * grid.len_x / grid.cell_measure  # cells per second, faces k = 0..n-1
    k = np.broadcast_to(np.arange(w.shape[-1], dtype=float), w.shape)
    if method == "face":
        return w * dt
    if method == "rk2":
        s_mid = k - 0.5 * dt * w
        return dt * _interp_periodic(w, s_mid)
    if method == "exact":
        nsub = 16
        h = dt / nsub
        s = k.copy()
        for _ in range(nsub):
            k1 = _interp_periodic(w, s)
            k2 = _interp_periodic(w, s - 0.5 * h * k1)
            k3 = _interp_periodic(w, s - 0.5 * h * k2)
            k4 = _interp_periodic(w, s - h * k3)
            s = s - h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return k - s
    raise ValueError(method)


def _interp_phi(grid, wsig, phi):
    """Linear interpolation in latitude of face values wsig[..., k, :] (faces at
    grid.lat_edges) at latitudes phi (shape of wsig)."""
    e = grid.lat_edges
    asc = e[-1] > e[0]
    ee = e if asc else e[::-1]
    ws = wsig if asc else wsig[..., ::-1, :]
    j = np.clip(np.searchsorted(ee, phi) - 1, 0, ee.size - 2)
    f = (phi - ee[j]) / (ee[j + 1] - ee[j])
    lo = np.take_along_axis(ws, j, -2)
    hi = np.take_along_axis(ws, j + 1, -2)
    return (1 - f) * lo + f * hi


def courant_y(grid, v_y, dt, method):
    a = grid.radius
    phi_f = np.broadcast_to(grid.lat_edges[:, None], v_y.shape)
    wsig = v_y * np.cos(phi_f) / a  # dσ/dt at faces (northward); 0 at poles
    if method == "face":  # the library's formula before 2026-12-13
        w = grid._sign * v_y
        A = grid.cell_measure
        A_up = np.where(w >= 0, A[..., grid._up_lo, :], A[..., grid._up_hi, :])
        return np.where(grid._pole, 0.0, w * dt * grid.len_y / A_up)
    sig_f = np.sin(phi_f)

    def rate(sig):
        return _interp_phi(grid, wsig, np.arcsin(np.clip(sig, -1, 1)))

    if method == "rk2":
        sig_d = sig_f - dt * rate(sig_f - 0.5 * dt * wsig)
    elif method == "exact":
        nsub = 16
        h = dt / nsub
        s = sig_f.copy()
        for _ in range(nsub):
            k1 = rate(s)
            k2 = rate(s - 0.5 * h * k1)
            k3 = rate(s - 0.5 * h * k2)
            k4 = rate(s - h * k3)
            s = s - h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        sig_d = s
    else:
        raise ValueError(method)
    # Swept area over upwind-cell area, in index direction.
    dsig = np.abs(np.diff(np.sin(grid.lat_edges)))  # per row
    north = (sig_f - sig_d)  # northward swept σ
    w_idx = grid._sign * north  # index direction
    A_up = np.where(w_idx >= 0, dsig[grid._up_lo][:, None], dsig[grid._up_hi][:, None])
    c = w_idx / A_up
    return np.where(grid._pole, 0.0, c)


def courants(grid, winds, t, dt, method):
    lon, lat = T._coords(grid)
    u_x, v_y = grid.faces_from_centres(*winds(lon, lat, t, grid.radius), order=4)
    return courant_x(grid, u_x, dt, method), courant_y(grid, v_y, dt, method)


def run(grid, q0, winds, nsteps, method, steady, splitting="alternate"):
    dt = T.PERIOD / nsteps
    m = grid.cell_measure * np.ones_like(q0)
    q = q0
    if steady:
        cx, cy = courants(grid, winds, 0.0, dt, method)
        if splitting == "strang":
            hx, _ = courants(grid, winds, 0.0, dt / 2, method)
    for n in range(nsteps):
        if not steady:
            cx, cy = courants(grid, winds, (n + 0.5) * dt, dt, method)
        if splitting == "alternate":
            m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy,
                                reverse=bool(n % 2), limiter=None)
        else:  # Strang x(Δt/2) y(Δt) x(Δt/2), steady winds only
            from climt_fv.transport import ffsl_sweep
            m, q, _ = ffsl_sweep(m, q, grid, -1, courant=hx, scheme="centred4",
                                 limiter=None)
            m, q, _ = ffsl_sweep(m, q, grid, -2, courant=cy, scheme="centred4",
                                 limiter=None)
            m, q, _ = ffsl_sweep(m, q, grid, -1, courant=hx, scheme="centred4",
                                 limiter=None)
    return m, q


def solid_body(alpha, method, Ls=(32, 64, 128), splitting="alternate"):
    errs = []
    for L in Ls:
        grid = LatLonGrid.from_sampling("gl", L)
        u0 = 2 * np.pi * grid.radius / T.PERIOD
        nsteps = T._steps_for(grid, T.solid_body_winds(np.pi / 2, u0))
        lon, lat = T._coords(grid)
        q0 = T._gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
        m, q = run(grid, q0, T.solid_body_winds(alpha, u0), nsteps, method, True, splitting)
        errs.append(T._l2(grid, q, q0))
    return errs


def deformational(method, Ls=(32, 64, 128)):
    errs = []
    for L in Ls:
        grid = LatLonGrid.from_sampling("gl", L)
        lon, lat = T._coords(grid)
        q0 = T.gaussian_hills(lon, lat)
        nsteps = T._steps_for(grid, T.nondivergent_winds)
        m, q = run(grid, q0, T.nondivergent_winds, nsteps, method, False)
        errs.append(T._l2(grid, q, q0))
    return errs


def orders(errs):
    e = np.asarray(errs)
    return np.log2(e[:-1] / e[1:])


if __name__ == "__main__":
    which = sys.argv[1:] or ["sb", "def"]
    for method in ("face", "rk2", "exact"):
        if "sb" in which:
            for alpha in (0.0, np.pi / 2 - 0.05, np.pi / 2):
                e = solid_body(alpha, method)
                print(f"{method:6s} solid alpha={alpha:.3f}: l2 {np.array2string(np.array(e), precision=3)}"
                      f" orders {np.round(orders(e), 2)}", flush=True)
        if "def" in which:
            e = deformational(method)
            print(f"{method:6s} deformational: l2 {np.array2string(np.array(e), precision=3)}"
                  f" orders {np.round(orders(e), 2)}", flush=True)
