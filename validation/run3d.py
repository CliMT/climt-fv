"""Run a DCMIP 2012 transport test on height levels (spec 2026-12-13 §5.2, suite 2).

As in ``validation.run``: Gauss–Legendre grid nearest CAM-FV's spacing, ``centred4`` with the monotone limiter (by
default) against its shape-preserving runs, analytic winds at the middle of each step taken to faces by
``faces_from_centres``, sweep order reversed every other step. Levels are fixed in height, index
increasing upward; a cell holds the air ρ(z_k)·area·Δz and the vertical mass flux is ρ·w·area·Δt on its top and bottom.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from climt_fv import LatLonGrid, split_sweeps
from validation.cases.dcmip2012 import A, CASES, Z_TOP, density, levels
from validation.run import SETTING, grid_L

STEP_AT_1_DEGREE = 1800.0  # s; assumed: the paper gives no step. CAM-FV's usual physics step at 1°


@dataclass(frozen=True)
class Run3D:
    """One run: ``test`` "1-1" or "1-2", ``dlambda_deg`` CAM-FV's spacing, ``nlev`` levels, ``variant`` "sp" or "un",
    ``dt`` the step in seconds (None: ``base_step``), ``until`` the end and ``save`` the times to keep the tracers at,
    both as fractions of the test's period."""

    test: str
    dlambda_deg: float
    nlev: int
    dt: float | None = None
    variant: str = "sp"
    until: float = 1.0
    save: tuple[float, ...] = (1.0,)


def _axes(grid, z):
    return grid.lon[None, None, :], grid.lat[None, :, None], np.asarray(z)[:, None, None]


def base_step(cfg: Run3D) -> float:
    """1800 s · Δλ/1°, split into the fewest equal parts with a meridional Courant number below 1.

    CAM-FV splits its tracer step the same way: ``nsplt = int(1 + cymax)`` in ``trac2d.F90``. Both flows have their
    strongest meridional wind at t = 0 and in the lowest or the highest level."""
    grid = LatLonGrid.from_sampling("gl", grid_L(cfg.dlambda_deg), radius=A)
    half = 0.5 * Z_TOP / cfg.nlev
    u, v, _ = CASES[cfg.test][0](*_axes(grid, [half, Z_TOP - half]), 0.0)
    ones = np.ones((2, grid.nlat, grid.nlon))
    step = STEP_AT_1_DEGREE * cfg.dlambda_deg
    return step / int(1 + np.abs(grid.courant_y(grid.faces_from_centres(u * ones, v * ones, order=4)[1], step)).max())


def run_3d(cfg: Run3D) -> dict:
    """Run ``cfg``; the keys are those of ``validation.run.run_2d``, with ``fields`` the tracers at each saved time
    ``{fraction: {name: q}}``, and ``z`` the level interfaces and ``volume`` the cells' volumes (nlev, nlat, 1)."""
    winds, tracers, period = CASES[cfg.test]
    dt = base_step(cfg) if cfg.dt is None else cfg.dt
    marks = {f: f * period / dt for f in {*cfg.save, cfg.until}}
    if any(abs(n - round(n)) > 1e-9 * max(n, 1) or f > cfg.until for f, n in marks.items()):
        raise ValueError(f"the saved times and the end must be whole numbers of steps of {dt} s, none after the end")
    t0 = time.perf_counter()
    grid = LatLonGrid.from_sampling("gl", grid_L(cfg.dlambda_deg), radius=A, nlev=cfg.nlev)
    z = levels(cfg.nlev)
    lon, lat, zc = _axes(grid, 0.5 * (z[1:] + z[:-1]))
    zf = z[:, None, None]
    shape = (cfg.nlev, grid.nlat, grid.nlon)
    initial = {k: q * np.ones(shape) for k, q in tracers(lon, lat, zc).items()}
    q = np.stack(list(initial.values()))
    volume = grid.cell_measure * (Z_TOP / cfg.nlev) * np.ones((cfg.nlev, 1, 1))
    m0 = density(zc) * volume * np.ones(shape)
    m, fields, cmax = m0, {}, {"x": 0.0, "y": 0.0, "z": 0.0}

    def done(status, reason, steps):
        return {"status": status, "reason": reason, "fields": fields, "initial": initial, "grid": grid, "z": z,
                "volume": volume, "mass": m, "initial_mass": m0, "cmax": cmax, "steps": steps, "dt": dt,
                "wall_s": time.perf_counter() - t0}

    def keep(n):
        for f in cfg.save:
            if round(marks[f]) == n:
                fields[f] = dict(zip(initial, q))

    keep(0)
    for n in range(round(marks[cfg.until])):
        t = (n + 0.5) * dt
        u, v, _ = winds(lon, lat, zc, t)
        u_x, v_y = grid.faces_from_centres(u * np.ones(shape), v * np.ones(shape), order=4)
        cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)
        up = density(zf) * winds(lon, lat, zf, t)[2] * grid.cell_measure * dt * np.ones((1, 1, grid.nlon))
        up[[0, -1]] = 0.0
        cz = np.abs(up[1:-1]) / np.where(up[1:-1] > 0, m0[:-1], m0[1:])
        for axis, c in (("x", cx), ("y", cy), ("z", cz)):
            cmax[axis] = max(cmax[axis], float(np.abs(c).max()))
        try:
            m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, vertical_mass_flux=up, reverse=bool(n % 2),
                                scheme=SETTING["scheme"], limiter=SETTING[cfg.variant],
                                max_whole_cells_z=int(np.ceil(2 * cmax["z"])) + 1)
        except ValueError as err:
            return done("not runnable", f"step {n}: {err}", n)
        keep(n + 1)
    return done("ok", "", round(marks[cfg.until]))
