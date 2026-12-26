"""The terminator "toy" chemistry test of Lauritzen et al. (2015), Geosci. Model Dev. 8, 1299-1313 (LCLVT2015).

Two species react, X2 → 2 X in sunlight (rate k1) and X + X → X2 everywhere (rate k2), while the non-divergent flow of
LSPT2012 (eqs. 18-19; LCLVT2015 app. A) carries them for 12 days. The total XT = X + 2 X2 starts uniform and neither the
chemistry nor the flow changes it, so any departure from its initial value is an error of the transport scheme.

The chemistry is the closed form of LCLVT2015 app. F, as in the paper's ``chemistry.F90``. Angles are in radians here,
in degrees there.
"""

from __future__ import annotations

import time

import numpy as np

from climt_fv import LatLonGrid, split_sweeps
from validation.cases.lauritzen2012 import DAY, cell_centres, nondivergent_winds
from validation.diagnostics import normalised_norms
from validation.run import SETTING

XT = 4e-6  # initial X + 2 X2, mol/mol
SUN = np.radians(20.0), np.radians(300.0)  # latitude and longitude at which k1 peaks
L_CAMFV = 144  # Δλ = 1.254°, CAM-FV's 1.25° (its Δφ is 0.94°, ours 1.25°)


def k_rates(lat, lon):
    """Rates (k1, k2) in 1/s: k1 is the cosine of the angle from ``SUN``, 0 at night; k2 = 1."""
    lat0, lon0 = SUN
    return np.maximum(0.0, np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0)), 1.0


def initial_state(lat, lon):
    """(X, X2) in chemical equilibrium with X + 2 X2 = ``XT``."""
    k1, k2 = k_rates(lat, lon)
    r = k1 / (4 * k2)
    x = np.sqrt(r * r + 2 * XT * r) - r
    return x, 0.5 * (XT - x)


def chemistry_step(lat, lon, x, x2, dt):
    """(X, X2) after the reactions alone have acted for ``dt`` seconds."""
    k1, k2 = k_rates(lat, lon)
    r = k1 / (4 * k2)
    det = np.sqrt(r * r + 2 * r * (x + 2 * x2))
    decay = np.exp(-4 * k2 * det * dt)
    small = det * k2 * dt <= 1e-16  # night: (1 − decay)/(det dt) → 4 k2
    el = np.where(small, 4 * k2, (1 - decay) / np.where(small, 1.0, det * dt))
    dx = -dt * el * (x - det + r) * (x + det + r) / (1 + decay + dt * el * (x + r))
    return x + dx, x2 - 0.5 * dx


def run_terminator(L=L_CAMFV, dt_tracer=900.0, dt_coupling=1800.0, variant="sp", days=12.0, every=0.25) -> dict:
    """Transport and chemistry for ``days``; the errors of X + 2 X2 every ``every`` days.

    Each coupling step takes the transport steps and then applies the chemistry once, CAM-FV's order (LCLVT2015 app. E,
    footnote 3). Scheme, limiter, winds and sweep order are those of ``validation.run.run_2d``.

    Returns ``{"lt": [(day, l2, linf), ...], "fields", "grid", "cmax", "steps", "wall_s"}``."""
    n_tracer, n_steps, n_every = dt_coupling / dt_tracer, days * DAY / dt_coupling, every * DAY / dt_coupling
    if any(n < 1 or n != round(n) for n in (n_tracer, n_steps, n_every)):
        raise ValueError("dt_tracer must fit a whole number of times into dt_coupling, and dt_coupling into days and "
                         "every")
    t0 = time.perf_counter()
    grid = LatLonGrid.from_sampling("gl", L)
    lon, lat = cell_centres(grid)
    q = np.stack(initial_state(lat, lon))
    m = grid.cell_measure * np.ones(lon.shape)
    cmax, lt, n = {"x": 0.0, "y": 0.0}, [], 0
    for step in range(1, round(n_steps) + 1):
        for _ in range(round(n_tracer)):
            winds = nondivergent_winds(lon, lat, (n + 0.5) * dt_tracer, grid.radius)
            u_x, v_y = grid.faces_from_centres(*winds, order=4)
            cx, cy = grid.courant_x(u_x, dt_tracer), grid.courant_y(v_y, dt_tracer)
            cmax = {"x": max(cmax["x"], float(np.abs(cx).max())), "y": max(cmax["y"], float(np.abs(cy).max()))}
            m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(n % 2), scheme=SETTING["scheme"],
                                limiter=SETTING[variant])
            n += 1
        q = np.stack(chemistry_step(lat, lon, *q, dt_coupling))
        if step % round(n_every) == 0:
            norms = normalised_norms(q[0] + 2 * q[1], np.full(lon.shape, XT), grid.cell_measure)
            lt.append((step * dt_coupling / DAY, norms["l2"], norms["linf"]))
    return {"lt": lt, "fields": {"X": q[0], "X2": q[1]}, "grid": grid, "cmax": cmax, "steps": n,
            "wall_s": time.perf_counter() - t0}
