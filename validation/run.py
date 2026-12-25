"""Run one validation case at one configuration (spec 2026-12-13 §5.2, §5.6).

``run_2d`` drives the library through a 2-D case of LSPT2012 (Lauritzen et al.
2012, GMD 5, 887-901) as spec §5.2 fixes it, so that our numbers are like for
like with CAM-FV's:

* the grid is the Gauss–Legendre grid of ``GL_L`` nearest CAM-FV's Δλ;
* the step is T/N with N from ``steps_per_period`` (CAM-FV's published N where
  there is one, otherwise LSPT2012's nominal CN held with Δt ∝ Δλ);
* "ours" is ``scheme="centred4"`` with ``limiter="monotone"`` against CAM-FV
  "sp" and ``limiter="positive"`` against "un", never chosen per test.
  ``choose`` changes the scheme and the "sp" limiter for a whole session, and
  every record names both;
* the winds are evaluated analytically at t = (n + ½)Δt at cell centres, taken
  to faces with ``faces_from_centres(order=4)`` (spec §6: interpolated face
  winds, the path a GFS user of the library takes) and to Courant numbers with
  the grid's midpoint departure points (``courant_x``/``courant_y``);
  ``mass_flux="stream"`` instead takes the non-divergent flow's swept areas
  from its stream function at the cell corners (``stream_courant``), a
  diagnostic for air-mass drift (spec §6);
* the air mass starts at ``grid.cell_measure`` (δp ≡ 1, the paper's ρ = 1) and
  the sweep order alternates every step, ``reverse = bool(n % 2)``.

A configuration whose Courant numbers fail the library's ``check_courant``
(the check ``split_sweeps`` itself runs on each axis) is recorded as
``status="not runnable"`` with the ``ValueError`` text; it is not skipped.

Results records go to ``validation/results/<short-sha>[-dirty].json``.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from climt_fv import LatLonGrid, check_courant, split_sweeps
from climt_fv.reconstruct import SCHEMES
from validation.cases.lauritzen2012 import (FLOWS, GL_L, PERIOD, TRACERS, cell_centres,
                                            nondivergent_streamfunction)

SETTING = {"scheme": "centred4", "sp": "monotone", "un": "positive"}  # spec §5.2: one configuration for all tests
VARIANTS = ("sp", "un")
LIMITER_NAMES = ("monotone", "colella_sekora", "positive", "none")
MASS_FLUXES = ("faces", "stream")  # spec §6: face winds (default), or the stream function

# Lauritzen et al. (2014), app. A1: CAM-FV's published steps per period T.
PUBLISHED_STEPS = {(1.5, 0.2): 2400, (1.5, 1.2): 480, (0.75, 0.2): 7200, (0.75, 1.2): 960}
# Steps per period at 1.5° for LSPT2012's nominal CN (spec §5.2). 2400 and 480
# are the published 1.5° steps; 720 = 480·(1.2/0.8) scales the CN 1.2 step's
# Δt by 0.8/1.2 (the CN 0.2 step would give 2400·(0.2/0.8) = 600: the
# published steps do not imply one Courant number per CN).
N15 = {0.2: 2400, 0.8: 720, 1.2: 480}

RESULTS_DIR = Path("validation") / "results"


def choose(scheme=None, limiter=None):
    """Use another reconstruction ``scheme`` or "sp" ``limiter`` (one of ``LIMITER_NAMES``) for every run from now on;
    what is not given stays. The pass marks do not change."""
    for name, value, known in (("scheme", scheme, SCHEMES), ("limiter", limiter, LIMITER_NAMES)):
        if value is not None and value not in known:
            raise ValueError(f"{name} must be one of {known}, got {value!r}")
    if scheme is not None:
        SETTING["scheme"] = scheme
    if limiter is not None:
        SETTING["sp"] = None if limiter == "none" else limiter


def setting() -> dict:
    """The names of the scheme and of the "sp" limiter in use, as in the results."""
    return {"scheme": SETTING["scheme"], "limiter": SETTING["sp"] or "none"}


def record(bar, ours, verdict, out, **more) -> dict:
    """What is kept of one number: the ``bar``, the setting, ours, the verdict and how the run ``out`` was done."""
    return {"bar": asdict(bar), **setting(), "ours": ours, "verdict": verdict, "cmax": out["cmax"],
            "steps": out["steps"], "wall_s": out["wall_s"], **more}


def steps_per_period(dlambda_deg: float, cn: float) -> int:
    """Whole steps per period T at CAM-FV resolution Δλ (degrees) and nominal CN.

    CAM-FV's published values win (T/2400 and T/480 at 1.5°, T/7200 and T/960
    at 0.75°). Elsewhere LSPT2012's CN (eq. 24, CN = u_max Δt/Δx at the equator)
    is held at its nominal value, anchored on the 1.5° steps with Δt ∝ Δλ:
    N = round(N15[cn] · 1.5/Δλ). The published 0.75° steps are not on that line
    (T/7200 at 0.75° is CN ≈ 0.15), which is why they are taken as published."""
    key = (float(dlambda_deg), float(cn))
    if key in PUBLISHED_STEPS:
        return PUBLISHED_STEPS[key]
    if cn not in N15:
        raise ValueError(f"CN must be one of {sorted(N15)}, got {cn!r}")
    return round(N15[cn] * 1.5 / dlambda_deg)


def grid_L(dlambda_deg: float) -> int:
    """The GL degree L for a Δλ in degrees: ``GL_L`` for CAM-FV's resolutions;
    otherwise the L whose equatorial Δλ = 360°/(2L − 1) is exactly ``dlambda_deg``
    (e.g. 360/63 for L = 32, for small test runs). Anything else raises."""
    if dlambda_deg in GL_L:
        return GL_L[dlambda_deg]
    if not dlambda_deg > 0:
        raise ValueError(f"Δλ must be positive, got {dlambda_deg!r}")
    nlon = 360.0 / dlambda_deg
    L = (round(nlon) + 1) // 2
    if L < 2 or abs(nlon - (2 * L - 1)) > 1e-9 * nlon:
        raise ValueError(f"Δλ = {dlambda_deg}° is neither in GL_L nor 360°/(2L − 1) of a GL grid")
    return L


@dataclass(frozen=True)
class Run2D:
    """One 2-D configuration. ``case`` is a label carried into the results
    (e.g. "1a"); ``flow`` is "nondivergent" (LSPT2012 eqs. 18-19) or
    "divergent" (eqs. 21-22); ``dlambda_deg`` is CAM-FV's Δλ; ``cn`` LSPT2012's
    nominal CN (0.2, 0.8, 1.2); ``variant`` "sp" or "un"; ``until`` the end
    time as a fraction of the period T; ``tracers`` names from
    ``lauritzen2012.TRACERS``, advected together. ``steps`` overrides
    ``steps_per_period`` (steps per period T, for tests). ``mass_flux`` is
    "faces" (interpolated face winds, spec §6) or "stream" (swept areas from
    the stream function of eq. 20 at the cell corners, ``stream_courant``;
    non-divergent flow only)."""

    case: str
    flow: str
    dlambda_deg: float
    cn: float
    variant: str
    until: float
    tracers: tuple[str, ...]
    steps: int | None = None
    mass_flux: str = "faces"


def _check_config(cfg: Run2D):
    if cfg.flow not in FLOWS:
        raise ValueError(f"flow must be one of {sorted(FLOWS)}, got {cfg.flow!r}")
    if cfg.mass_flux not in MASS_FLUXES:
        raise ValueError(f"mass_flux must be one of {MASS_FLUXES}, got {cfg.mass_flux!r}")
    if cfg.mass_flux == "stream" and cfg.flow != "nondivergent":
        raise ValueError(f"mass_flux='stream' needs the non-divergent flow (the {cfg.flow!r} "
                         "flow has no stream function)")
    if cfg.variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {cfg.variant!r}")
    unknown = [t for t in cfg.tracers if t not in TRACERS]
    if not cfg.tracers or unknown:
        raise ValueError(f"tracer names must be from {sorted(TRACERS)}, got {cfg.tracers!r}")
    per_period = cfg.steps if cfg.steps is not None else steps_per_period(cfg.dlambda_deg, cfg.cn)
    n = cfg.until * per_period
    nsteps = round(n)
    if cfg.until < 0 or per_period < 1 or abs(n - nsteps) > 1e-9 * max(per_period, 1):
        raise ValueError(f"until = {cfg.until} T is not a whole number of steps of T/{per_period}")
    return grid_L(cfg.dlambda_deg), per_period, nsteps


def stream_courant(grid, t, dt):
    """Courant numbers ``(cx, cy)`` of the non-divergent flow (LSPT2012
    eqs. 18-19) from its stream function, eq. (20), at the cell corners: a
    discretely non-divergent alternative to interpolated face winds (spec §6).

    ψ is evaluated at time ``t`` (the caller passes t = (n + ½)Δt) at the
    corners, latitude edges × longitude edges λ_i − Δλ/2 (x-face i lies at
    λ_i − Δλ/2, between cells i − 1 and i). With eqs. (16)-(17),
    u = −∂ψ/∂θ and v = (1/cos θ) ∂ψ/∂λ, so the area swept in one step

    * eastward through an x-face is ∫ u R dθ · Δt = R Δt (ψ_south − ψ_north),
    * northward through a y-face is ∫ v R cos θ dλ · Δt = R Δt (ψ_east − ψ_west).

    Each corner value is shared by the four faces meeting there, so the net
    swept area into every cell cancels identically, up to roundoff. The
    Courant numbers are those areas over the upwind cell's ``cell_measure``,
    in the grid's index directions (eastward along x; along y the index runs
    southward when rows run north-first), so ``swept_flux_courant`` sweeps
    exactly these areas: |c|·(the row's measure) zonally, where all cells of
    a row are equal, and |c|·(the upwind row's measure) meridionally. The
    polar faces are exactly 0."""
    R = grid.radius
    sign = -1.0 if grid.north_first else 1.0  # index direction of northward motion
    lat_c, lon_c = np.meshgrid(grid.lat_edges, grid.lon - np.pi / grid.nlon, indexing="ij")
    psi = nondivergent_streamfunction(lon_c, lat_c, t, R)  # (nlat + 1, nlon) corners
    # x-face i of row j joins corners (j, i) and (j + 1, i); the north one is
    # j when rows run north-first, so ψ_south − ψ_north = −sign (ψ_{j+1} − ψ_j).
    cx = (-sign * R * dt) * (psi[1:] - psi[:-1]) / grid.cell_measure
    # y-face k of column i joins corners (k, i) (west) and (k, i + 1) (east).
    area_y = (sign * R * dt) * (np.roll(psi, -1, axis=-1) - psi)
    k = np.arange(grid.nlat + 1)[:, None]
    up = np.where(area_y >= 0, np.clip(k - 1, 0, grid.nlat - 1), np.clip(k, 0, grid.nlat - 1))
    mu = grid.cell_measure * np.ones((grid.nlat, grid.nlon))
    cy = area_y / np.take_along_axis(mu, up, axis=0)
    cy[[0, -1]] = 0.0
    return cx, cy


def run_2d(cfg: Run2D) -> dict:
    """Run ``cfg`` and return ``{"status", "reason", "fields", "initial", "grid",
    "cmax", "wall_s", "steps", "dt", "mass", "mass_flux"}``.

    ``fields``/``initial`` map each tracer name to its mixing ratio q at
    ``until``·T and at t = 0 (cell-centre point values, LSPT2012 Sect. 2.2);
    ``cmax`` holds max |c| over every step taken, zonal ("x") and meridional
    ("y"); ``steps`` the steps taken, ``dt`` the step in seconds, ``mass`` the
    final air mass (it drifts from ``grid.cell_measure``: with face winds
    because their fluxes are non-divergent only to O(Δx²) and the split step
    has a time error second order in Δt, in the polar rows at L = 32 3% at
    126 steps and 0.4% at 504; with
    ``mass_flux="stream"`` because each sweep of the split step is divergent
    on its own and the Eulerian swept areas lack the departure term, a drift
    first order in Δt) and
    ``mass_flux`` the configuration's mass-flux path.

    A bad configuration (unknown flow, variant, tracer or mass flux,
    ``mass_flux="stream"`` with the divergent flow, Δλ with no GL grid,
    ``until`` off the step grid) raises ``ValueError``. A Courant number that
    fails ``check_courant`` returns ``status="not runnable"``, ``fields={}``
    and the step, axis and ``ValueError`` text in ``reason``."""
    L, per_period, nsteps = _check_config(cfg)
    t0 = time.perf_counter()
    winds = FLOWS[cfg.flow]
    limiter = SETTING[cfg.variant]
    grid = LatLonGrid.from_sampling("gl", L)
    lon, lat = cell_centres(grid)
    q0 = np.stack([TRACERS[name](lon, lat) for name in cfg.tracers])
    initial = {name: q0[i].copy() for i, name in enumerate(cfg.tracers)}
    m = grid.cell_measure * np.ones(q0.shape[1:])
    q = q0
    dt = PERIOD / per_period
    cmax = {"x": 0.0, "y": 0.0}

    def done(status, reason, fields, steps):
        return {"status": status, "reason": reason, "fields": fields, "initial": initial,
                "grid": grid, "cmax": cmax, "wall_s": time.perf_counter() - t0,
                "steps": steps, "dt": dt, "mass": m, "mass_flux": cfg.mass_flux}

    for n in range(nsteps):
        if cfg.mass_flux == "stream":
            cx, cy = stream_courant(grid, (n + 0.5) * dt, dt)
        else:
            u_x, v_y = grid.faces_from_centres(*winds(lon, lat, (n + 0.5) * dt, grid.radius),
                                               order=4)
            cx, cy = grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)
        cmax["x"] = max(cmax["x"], float(np.abs(cx).max()))
        cmax["y"] = max(cmax["y"], float(np.abs(cy).max()))
        sweeps = [(-1, cx, "zonal"), (-2, cy, "meridional")]
        for axis, c, name in sweeps[::-1] if n % 2 else sweeps:  # split_sweeps' order
            try:
                check_courant(c, axis=axis, periodic=grid.is_periodic(axis))
            except ValueError as err:
                return done("not runnable", f"step {n}, {name} sweep: {err}", {}, n)
        m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(n % 2),
                            scheme=SETTING["scheme"], limiter=limiter)
    fields = {name: q[i] for i, name in enumerate(cfg.tracers)}
    return done("ok", "", fields, nsteps)


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True).stdout


def _changed_paths(root: Path) -> list[str]:
    """Paths (relative to the repository top) that ``git status`` reports as
    modified, staged, deleted, renamed (both names) or untracked."""
    out = _git(root, "status", "--porcelain", "-z", "--untracked-files=all").split("\0")
    paths, i = [], 0
    while i < len(out):
        entry = out[i]
        i += 1
        if not entry:
            continue
        paths.append(entry[3:])
        if entry[0] in "RC":  # the next token is the rename/copy source
            paths.append(out[i])
            i += 1
    return paths


def results_path(root: Path) -> Path:
    """``<root>/validation/results/<short-sha>[-dirty].json``.

    ``-dirty`` when the working tree differs from HEAD (modified, staged or
    untracked files), so results are never attributed to a clean commit they
    did not come from (spec Review Focus 4). Files under
    ``validation/results/`` are ignored: a run's own output does not make the
    tree dirty."""
    root = Path(root)
    sha = _git(root, "rev-parse", "--short", "HEAD").strip()
    top = Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve()
    results = (root / RESULTS_DIR).resolve()
    try:
        prefix = results.relative_to(top).as_posix() + "/"
    except ValueError:  # results directory outside the repository
        prefix = None
    dirty = any(prefix is None or not p.startswith(prefix) for p in _changed_paths(root))
    return root / RESULTS_DIR / f"{sha}{'-dirty' if dirty else ''}.json"


def _to_json(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"{type(obj).__name__} is not JSON serialisable")


def append_result(record: dict, path: Path) -> None:
    """Append ``record`` to the JSON list in ``path`` (created with its parent
    directories if missing). NumPy scalars and arrays are stored as Python
    numbers and lists. The file is replaced atomically, under a lock, so runs
    in several processes can share it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _append(record, path)


def _append(record, path):
    records = json.loads(path.read_text()) if path.exists() else []
    records.append(record)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(records, f, indent=1, default=_to_json)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
