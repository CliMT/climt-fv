"""Run one or more LCS vertical modes to common frame times.

All modes share one static ``SWParams`` (the basin, Coriolis, winds and
sponges) and differ only in their traced ``SWPhys`` (g′, H, r, γ_h), so
under JAX they share one compiled chunk per distinct number of steps per
frame. Each mode takes its own time step: the largest dtₙ = frame_interval/kₙ
(kₙ an integer) within ``max_stable_dt``, so every mode lands on the frame
times. The gravity-wave limit grows like 1/cₙ, but the inertial limit
√3/f_max caps it, so high modes share a kₙ.

Budgets (Colab's free CPU): ``CELL_STEPS_BUDGET`` cell-steps per run, about
5 minutes. It is derived from a measurement: 2.4 ms per step at
480 × 240 = 115 200 cells on JAX CPU (2026-12-14) is 2.1×10⁻⁸ s per
cell-step; ×2 for 2 threads and ×2 for Colab gives 8.3×10⁻⁸ s, and 300 s
then allows 3.6×10⁹ cell-steps. Frames are capped at ``memory_limit`` bytes
(1 GB).
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np

from climt_fv._xp import namespace, require_x64, tree_map
from climt_fv.lcs.domain import Domain, G, Mode
from climt_fv.shallow_water import SWState, max_stable_dt, rest_state, run

CELL_STEPS_BUDGET = 3.6e9
SECONDS_PER_CELL_STEP = 8.3e-8
"""Colab's free CPU (estimated: see the module docstring)."""
_BACKENDS = ("jax", "numpy")


@dataclass
class ModeRun:
    """Frame times ``t`` (s, frame_interval·(1…n_frames)), one stacked
    snapshot pytree per mode in ``frames`` (NumPy arrays, leading frame
    axis), and each mode's time step and steps per frame."""

    t: np.ndarray
    frames: list
    dt: list
    steps_per_frame: list


def book_frame(domain: Domain, mode: Mode):
    """A snapshot reducer giving the interior's p (m² s⁻²), sea level d (m),
    u and v (m s⁻¹) as float32, with the sponge extensions cropped off."""
    scale = mode.c**2 / mode.H
    H = mode.H

    def frame(state):
        u, v, h = state.u, state.v, state.h
        xp = namespace(u, v, h)
        p = (h[domain.crop_c] - H) * scale
        return {"p": p.astype(xp.float32), "d": (p / G).astype(xp.float32),
                "u": u[domain.crop_u].astype(xp.float32), "v": v[domain.crop_v].astype(xp.float32)}

    return frame


def _steps_per_frame(p, mode, nu_h, frame_interval, safety):
    limit = max_stable_dt(p, safety, mode.phys(nu_h))
    return max(1, math.ceil(frame_interval / limit))


def _nbytes(tree):
    total = []
    tree_map(lambda x: total.append(np.asarray(x).nbytes), tree)
    return sum(total)


def estimate(domain, modes, nu_h, frame_interval, n_frames, snapshot=None, safety=0.9):
    """Predicted cost of ``run_modes``, without stepping: ``steps`` (one total
    per mode), ``cell_steps`` (Σ steps · cells of the extended basin) and
    ``frame_bytes`` (all modes' frames; a custom ``snapshot`` is measured on
    a rest state)."""
    p = domain.params(modes[0], nu_h)
    steps = [n_frames * _steps_per_frame(p, m, nu_h, frame_interval, safety) for m in modes]
    cell_steps = sum(steps) * p.nx * p.ny
    frame_bytes = 0
    for m in modes:
        snap = snapshot or book_frame(domain, m)
        frame_bytes += n_frames * _nbytes(snap(rest_state(p, phys=m.phys(nu_h))))
    return {"steps": steps, "cell_steps": cell_steps, "frame_bytes": frame_bytes}


def run_modes(domain, modes, initial=None, *, nu_h=0.0, winds=(), frame_interval, n_frames,
              snapshot=None, backend="jax", safety=0.9, memory_limit=1e9) -> ModeRun:
    """Run each of ``modes`` on ``domain`` and keep ``n_frames`` frames, one
    every ``frame_interval`` seconds.

    ``initial`` is a list of ``SWState`` (one per mode; None, or a None entry,
    means rest). Their h may be ≤ 0: it only stands for the mode's pressure.
    ``snapshot(state) -> pytree`` reduces each frame (default:
    ``book_frame`` of that mode). ``backend`` is "jax" (float64; raises
    ``JaxPrecisionError`` if ``jax_enable_x64`` is off) or "numpy".

    Before stepping: raises ValueError if the frames would exceed
    ``memory_limit`` bytes, and warns (UserWarning) if the run exceeds
    ``CELL_STEPS_BUDGET``, with the predicted time on Colab's free CPU."""
    if backend not in _BACKENDS:
        raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
    if backend == "jax":
        require_x64()
    modes = list(modes)
    if not modes:
        raise ValueError("run_modes needs at least one mode")
    if initial is None:
        initial = [None] * len(modes)
    initial = list(initial)
    if len(initial) != len(modes):
        raise ValueError(f"initial must hold one state per mode: got {len(initial)} for "
                         f"{len(modes)} modes")
    if not (isinstance(n_frames, (int, np.integer)) and not isinstance(n_frames, bool) and n_frames >= 1):
        raise ValueError(f"n_frames must be an integer >= 1, got {n_frames!r}")
    if not frame_interval > 0:
        raise ValueError(f"frame_interval must be > 0, got {frame_interval!r}")

    est = estimate(domain, modes, nu_h, frame_interval, n_frames, snapshot, safety)
    if est["frame_bytes"] > memory_limit:
        raise ValueError(
            f"the frames would take {est['frame_bytes'] / 1e9:.2f} GB, more than the "
            f"{memory_limit / 1e9:.2f} GB limit; keep fewer frames (smaller n_frames or a "
            "longer frame_interval), a smaller domain, or a snapshot that keeps less.")
    if est["cell_steps"] > CELL_STEPS_BUDGET:
        secs = est["cell_steps"] * SECONDS_PER_CELL_STEP
        warnings.warn(
            f"this run takes {est['cell_steps']:.3g} cell-steps (budget {CELL_STEPS_BUDGET:.3g}), "
            f"about {secs / 60:.0f} min on Colab's free CPU with the JAX backend (several times "
            "longer with NumPy); shorten the run, coarsen the grid, "
            "shrink the domain, or lower nu_h (a large nu_h shortens the time step).",
            UserWarning, stacklevel=2)

    p = domain.params(modes[0], nu_h, winds)
    if backend == "jax":
        import jax.numpy as jnp

        def to_backend(s):
            return SWState(*(jnp.asarray(x, dtype=jnp.float64) for x in s[:3]))
    else:
        def to_backend(s):
            return SWState(*(np.asarray(x, dtype=np.float64) for x in s[:3]))

    frames, dts, ks = [], [], []
    for mode, s0 in zip(modes, initial):
        phys = mode.phys(nu_h)
        k = _steps_per_frame(p, mode, nu_h, frame_interval, safety)
        dt = frame_interval / k
        rest = rest_state(p, phys=phys)
        if s0 is not None:
            carried = s0[3] if len(s0) > 3 else None
            if carried is not None and (np.ndim(carried) == 0 or len(carried) > 0):
                raise ValueError("the initial states of run_modes may not hold tracers: a mode's wind is only a part "
                                 "of the wind, and a tracer moves with the sum over all modes")
            for name, a, b in zip(SWState._fields[:3], s0, rest):
                if np.shape(a) != np.shape(b):
                    raise ValueError(
                        f"initial state field {name} has shape {np.shape(a)}, but this domain's "
                        f"grid needs {np.shape(b)}; build the initial state from the same Domain "
                        "(same res and open sides) passed to run_modes")
        state = to_backend(rest if s0 is None else s0)
        res = run(state, p, dt, k * n_frames, save_every=k, check_every=k, phys=phys, positive_h=False,
                  snapshot=snapshot or book_frame(domain, mode))
        frames.append(tree_map(np.asarray, res.snapshots))
        dts.append(dt)
        ks.append(k)
    t = frame_interval * np.arange(1, n_frames + 1, dtype=np.float64)
    return ModeRun(t=t, frames=frames, dt=dts, steps_per_frame=ks)


def run_mode(domain, mode, initial=None, **kw) -> ModeRun:
    """``run_modes`` for a single mode and a single initial state."""
    return run_modes(domain, [mode], [initial], **kw)
