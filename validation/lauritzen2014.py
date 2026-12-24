"""Suite 1: our number for each CAM-FV number of Lauritzen et al. (2014) (spec 2026-12-13 §5.3)."""

from __future__ import annotations

import functools

import numpy as np

from validation.diagnostics import filament_lf, normalised_norms, phi_extrema
from validation.mixing import NAMES, mixing_diagnostics
from validation.run import Run2D, run_2d

TRACERS = {"1a": ("gaussian_hills",), "1b": ("cosine_bells",), "1c": ("cosine_bells",), "1d": ("slotted_cylinders",),
           "1e": ("cosine_bells", "correlated_cosine_bells"), "1f": ("cosine_bells",)}
UNTIL = {"T": 1.0, "T/2": 0.5}
# Runs that share a flow, grid, step and end time carry their tracers together.
SHARED = {("nondivergent", 1.0): ("gaussian_hills", "cosine_bells"),
          ("nondivergent", 0.5): ("cosine_bells", "correlated_cosine_bells", "slotted_cylinders"),
          ("divergent", 1.0): ("cosine_bells",)}


def config(bar) -> Run2D:
    flow = "divergent" if bar.test == "1f" else "nondivergent"
    until = UNTIL[bar.time]
    return Run2D(case="lauritzen2014", flow=flow, dlambda_deg=bar.resolution_deg, cn=bar.cn, variant=bar.variant,
                 until=until, tracers=SHARED[flow, until])


run = functools.lru_cache(maxsize=2)(run_2d)


def ours(bar, out) -> float:
    """The quantity of ``bar`` from ``out``, the ``run_2d`` result of ``config(bar)``."""
    name = TRACERS[bar.test][0]
    q, q0, area = out["fields"][name], out["initial"][name], out["grid"].cell_measure
    if bar.quantity in ("l2", "linf"):
        return normalised_norms(q, q0, area)[bar.quantity]
    if bar.quantity in ("phi_min", "phi_max"):
        return phi_extrema(q, q0)[bar.quantity == "phi_max"]
    if bar.quantity.startswith("lf_"):
        return float(filament_lf(q, q0, area, [float(bar.quantity[3:])])[0])
    xi = out["fields"][TRACERS["1e"][1]]
    return float(mixing_diagnostics(q, xi, np.broadcast_to(area, q.shape).ravel())[NAMES.index(bar.quantity)])
