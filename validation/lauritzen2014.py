"""Suite 1: our number for each CAM-FV number of Lauritzen et al. (2014) (spec 2026-12-13 §5.3)."""

from __future__ import annotations

import functools

import numpy as np

from validation.diagnostics import filament_lf, normalised_norms, phi_extrema
from validation.mixing import NAMES, mixing_diagnostics
from validation.reference import load_bars
from validation.run import Run2D, run_2d

TRACERS = {"1a": ("gaussian_hills",), "1b": ("cosine_bells",), "1c": ("cosine_bells",), "1d": ("slotted_cylinders",),
           "1e": ("cosine_bells", "correlated_cosine_bells"), "1f": ("cosine_bells",)}
UNTIL = {"T": 1.0, "T/2": 0.5}


def _physics(bar):
    return bar.test == "1f", bar.resolution_deg, bar.cn, bar.variant, bar.time


@functools.lru_cache
def _tracers():
    """The tracers that the bars need for each flow, grid, step and end time: they are carried together."""
    needed = {}
    for bar in load_bars(suite="1"):
        needed.setdefault(_physics(bar), set()).update(TRACERS[bar.test])
    return {key: tuple(sorted(names)) for key, names in needed.items()}


def config(bar) -> Run2D:
    return Run2D(case="lauritzen2014", flow="divergent" if bar.test == "1f" else "nondivergent",
                 dlambda_deg=bar.resolution_deg, cn=bar.cn, variant=bar.variant, until=UNTIL[bar.time],
                 tracers=_tracers()[_physics(bar)])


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
