"""What the library's box does to tracers with its tapered end layers, with and without ``tracer_positive``.

    PYTHONPATH=<root of the repository> python tapered_cut.py rough slice|squares|hexagons
    PYTHONPATH=<root of the repository> python tapered_cut.py sums

The setups are those of ends.py, which had its own copy of the step. rough: 60 steps with 4 sub-steps, tracers of 0 and 1;
the range, and how far a tag and its rest are from 1. sums: 30 steps on squares; does a tag equal the sum of its two parts?"""
import sys
from dataclasses import replace
import numpy as np
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.model import max_stable_dt, step
from climt_fv.planet import Planet
from tests.dycore_helpers import rough_state
PL = Planet.earth()


def start(shape, lattice):
    cfg = DycoreConfig(shape, 2e3, lattice, n_acoustic=4)
    state, column = rough_state(cfg, PL, 2)
    return cfg, state, column, .8 * float(max_stable_dt(state, cfg, PL, column=column, safety=1.))


def moved(state, ratios, cfg, column, dt, steps, limiter, cut):
    """The mixing ratios after each step."""
    options = replace(cfg, tracer_limiter=limiter, tracer_positive=cut)
    state = state._replace(tracers=state.mass * np.stack(ratios))
    for _ in range(steps):
        state, _ = step(state, options, PL, column, dt)
        yield state.tracers / state.mass


def rough(name):
    lattice, shape = {"slice": ("squares", (10, 1, 16)), "squares": ("squares", (10, 12, 12)), "hexagons": ("hexagons", (10, 12, 12))}[name]
    cfg, state, column, dt = start(shape, lattice)
    noise = (np.random.default_rng(1).random(shape) > .8) * 1.
    spot = np.zeros(shape)
    spot[4:6, :, 3:6] = 1.
    for limiter in ("monotone", None):
        for cut in (False, True):
            lo, hi, inner, off = 0., 0., 0., 0.
            for c in moved(state, (noise, 1 - noise, spot), cfg, column, dt, 60, limiter, cut):
                lo, hi = min(lo, c.min()), max(hi, c.max() - 1)
                inner = max(inner, -c[:, 2:-2].min(), c[:, 2:-2].max() - 1)
                off = max(off, abs(c[0] + c[1] - 1).max())
            print(f"{name:9s} limiter {limiter!s:8s} cut {cut!s:5s}: min {lo:8.1e}  max-1 {hi:7.1e}  "
                  f"out of range two or more layers inside {inner:7.1e}  tag+rest-1 {off:7.1e}", flush=True)


def sums():
    cfg, state, column, dt = start((10, 12, 12), "squares")
    tag = (np.random.default_rng(1).random(cfg.shape) > .5) * 1.
    part = np.random.default_rng(2).random(cfg.shape) > .5
    for limiter in (None, "monotone"):
        for cut in (False, True):
            *_, c = moved(state, (tag, 1 - tag, tag * part, tag * ~part), cfg, column, dt, 30, limiter, cut)
            print(f"limiter {limiter!s:8s} cut {cut!s:5s}: tag + rest - 1 {abs(c[0] + c[1] - 1).max():.1e}, parts - tag {abs(c[2] + c[3] - c[0]).max():.1e}", flush=True)


sums() if sys.argv[1] == "sums" else rough(sys.argv[2])
