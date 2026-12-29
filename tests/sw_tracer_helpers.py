"""A rough planar shallow-water model for the promises about tracers."""

from dataclasses import replace

import numpy as np

from climt_fv.shallow_water import SWParams, SWState, geometry, max_stable_dt, step
from tests.tracer_promises import Model

# the cells are not square, or a mistake of dx for dy would go unseen
PARAMS = SWParams(nx=20, ny=16, Lx=2e5, Ly=2.4e5, nonlinear=True, A=200., tau0=0., wind="none")


def rough(p, speed=1., seed=2):
    """Winds of random sign and depths uneven by 10 %, at rest on the walls."""
    rng, g = np.random.default_rng(seed), geometry(p)
    u, v = speed * rng.standard_normal((p.ny, g.x_f.size)), speed * rng.standard_normal((g.y_f.size, p.nx))
    h = p.H * (1. + .1 * rng.standard_normal((p.ny, p.nx)))
    return SWState(np.where(g.wall_u[None], 0., u), np.where(g.wall_v[:, None], 0., v), h)


def model(p=PARAMS, step=step, wrap=lambda f: f):
    dt = max_stable_dt(p, safety=.7)

    def one(state, limiter, positive):
        q = replace(p, tracers=replace(p.tracers, limiter=limiter, positive=positive))
        return step(state, q, dt)[0]

    return Model(rough(p), lambda s: s.h, 1., wrap(one))
