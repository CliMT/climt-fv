"""The smallest model with tracers, to test the promises: air on a ring of cells under a fixed wind, RK3."""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import tracers
from climt_fv._xp import namespace
from climt_fv.flux import flux_divergence
from climt_fv.grids import CartesianGrid
from climt_fv.integrate import ws_rk3
from climt_fv.positivity import renormalise_outflow
from climt_fv.transport import face_value
from tests.tracer_promises import Model, carried

CELLS, DT = 40, .5
GRID = CartesianGrid((1, CELLS), (1., 1.), (True, True))


class ToyState(NamedTuple):
    mass: Any
    tracers: Any = ()


def _wind():
    return 1. + .4 * np.sin(2 * np.pi * np.arange(CELLS) / CELLS)[None]


def step(state, limiter, positive, *, face_mass=lambda m: .5 * (m + namespace(m).roll(m, 1, -1))):
    """One step. ``face_mass`` is the mass on the faces that the tracers' flux uses if it is not that of the air."""
    wind, transports = _wind(), carried(limiter, positive)

    def rhs(stage):
        def flux(how, amounts):
            under = face_mass(stage.mass) * wind
            return tracers.each(lambda amount: under * face_value(
                amount / stage.mass, under, GRID, axis=-1, scheme=how.scheme, limiter=how.limiter), amounts)

        air = .5 * (stage.mass + namespace(stage.mass).roll(stage.mass, 1, -1)) * wind
        flows = tracers.by_choice(flux, transports, stage.tracers)
        moved = tracers.each(lambda f: -flux_divergence(f, axis=-1, periodic=True), flows)
        return ToyState(-flux_divergence(air, axis=-1, periodic=True), moved), flows

    new, flows = ws_rk3(state, rhs, DT)

    def cut(flow, amount):
        # a hair less than all, so that rounding does not leave less than nothing
        kept, = renormalise_outflow((1 - 1e-14) * amount, (flow,), DT, axes=(-1,), periodic=(True,))
        return amount - DT * flux_divergence(kept, axis=-1, periodic=True)

    return new._replace(tracers=tracers.by_choice(
        lambda how, end, *more: tracers.each(cut, *more) if how.positive else end,
        transports, new.tracers, flows, state.tracers))


def toy(step=step):
    return Model(ToyState(1. + .3 * np.random.default_rng(5).random((1, CELLS))), lambda s: s.mass, 1., step)
