"""The box between plates with acoustic sub-steps, which the package refuses, and three ways to apply its conduction and
viscosity. For the scripts beside it; nothing here changes the package. NumPy only.

``when`` says when they act in a step of the length dt:

    held     evaluated once, at the start, and held over the step, as box.step does
    stages   evaluated anew at the state of every Runge-Kutta stage and held over that stage
    before   evaluated once; the state takes dt times their rates first, and the step then runs without them

A slice does not couple the rows of an array (level, row, x). So one array holds many runs side by side, each with its
own step, viscosity and Prandtl number, given as arrays (1, rows, 1).
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-26-symmetric-substep"))

import old_order  # noqa: E402
from climt_fv import dycore  # noqa: E402
from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.benard import box, cases  # noqa: E402
from climt_fv.benard.physics import physics  # noqa: E402
from climt_fv.dycore import acoustic as new_order  # noqa: E402
from climt_fv.dycore.acoustic import Moved  # noqa: E402
from climt_fv.dycore.energy import slopes  # noqa: E402
from climt_fv.dycore.motion import motion_and_parts  # noqa: E402
from climt_fv.dycore.sources import source_rates  # noqa: E402
from climt_fv.integrate import ws_rk3  # noqa: E402

ORDERS = {"old": old_order, "new": new_order}


class Open(box.BoxConfig):
    """A BoxConfig that refuses nothing."""

    def __post_init__(self):
        pass


def thin_layer(ra=1e4, contrast=.1, cells=24, n_acoustic=4, wide=1., off_centring=.1, **kw):
    """(config, params, column, state) of cases.thin_layer with sub-steps and cells ``wide`` times as wide as deep."""
    config, params, column, state = cases.thin_layer(ra, contrast=contrast, cells=cells, **kw)
    grid = replace(config.dycore, n_acoustic=n_acoustic, spacing=wide * config.dycore.spacing,
                   off_centring=off_centring)
    return Open(grid, kind="dry", surface="plates"), params, column, state


def limits(case):
    """{what sets it: longest step in s} of box.max_stable_dt, without the margin."""
    config, params, column, state = case
    return {k.split()[0]: float(v) for k, v in box._limits(state.air, config, params, column).items()}


def step(air, slab, config, params, column, dt, when, order="new"):
    """The air after a step of ``dt`` seconds: dycore.model.step without tracers, with the sources by ``when``."""
    grid, planet, order = config.dycore, params.planet, ORDERS[order]

    def brought(state, slope):
        out, _ = physics(state, slab, dt, config.kind, config.surface, grid, params)
        return source_rates(dycore.sources.add(*out.values()), state, slope, grid)

    if when in ("held", "before"):
        held = brought(air, slopes(air, grid, planet, column))
    if when == "before":
        air = tree_map(lambda a, r: a + dt * r, air, held)

    def rhs(stage):
        slope = slopes(stage, grid, planet, column)
        rates, heat, parts = motion_and_parts(stage, slope, 0 * stage.mass, grid, planet, column)
        if when != "before":
            rates = tree_map(lambda a, b: a + b, rates, brought(stage, slope) if when == "stages" else held)
        if grid.n_acoustic is None:
            return rates, Moved(parts.fluxes.across, heat)
        return rates, order.frozen(stage, parts, heat, slope, planet)

    def fast(y, slow, at_stage, dtau):
        return order.sub_step(y, slow, at_stage, dtau, grid, planet, column)

    split = {} if grid.n_acoustic is None else {"fast_step": fast, "n_substeps": grid.n_acoustic}
    return ws_rk3(air, rhs, dt, **split)[0]


def survive(case, dts, seconds, when, order="new", viscous=1., conductive=1.):
    """[(time in s at which a run fails or None, its largest |w| at the end in m/s)], one run for each of ``dts``, with
    viscosity and conductivity times ``viscous`` and ``conductive`` (numbers or one for each run).

    A run fails when a field is not finite, a layer has no depth or no mass, or a wind passes 100 m/s.
    """
    config, params, column, state = case
    dts = np.asarray(dts, float)
    viscous, conductive = viscous + 0 * dts, conductive + 0 * dts
    ends, out, going = np.ceil(seconds / dts), [None] * dts.size, np.arange(dts.size)
    airs, n = tree_map(lambda a: np.repeat(a, dts.size, axis=1), state.air), 0
    while going.size:
        dt, mu, k = (a[going][None, :, None] for a in (dts, viscous, conductive))
        here = params._replace(viscosity=mu * params.viscosity, prandtl=params.prandtl * mu / k)
        with np.errstate(all="ignore"):
            airs = step(airs, state.slab, config, here, column, dt, when, order)
        n += 1
        w = np.abs(airs.w).max(axis=(0, 2))
        good = (np.isfinite(airs.entropy).all(axis=(0, 2)) & (airs.mass > 0).all(axis=(0, 2)) & (w < 100)
                & (airs.z[:-1] > airs.z[1:]).all(axis=(0, 2)) & (np.abs(airs.wind[0]).max(axis=(0, 2)) < 100))
        stay = good & (n < ends[going])
        if stay.all():
            continue
        for i, row in enumerate(going):
            if not stay[i]:
                out[row] = (None, float(w[i])) if good[i] else (float(n * dts[row]), np.nan)
        going, airs = going[stay], tree_map(lambda a: a[:, stay], airs)
    return out
