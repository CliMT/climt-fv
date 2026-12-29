"""Write ``transport.npz``: three steps of every model with tracers, for the choices of how fields are carried that the
models offered before ``climt_fv.transport.Transport``.

    python -m tests.golden.make_transport

Each case has three tracers: random 0 and 1, the complement of that, and random numbers. The file is not overwritten:
do not write it again to make a refactor pass.
"""

import functools
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np

from climt_fv import benard, dycore
from climt_fv.dycore import sphere as hydrostatic
from climt_fv.planet import Planet
from climt_fv.shallow_water import SWParams
from climt_fv.shallow_water import max_stable_dt as sw_max_stable_dt
from climt_fv.shallow_water import sphere as shallow
from climt_fv.shallow_water import step as sw_step
from tests import dycore_sphere_helpers, sphere_helpers
from tests.benard_helpers import random_state
from tests.dycore_helpers import rough_state
from tests.sw_tracer_helpers import rough

FILE = Path(__file__).resolve().parent / "transport.npz"
STEPS = 3


def _with_tracers(state, air, options):
    """Tracers of 0 and 1, the complement, and random numbers. "colella_sekora" gets three of random numbers instead,
    many of them near 0: where neighbours are equal, rounding tips a switch in it, and not the same on every machine."""
    rng = np.random.default_rng(5)
    if options.get("tracer_limiter") == "colella_sekora":
        return state._replace(tracers=rng.random((3, *air.shape))**4 * air)
    sharp = (rng.random(air.shape) > .6) * 1.
    return state._replace(tracers=np.stack([sharp, 1 - sharp, rng.random(air.shape)]) * air)


def _arrays(state):
    """Every array of ``state`` but those of its ledger, by name."""
    out = {}
    for name, value in state._asdict().items():
        if name == "ledger":
            continue
        parts = {f"{name}{n}": part for n, part in enumerate(value)} if isinstance(value, tuple) else {name: value}
        out.update({key: np.asarray(part, dtype=np.float64) for key, part in parts.items()})
    return out


def _box(dt, **options):
    config, planet = dycore.DycoreConfig((6, 4, 6), 2e3, **options), Planet.earth()
    state, column = rough_state(config, planet, 2, hills=200.)
    state = _with_tracers(state, state.mass, options)
    for _ in range(STEPS):
        state = dycore.step(state, config, planet, column, dt)[0]
    return _arrays(state)


def _boussinesq(**options):
    config = benard.BoussinesqConfig((6, 4, 6), size=(1.4, .9), moist=True, **options)
    params = benard.BoussinesqParams(ra=1e6, b_lower=.5, b_upper=-.5, q_lower=1., q_upper=.2, gamma=.3, tau=.1)
    state = random_state(config)._replace(q=np.random.default_rng(3).random(config.shape))
    state = _with_tracers(state, np.ones(config.shape), options)
    for _ in range(STEPS):
        state = benard.step(state, config, params, .01)
    return _arrays(state)


def _shallow_water(**options):
    p = SWParams(nx=12, ny=10, Lx=1.2e5, Ly=1.5e5, nonlinear=True, A=200., tau0=0., wind="none", **options)
    state = rough(p)
    state, dt = _with_tracers(state, state.h, options), sw_max_stable_dt(p, safety=.7)
    for _ in range(STEPS):
        state = sw_step(state, p, dt)[0]
    return _arrays(state)


def _shallow_sphere(**options):
    config, state, ground = sphere_helpers.random_state(10, 16, **options)
    state = _with_tracers(state, state.h, options)
    dt = shallow.max_stable_dt(state, replace(config, scalar_scheme="upwind3"), sphere_helpers.PLANET)
    for _ in range(STEPS):
        state = shallow.step(state, config, sphere_helpers.PLANET, dt, ground)[0]
    return _arrays(state)


def _hydrostatic_sphere(**options):
    planet = dycore_sphere_helpers.PLANET
    config, state, column = dycore_sphere_helpers.random_state(5, 8, 12, water=2, **options)
    state = _with_tracers(state, state.mass, options)
    dt = hydrostatic.max_stable_dt(state, replace(config, scalar_scheme="upwind3"), planet, column)
    for _ in range(STEPS):
        state = hydrostatic.step(state, config, planet, column, dt)[0]
    return _arrays(state)


#: name -> function without arguments that gives the arrays of the state after three steps
CASES = {
    "box": functools.partial(_box, 1.),
    "box_unlimited_positive": functools.partial(_box, 1., limiter=None, tracer_limiter=None, tracer_positive=True),
    "box_monotone_positive": functools.partial(_box, 1., limiter="monotone", tracer_positive=True),
    "box_schemes": functools.partial(_box, 1., scalar_scheme="upwind5", momentum_scheme="centred2",
                                     limiter=("monotone", "colella_sekora"), tracer_limiter="colella_sekora"),
    "box_hydrostatic": functools.partial(_box, 1., hydrostatic=True, limiter=("monotone", None)),
    "box_hexagons": functools.partial(_box, 1., lattice="hexagons"),
    "box_sub_steps": functools.partial(_box, 4., n_acoustic=4),
    "box_sub_steps_positive": functools.partial(_box, 4., n_acoustic=4, limiter=None, tracer_positive=True),
    "boussinesq": _boussinesq,
    "boussinesq_monotone_positive": functools.partial(_boussinesq, limiter="monotone", tracer_positive=True),
    "boussinesq_positive": functools.partial(_boussinesq, limiter="positive", tracer_limiter="positive"),
    "boussinesq_schemes": functools.partial(_boussinesq, scalar_scheme="upwind5", momentum_scheme="centred2",
                                            extrapolate=("b", "q", "winds"), tracer_limiter=None),
    "shallow_water": _shallow_water,
    "shallow_water_positive": functools.partial(_shallow_water, scalar_scheme="centred4", tracer_limiter=None,
                                                tracer_positive=True),
    "shallow_sphere": _shallow_sphere,
    "shallow_sphere_positive": functools.partial(_shallow_sphere, scalar_scheme="upwind5",
                                                 tracer_limiter="colella_sekora", tracer_positive=True),
    **{f"sphere_{polar}{name}": functools.partial(_hydrostatic_sphere, polar_filter=polar, **options)
       for polar in hydrostatic.POLAR_FILTERS
       for name, options in {
           "": {},
           "_unlimited": dict(limiter=None, tracer_limiter=None, scalar_scheme="upwind5"),
           "_smooth_positive": dict(limiter="colella_sekora", tracer_limiter="colella_sekora", tracer_positive=True),
       }.items()},
}


def outputs():
    return {f"{case}.{name}": value for case, make in CASES.items() for name, value in make().items()}


if __name__ == "__main__":
    if FILE.exists():
        raise SystemExit(f"{FILE} exists and is not written again")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    np.savez_compressed(FILE, commit=commit, **outputs())
