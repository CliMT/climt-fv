"""The two sphere models as ``tests.tracer_promises`` needs them: rough winds, steps near the longest."""

import functools

from climt_fv.dycore import sphere as hydrostatic
from climt_fv.shallow_water import sphere as shallow
from tests import dycore_sphere_helpers, sphere_helpers
from tests.tracer_promises import Model, carried


def _model(module, state, air, config, *rest, **about):
    """``rest`` are the arguments of ``step`` between the configuration and the time step, and those after it;
    ``about`` goes to ``Model``."""
    planet, before, after = rest
    dt = float(module.max_stable_dt(state, config, planet, *before))
    area = (module.rows_of if module is hydrostatic else module._rows)(config, planet).area

    def step(state, limiter, positive):
        chosen = with_options(config, limiter, positive)
        return module.step(state, chosen, planet, *before, dt, *after)[0]

    def run(state, transports=None, steps=2):
        chosen = config if transports is None else with_options(config, transports, None)
        return module.run(state, chosen, planet, *before, dt, steps, **({"ground": after[0]} if after else {}))

    return Model(state, air, area, step, **about), run


@functools.lru_cache
def with_options(config, limiter, positive):
    import dataclasses

    return dataclasses.replace(config, tracers=carried(limiter, positive))


def hydrostatic_model(wind=30., **options):
    config, state, column = dycore_sphere_helpers.random_state(6, 8, 12, water=1, wind=wind, **options)
    filtered = int((abs(config.latitudes) > config.lat_cut).sum()) // 2 if config.polar_filter == "fluxes" else 0
    return _model(hydrostatic, state, lambda s: s.mass, config, dycore_sphere_helpers.PLANET, (column,), (),
                  tapered_ends=True, ranged_rows=slice(filtered, config.rows - filtered))


def shallow_model(wind=30., **options):
    config, state, ground = sphere_helpers.random_state(10, 16, wind=wind, **options)
    return _model(shallow, state, lambda s: s.h, config, sphere_helpers.PLANET, (), (ground,))


MODELS = {"hydrostatic": hydrostatic_model, "shallow": shallow_model,
          "hydrostatic, fluxes filtered": functools.partial(hydrostatic_model, polar_filter="fluxes")}
