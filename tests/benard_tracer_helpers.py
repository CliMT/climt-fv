"""A rough Boussinesq box for the promises about tracers."""

from dataclasses import replace

import numpy as np

from climt_fv.benard import BoussinesqConfig, BoussinesqParams, max_stable_dt, step
from tests.benard_helpers import random_state
from tests.tracer_promises import Model

CONFIG = BoussinesqConfig((8, 6, 10), size=(1.4, .9))
PARAMS = BoussinesqParams(ra=1e6, b_lower=.5, b_upper=-.5)
SPEED = 4.      # above the largest wind of the random state, 3.6 at the start


def model(config=CONFIG, params=PARAMS, step=step, wrap=lambda f: f, safety=.6):
    dt = max_stable_dt(config, params, speed=SPEED, safety=safety)

    def one(state, limiter, positive):
        how = replace(config.tracers, limiter=limiter, positive=positive)
        return step(state, replace(config, tracers=how), params, dt)

    # the density is constant, so amounts are concentrations
    return Model(random_state(config), lambda s: np.ones(config.shape), 1., wrap(one))
