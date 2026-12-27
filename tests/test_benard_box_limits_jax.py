"""JAX: values and gradients that the compressible Bénard box owes to parameters JAX traces in a NumPy state."""

import numpy as np
import pytest

from climt_fv.benard import BoussinesqConfig, BoussinesqParams, box, boussinesq, cases
from climt_fv.benard.physics import Cloud, _no_more_than_there_is
from tests import cloud_physics

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("rain", (1e-3, 1e-160, 1e-240, 1e-300, 0.))
def test_the_cut_of_two_losses_has_a_finite_gradient(rain):
    def first(rain):
        some = jax.numpy.where(rain > 0, jax.numpy.where(rain > 0, rain, 1.)**.6742, 0.)
        return _no_more_than_there_is(some, 1e-3 * rain, rain / 10.)[0]

    value, slope = jax.value_and_grad(first)(rain)
    assert np.isfinite(slope) and 0 <= value <= rain / 10.


def test_the_limit_on_the_step_follows_a_traced_fall_speed():
    def rates(vapour, cloud, rain, T, p, density, params):
        return 0 * cloud, 0 * rain, params.cloud[0] + 0 * rain

    config, params, column, state = cases.compressible_box(
        "cloudy", cells=(6, 1, 8), depth=6e3, width=8e3, cloud=Cloud(cloud_physics.condense, rates),
        cloud_params=(5e3,))
    vapour, cloud, rain = state.air.water
    state = state._replace(air=state.air._replace(water=(vapour, cloud, rain + 1e-3)))

    def limit(speed):
        return box.max_stable_dt(state, config, params._replace(cloud=(speed,)), column)

    assert jax.jit(limit)(5e3) == pytest.approx(float(limit(5e3)), rel=1e-14)
    assert jax.grad(limit)(5e3) == pytest.approx(-float(limit(5e3)) / 5e3, rel=1e-12)


@pytest.mark.parametrize("name", ("ra", "pr", "tau", "alpha", "gamma", "q_lower", "q_upper"))
def test_the_boussinesq_limit_takes_every_traced_parameter(name):
    config = BoussinesqConfig((8, 1, 8), moist=True)
    params = BoussinesqParams(1e4)._replace(tau=.05, alpha=1., gamma=1., q_lower=1.)

    def limit(value):
        return boussinesq.max_stable_dt(config, params._replace(**{name: value}))

    assert jax.jit(limit)(.7) == pytest.approx(float(limit(.7)), rel=1e-14)
