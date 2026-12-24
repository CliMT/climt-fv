"""The pressure projection of the Boussinesq box: no divergence left, and no work done on a divergence-free wind."""

import numpy as np
import pytest

from climt_fv.benard import BoussinesqConfig, divergence, project
from tests.benard_helpers import random_wind


@pytest.mark.parametrize("shape", ((8, 6, 10), (8, 1, 9), (5, 7, 1), (1, 6, 10)))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_projection_leaves_no_divergence(shape, hydrostatic):
    config = BoussinesqConfig(shape, size=(2., 1.5), hydrostatic=hydrostatic)
    u, v, w = random_wind(shape)                       # standard normal; w is 0 on the plates
    out = project(u, v, w, config)
    assert [a.shape for a in out] == [u.shape, v.shape, w.shape]
    assert np.max(abs(divergence(*out, config))) < 1e-12
    assert np.all(out[2][[0, -1]] == 0)
    if hydrostatic:                                    # one pressure per column
        for removed in (u - out[0], v - out[1]):
            np.testing.assert_allclose(removed, np.broadcast_to(removed[:1], removed.shape), atol=1e-13)
    for a, b in zip(project(*out, config), out):       # nothing left to remove
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("shape", ((8, 6, 10), (1, 6, 10)))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_projection_takes_leading_batch_axes(shape, hydrostatic):
    config = BoussinesqConfig(shape, size=(2., 1.5), hydrostatic=hydrostatic)
    winds = [random_wind(shape, seed) for seed in range(3)]
    got = project(*(np.stack(a) for a in zip(*winds)), config)
    for member, wind in enumerate(winds):
        for a, b in zip(got, project(*wind, config)):
            np.testing.assert_allclose(a[member], b, rtol=0, atol=1e-13)


def test_pressure_does_no_work():
    config = BoussinesqConfig((8, 6, 10))
    wind, target = random_wind(config.shape), project(*random_wind(config.shape, seed=1), config)
    removed = [a - b for a, b in zip(wind, project(*wind, config))]
    work = sum(np.sum(r * t) for r, t in zip(removed, target))
    assert abs(work) < 1e-12 * sum(np.sum(abs(r * t)) for r, t in zip(removed, target))


def test_config_is_hashable_and_holds_tuples():
    config = BoussinesqConfig([8, 6, 10], size=[2., 1.5], slip=[True, False])
    assert (config.shape, config.size, config.slip) == ((8, 6, 10), (2., 1.5), (True, False))
    assert hash(config) == hash(BoussinesqConfig((8, 6, 10), size=(2., 1.5), slip=(True, False)))
    assert config.spacing == (1 / 8, 1.5 / 6, 2. / 10)


@pytest.mark.parametrize("field, value", (("shape", (8, 6)), ("shape", (8, 0, 4)), ("shape", (8, 6.5, 4)),
                                          ("size", (1., 0.)), ("size", (1.,)), ("scalar_scheme", "upwind2"),
                                          ("momentum_scheme", "spectral"), ("limiter", "tvd"), ("lower", "wall"),
                                          ("slip", (True,)), ("shape", 8), ("shape", "abc"), ("size", 2.),
                                          ("size", ("a", 1.)), ("size", None), ("slip", True), ("slip", ("free", 0)),
                                          ("hydrostatic", "no"), ("hydrostatic", None), ("moist", 1)))
def test_config_names_the_bad_field(field, value):
    with pytest.raises(ValueError, match=field):
        BoussinesqConfig(**{"shape": (8, 6, 10), field: value})


@pytest.mark.parametrize("field", ("scalar_scheme", "momentum_scheme"))
def test_config_rejects_the_scheme_that_needs_eps(field):
    with pytest.raises(ValueError, match=f"{field}.*weno5js.*eps"):
        BoussinesqConfig((8, 6, 10), **{field: "weno5js"})


@pytest.mark.jax
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_projection_under_jit_agrees_with_numpy(hydrostatic):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    config = BoussinesqConfig((8, 6, 9), size=(2., 1.5), hydrostatic=hydrostatic)
    wind = random_wind(config.shape)
    got = jax.jit(project, static_argnums=3)(*map(jax.numpy.asarray, wind), config)
    for a, b in zip(got, project(*wind, config)):
        assert a.dtype == np.float64
        np.testing.assert_allclose(np.asarray(a), b, rtol=0, atol=1e-12 * np.abs(b).max())
