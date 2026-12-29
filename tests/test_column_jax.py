"""The column under JAX: parity with NumPy, and gradients of the emission and of the runaway threshold.

Gradients are compared with changes of 1 and 10 % as well as with tiny ones. With a sharp tropopause the gradient by the
dry air agreed with tiny changes to nine digits and was wrong by a factor of 3 for real ones: the tropopause jumped from
level to level. ``Params.rounding`` cures that, and only the large changes show it."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv._xp import JaxPrecisionError  # noqa: E402
from climt_fv.column import Config, cases, olr, threshold, threshold_gradient  # noqa: E402
from climt_fv.column.model import _olr_and_gradient  # noqa: E402

CONFIG, PARAMS = cases.ding_pierrehumbert(levels=240)
PARAMS = PARAMS._replace(humidity=np.ones(240))


def scaled(params, name, factor):
    """``params`` with one of them times ``factor``."""
    for part in ("planet", "grey"):
        inner = getattr(params, part)
        if name in inner._fields:
            return params._replace(**{part: inner._replace(**{name: getattr(inner, name) * factor})})
    return params._replace(**{name: getattr(params, name) * factor})


def on_jax(params):
    return jax.tree.map(lambda x: jax.numpy.asarray(x, dtype=float), params)


def value(params, name):
    return next(getattr(part, name) for part in (params, params.planet, params.grey) if name in part._fields)


@pytest.mark.parametrize("t_ground", [280., 320., 400.])
def test_olr_is_numpys(t_ground):
    emission, _ = _olr_and_gradient(CONFIG)(on_jax(PARAMS), t_ground)
    assert float(emission) == pytest.approx(float(olr(t_ground, PARAMS, CONFIG)), rel=1e-12)


def test_nan_where_no_column_exists():
    thin = PARAMS._replace(dry_mass=62.1, humidity=np.full(240, .6))
    emission, _ = _olr_and_gradient(CONFIG)(on_jax(thin), 300.)
    assert np.isnan(emission)


@pytest.mark.parametrize("name", ["dry_mass", "kappa_vap", "tau_background", "g0", "e_ref", "humidity"])
def test_gradient_against_real_changes(name):
    given = PARAMS if name != "humidity" else PARAMS._replace(humidity=np.full(240, .9))
    _, gradient = _olr_and_gradient(CONFIG)(on_jax(given), 320.)
    slope = float(np.sum(value(gradient, name) * value(given, name)))       # W/m2 per unit of ln(parameter)
    changes = {size: float(olr(320., scaled(given, name, 1 + size), CONFIG)
                           - olr(320., scaled(given, name, 1 - size), CONFIG)) / (2 * size) for size in (1e-4, .01, .1)}
    print(f"{name}: gradient {slope:.4f}, changes {changes}")
    assert slope == pytest.approx(changes[1e-4], rel=1e-4)
    assert slope == pytest.approx(changes[.01], rel=.1)
    assert slope == pytest.approx(changes[.1], rel=.1)


def test_gradient_close_to_the_last_column():
    """At 301.5 K, .7 K below the last column with this dry air, where the slope of Newton's method changes fast."""
    given = PARAMS._replace(dry_mass=62.1, humidity=np.full(240, .9))
    _, gradient = _olr_and_gradient(CONFIG)(on_jax(given), 301.5)
    change = float(olr(301.5, scaled(given, "dry_mass", 1 + 1e-4), CONFIG)
                   - olr(301.5, scaled(given, "dry_mass", 1 - 1e-4), CONFIG)) / 2e-4
    assert float(gradient.dry_mass) * 62.1 == pytest.approx(change, rel=1e-3)


def test_threshold_gradient():
    top, gradient = threshold_gradient(PARAMS._replace(humidity=1.), CONFIG)
    assert top == threshold(PARAMS, CONFIG)
    assert gradient.humidity.shape == (240,)
    change = (threshold(scaled(PARAMS, "dry_mass", 1.05), CONFIG).olr
              - threshold(scaled(PARAMS, "dry_mass", .95), CONFIG).olr) / .1
    assert float(gradient.dry_mass) * PARAMS.dry_mass == pytest.approx(change, rel=.1)


def test_threshold_gradient_refuses_humidity_of_another_length():
    with pytest.raises(ValueError, match="240.*60 levels"):
        threshold_gradient(PARAMS, Config(60))


def test_needs_64_bits():
    jax.config.update("jax_enable_x64", False)
    try:
        with pytest.raises(JaxPrecisionError):
            olr(jax.numpy.asarray(300.), PARAMS, Config(240))
        with pytest.raises(JaxPrecisionError):
            threshold_gradient(PARAMS, CONFIG)
    finally:
        jax.config.update("jax_enable_x64", True)
