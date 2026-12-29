"""The emission to space of a column of grey gas whose structure is prescribed.

From the ground up the temperature follows the saturated pseudoadiabat, and is never lower than the skin of a grey
gas, (OLR / 2 sigma)^(1/4). The vapour is ``humidity`` times saturation, and above the cold trap it keeps the share it
has there. The pressure at the ground is the one with which the column holds the given mass of dry air.

**Not every column exists in this description.** On a saturated pseudoadiabat p is at least e_s, so at humidity h at
least 1 - h of the molecules are dry air. Dry, warm columns with little dry air would need p below e_s: nature allows
that, a saturated pseudoadiabat does not. The results are NaN there.

Arrays are (level, ...), level 0 at the top. NumPy or JAX.
"""

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from climt_fv import dycore, grey
from climt_fv._xp import namespace, tree_map

_NEWTON_STEPS = 6
_STRATOSPHERE_PASSES = 3
_STEP = 1e-4            # of ln p_d, for the slope of Newton's method
_DRY_AIR = 1e-6         # the largest relative error of the dry air in a result


@dataclass(frozen=True)
class Config:
    """``levels``: evenly spaced in ln p between the ground and ``Params.p_top``, both included."""

    levels: int = 480

    def __post_init__(self):
        if self.levels < 2:
            raise ValueError(f"levels must be at least 2, got {self.levels}")


class Params(NamedTuple):
    """The column's constants. Traced under JAX."""

    planet: Any         # climt_fv.planet.Planet
    grey: Any           # climt_fv.grey.Grey
    e_ref: Any          # saturation pressure at planet.t_ref, Pa
    dry_mass: Any       # dry air, kg/m2, above 0
    humidity: Any       # vapour pressure over that of saturation, in (0, 1]: a number, or one per level from the top
    p_top: Any          # pressure of the top level, Pa; with 1 the emission is within .05 W/m2 of that with .001
    rounding: Any       # K over which the tropopause is rounded; a sharp one makes gradients useless


class Profile(NamedTuple):
    """The air at the levels, (level, ...)."""

    p: Any              # Pa
    T: Any              # K
    q: Any              # mass share of vapour


def profile(t_ground, params, config=Config()):
    """The :class:`Profile` over a ground at ``t_ground`` (K), a number or an array of any shape.

    It holds ``params.dry_mass`` to 1e-6 of it, and is NaN where no such column exists (see the module) or none was
    found, as with less than about 1e-3 kg/m2 over hot ground. NumPy input is checked, JAX input only for its shape."""
    return _column(t_ground, params, config)[0]


def olr(t_ground, params, config=Config()):
    """The emission to space (W/m2) of the column of :func:`profile`, in the shape of ``t_ground``."""
    return _column(t_ground, params, config)[1]


def _namespace(*values):
    leaves = []
    tree_map(leaves.append, values)
    return namespace(*leaves)


def _check(t_ground, params, config, xp):
    if np.shape(params.humidity) not in ((), (config.levels,)):
        raise ValueError(f"humidity must be one number or one per level: got the shape {np.shape(params.humidity)} for "
                         f"{config.levels} levels")
    if xp is not np:
        return
    if not params.dry_mass > 0:
        raise ValueError(f"dry_mass must be above 0 kg/m2, got {params.dry_mass}. For steam take a small one, such as "
                         "1e-3 kg/m2")
    if not (np.all(np.greater(params.humidity, 0)) and np.all(np.less_equal(params.humidity, 1))):
        raise ValueError(f"humidity must be above 0 and at most 1, got values from {np.min(params.humidity)} to "
                         f"{np.max(params.humidity)}")
    if not params.p_top > 0:
        raise ValueError(f"p_top must be above 0 Pa, got {params.p_top}")
    # Without the weight of the vapour above the ground, which is less than e_s unless the air is nearly all steam.
    ground = np.min(params.dry_mass * params.planet.g0
                    + dycore.moist.saturation_pressure(t_ground, params.e_ref, params.planet), initial=np.inf)
    if ground <= params.p_top:
        raise ValueError(f"the air is too thin: its pressure at the ground is about {ground:.4g} Pa, not above "
                         f"p_top = {params.p_top:.4g} Pa. Lower p_top")


def _column(t_ground, params, config):
    """(profile, emission) with the dry air of ``params``, NaN where that fails."""
    xp = _namespace(t_ground, params)
    t_ground = xp.asarray(t_ground, dtype=float)
    _check(t_ground, params, config, xp)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):     # where no column exists
        air, emission, dry = _air(t_ground, _dry_pressure(t_ground, params, config, xp), params, config, xp)
        exists = (abs(dry / params.dry_mass - 1) < _DRY_AIR) & (air.p[-1] > params.p_top) & xp.isfinite(emission)
    return tree_map(lambda x: xp.where(exists, x, np.nan), (air, emission))


def _dry_pressure(t_ground, params, config, xp):
    """ln of the pressure (Pa) that, with saturation at the ground, gives a column with ``params.dry_mass``.

    Newton's method. JAX differentiates only its last step, taken from a solution and a slope that are held: that is the
    exact first derivative of the solution, without one through the iterations."""
    def excess(x):
        return xp.log(_air(t_ground, x, params, config, xp)[2] / params.dry_mass)

    def held(value):
        if xp is np:
            return value
        from jax import lax
        return lax.stop_gradient(value)

    x = held(xp.log(params.dry_mass * params.planet.g0) + 0 * t_ground)
    for _ in range(_NEWTON_STEPS):
        below, here, above = held(excess(xp.stack([x - _STEP, x, x + _STEP])))
        slope = (above - below) / (2 * _STEP)
        x = x - xp.clip(here / slope, -1., 1.)
    return x - excess(x) / slope


def _air(t_ground, log_dry, params, config, xp):
    """(profile, emission, dry air in kg/m2) for the dry pressure exp(``log_dry``) at the ground."""
    planet, sigma = params.planet, params.grey.stefan_boltzmann
    p_ground = xp.exp(log_dry) + dycore.moist.saturation_pressure(t_ground, params.e_ref, planet)
    ones = (1,) * p_ground.ndim
    way = xp.linspace(0., 1., config.levels).reshape(-1, *ones)
    log_p = xp.log(p_ground) + way * (xp.log(params.p_top) - xp.log(p_ground))      # from the ground up
    log_T = _climb(xp.log(t_ground) + 0 * p_ground, log_p, params, xp)
    p, adiabat = xp.exp(log_p)[::-1], xp.exp(log_T)[::-1]
    humidity = (params.humidity * xp.ones(config.levels)).reshape(-1, *ones)

    def with_temperature(T):
        x = humidity * xp.minimum(dycore.moist.saturation_pressure(T, params.e_ref, planet) / p, 1.)
        q = dycore.moist.vapour_share(x, planet)
        q = xp.minimum.accumulate(q[::-1], axis=0)[::-1]        # the smallest on the way up: the cold trap
        return Profile(p, T, q), grey.outgoing(T, q, p, params.grey, planet.g0)

    air, emission = with_temperature(adiabat)
    for _ in range(_STRATOSPHERE_PASSES):
        skin = (emission / (2 * sigma))**.25
        air, emission = with_temperature(skin + params.rounding * xp.logaddexp(0., (adiabat - skin) / params.rounding))
    dry = ((1 - .5 * (air.q[1:] + air.q[:-1])) * (p[1:] - p[:-1])).sum(axis=0) + (1 - air.q[0]) * p[0]
    return air, emission, dry / planet.g0


def _climb(log_T, log_p, params, xp):
    """ln T at the levels ``log_p``, from ``log_T`` at the first along the pseudoadiabat, by the midpoint rule."""
    def slope(log_T, log_p):
        return dycore.moist.pseudoadiabat(xp.exp(log_T), xp.exp(log_p), params.e_ref, params.planet)

    def up(log_T, pair):
        here, there = pair
        step = there - here
        log_T = log_T + step * slope(log_T + .5 * step * slope(log_T, here), here + .5 * step)
        return log_T, log_T

    if xp is np:
        levels = [log_T]
        for pair in zip(log_p[:-1], log_p[1:]):
            levels.append(up(levels[-1], pair)[0])
        return np.stack(levels)
    from jax import lax
    _, above = lax.scan(up, log_T, (log_p[:-1], log_p[1:]))
    return xp.concatenate([log_T[None], above])
