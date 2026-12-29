from typing import Any, NamedTuple
import numpy as np
from dataclasses import dataclass
from climt_fv import dycore, grey as gr
from climt_fv.dycore import namespace, moist

@dataclass(frozen=True)
class Config:
    levels: int = 480

class Params(NamedTuple):
    planet: Any; grey: Any; e_ref: Any; dry_mass: Any; humidity: Any; p_top: Any; rounding: Any

class Profile(NamedTuple):
    p: Any; T: Any; q: Any

def _held(x, xp):
    if xp is np: return x
    import jax
    return jax.lax.stop_gradient(x)

def _climb(log_T, log_p, slope):
    """log T at log_p (level 0 at the ground here), by the midpoint rule"""
    xp = namespace(log_T, log_p)
    def up(y, pair):
        a, b = pair; h = b - a
        y = y + h * slope(y + h / 2 * slope(y, a), a + h / 2)
        return y, y
    if xp is np:
        out = [log_T]
        for pair in zip(log_p[:-1], log_p[1:]): out.append(up(out[-1], pair)[0])
        return np.stack(out)
    from jax import lax
    _, rest = lax.scan(up, log_T, (log_p[:-1], log_p[1:]))
    return xp.concatenate([log_T[None], rest])

def _air(t_ground, log_dry, params, config):
    planet = params.planet
    xp = namespace(t_ground, log_dry, *planet, *params.grey, params.e_ref, params.dry_mass, params.humidity, params.p_top, params.rounding)
    p_s = xp.exp(log_dry) + moist.saturation_pressure(t_ground, params.e_ref, planet)
    s = xp.linspace(0., 1., config.levels).reshape((-1,) + (1,) * xp.ndim(p_s))
    log_p = xp.log(p_s) + s * (xp.log(params.p_top) - xp.log(p_s))
    log_T = _climb(xp.log(t_ground) + 0 * p_s, log_p, lambda y, l: moist.pseudoadiabat(xp.exp(y), xp.exp(l), params.e_ref, planet))
    p, adiabat = xp.exp(log_p)[::-1], xp.exp(log_T)[::-1]
    humidity = xp.asarray(params.humidity) + 0 * s[:, *([0] * xp.ndim(p_s))]
    humidity = humidity.reshape(s.shape)
    def with_T(T):
        x = humidity * xp.minimum(moist.saturation_pressure(T, params.e_ref, planet) / p, 1.)
        q = moist.vapour_share(x, 1., planet)
        q = xp.minimum.accumulate(q[::-1], axis=0)[::-1]
        return Profile(p, T, q)
    air = with_T(adiabat)
    out = gr.outgoing(air.T, air.q, p, params.grey, planet.g0)
    for _ in range(3):
        skin = (out / 2 / params.grey.stefan_boltzmann)**.25
        air = with_T(skin + params.rounding * xp.logaddexp(0., (adiabat - skin) / params.rounding))
        out = gr.outgoing(air.T, air.q, p, params.grey, planet.g0)
    dry = ((.5 * (2 - air.q[1:] - air.q[:-1]) * (p[1:] - p[:-1])).sum(axis=0) + (1 - air.q[0]) * p[0]) / planet.g0
    return air, out, dry

NEWTON, H = 10, 1e-4
def _solved(t_ground, params, config):
    xp = namespace(t_ground, *params.planet, *params.grey, params.e_ref, params.dry_mass, params.humidity, params.p_top, params.rounding)
    t_ground = xp.asarray(t_ground, dtype=float)
    def excess(x): return xp.log(_air(t_ground, x, params, config)[2] / params.dry_mass)
    def both(x):
        lo, mid, hi = excess(xp.stack([x - H, x, x + H]))
        return mid, (hi - lo) / (2 * H)
    x = xp.log(params.dry_mass * params.planet.g0) + 0 * t_ground
    hist = []
    for _ in range(NEWTON):
        f, s = both(x); x = _held(x - xp.clip(f / s, -1., 1.), xp); s = _held(s, xp)
        hist.append(f)
    return x - excess(x) / s, hist

def profile(t_ground, params, config=Config()):
    x, _ = _solved(t_ground, params, config); return _air(namespace(x).asarray(t_ground, dtype=float), x, params, config)[0]
def olr(t_ground, params, config=Config()):
    x, _ = _solved(t_ground, params, config); return _air(namespace(x).asarray(t_ground, dtype=float), x, params, config)[1]
