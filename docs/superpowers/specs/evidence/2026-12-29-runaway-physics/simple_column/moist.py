"""Saturation and the saturated pseudoadiabat, for any share of vapour."""
from climt_fv._xp import namespace
from climt_fv.dycore.thermo import latent_heat


def saturation_pressure(T, e_ref, planet):
    xp = namespace(T, e_ref, *planet)
    slope = planet.cp_vap - planet.cp_cond
    return e_ref * xp.exp((planet.latent_ref - slope * planet.t_ref) / planet.r_vap * (1 / planet.t_ref - 1 / T)
                          + slope / planet.r_vap * xp.log(T / planet.t_ref))


def vapour_share(e, p, planet):
    x = e / p
    return x * planet.r_dry / (x * planet.r_dry + (1 - x) * planet.r_vap)


def pseudoadiabat(T, p, e_ref, planet):
    """d ln T / d ln p"""
    xp = namespace(T, p, e_ref, *planet)
    x = xp.minimum(saturation_pressure(T, e_ref, planet) / p, 1 - 1e-9)
    y = 1 - x
    r = x / y * planet.r_dry / planet.r_vap
    heat = latent_heat(T, planet) / T
    per = heat / planet.r_vap
    return ((planet.r_dry + r * heat) /
            (y * planet.cp_dry + y * r * planet.cp_vap + planet.r_dry * x * per - y * r * planet.r_vap * per + r * heat * per))
