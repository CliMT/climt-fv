"""Saturated air, for any share of vapour from none to pure steam.

``planet`` is a :class:`climt_fv.planet.Planet`, and ``e_ref`` the saturation pressure (Pa) at ``planet.t_ref``.
"""

from climt_fv._xp import namespace
from climt_fv.dycore.thermo import latent_heat


def saturation_pressure(T, e_ref, planet):
    """Saturation pressure (Pa) at T (K): Clausius-Clapeyron with the latent heat of ``thermo.latent_heat``."""
    xp = namespace(T, e_ref, *planet)
    slope = planet.cp_vap - planet.cp_cond
    return e_ref * xp.exp((planet.latent_ref - slope * planet.t_ref) / planet.r_vap * (1 / planet.t_ref - 1 / T)
                          + slope / planet.r_vap * xp.log(T / planet.t_ref))


def vapour_share(x, planet):
    """Share of the vapour in the mass of the gas, from its mole fraction ``x``."""
    vapour = x * planet.r_dry
    return vapour / (vapour + (1 - x) * planet.r_vap)


def pseudoadiabat(T, p, e_ref, planet):
    """d ln T / d ln p of saturated air at T (K) and p (Pa) that rises, its condensate leaving at once.

    The entropy of what stays changes only by that of the vapour that condenses. Per kg of dry air, with r kg of vapour
    and p_d = p - e_s:

        cp_dry d ln T - r_dry d ln p_d + r (cp_vap d ln T - r_vap d ln e_s) + (L / T) dr = 0

    It goes from r_dry / cp_dry without vapour to the saturation curve, r_vap T / L, in steam. Where e_s reaches p, the
    air counts as steam.
    """
    xp = namespace(T, p, e_ref, *planet)
    x = xp.minimum(saturation_pressure(T, e_ref, planet) / p, 1 - 1e-9)     # mole fraction of vapour
    y = 1 - x
    r = x / y * planet.r_dry / planet.r_vap
    a = latent_heat(T, planet) / T
    b = a / planet.r_vap                                                    # d ln e_s / d ln T
    return (planet.r_dry + r * a) / (y * planet.cp_dry + y * r * planet.cp_vap + planet.r_dry * x * b
                                     - y * r * planet.r_vap * b + r * a * b)
