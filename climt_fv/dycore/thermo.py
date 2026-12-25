"""Thermodynamics of dry air, vapour and condensate (equation set, section 4).

Dry air and vapour are ideal gases with constant heat capacities; the condensate has a heat capacity, no volume and
no gas constant, and is part of the mass. ``mass`` is the mass of everything per layer and unit area (kg/m2), and
``water`` the masses of water in it: ``()`` dry, ``(vapour,)`` or ``(vapour, condensate)``. ``planet`` is a
:class:`climt_fv.planet.Planet`.

The energy variable is sigma = cp ln(T/t_ref) - R ln(p/p_ref), J/kg/K: the entropy without the mixing terms and
the constants.
"""

from climt_fv._xp import namespace


def mixture(mass, water, planet):
    """(R, cp) of the layers, J/kg/K."""
    if len(water) > 2:
        raise ValueError(f"got {len(water)} waters, but water must be (), (vapour,) or (vapour, condensate)")
    q, r_c = [w / mass for w in water] + [0 * mass] * (2 - len(water))
    dry = 1 - q - r_c
    return (dry * planet.r_dry + q * planet.r_vap,
            dry * planet.cp_dry + q * planet.cp_vap + r_c * planet.cp_cond)


def sigma(T, p, mass, water, planet):
    """sigma (J/kg/K) of the layers at temperature T (K) and pressure p (Pa)."""
    xp = namespace(T, p, mass, *water, *planet)
    R, cp = mixture(mass, water, planet)
    return cp * xp.log(T / planet.t_ref) - R * xp.log(p / planet.p_ref)


def pressure_temperature(mass, entropy, water, thickness, planet):
    """(p, T) of the layers from the entropy mass * sigma (J/K/m2) and the thickness (m)."""
    xp = namespace(mass, entropy, thickness, *water, *planet)
    R, cp = mixture(mass, water, planet)
    alpha = thickness / mass
    log_p = (entropy / mass + cp * xp.log(R * planet.t_ref / (planet.p_ref * alpha))) / (cp - R)
    p = planet.p_ref * xp.exp(log_p)
    return p, p * alpha / R


def balanced_temperature(mass, entropy, water, p, planet):
    """T (K) from the entropy mass * sigma (J/K/m2) at pressure p (Pa); needs no thickness."""
    xp = namespace(mass, entropy, p, *water, *planet)
    R, cp = mixture(mass, water, planet)
    return planet.t_ref * xp.exp((entropy / mass + R * xp.log(p / planet.p_ref)) / cp)


def latent_heat(T, planet):
    """Latent heat of condensation at T, J/kg: it varies as the heat capacities require."""
    return planet.latent_ref + (planet.cp_vap - planet.cp_cond) * (T - planet.t_ref)


def enthalpies(T, planet):
    """(h_dry, h_vapour, h_condensate) at T, J/kg."""
    h_vapour = planet.cp_vap * T
    return planet.cp_dry * T, h_vapour, h_vapour - latent_heat(T, planet)


def gibbs(T, p, planet):
    """(g_dry, g_vapour, g_condensate), J/kg: g_i = h_i - T sigma_i, with p the pressure of the air."""
    xp = namespace(T, p, *planet)
    log_T = xp.log(T / planet.t_ref)
    log_p = xp.log(p / planet.p_ref)
    sigmas = (planet.cp_dry * log_T - planet.r_dry * log_p,
              planet.cp_vap * log_T - planet.r_vap * log_p,
              planet.cp_cond * log_T)
    return tuple(h - T * s for h, s in zip(enthalpies(T, planet), sigmas))
