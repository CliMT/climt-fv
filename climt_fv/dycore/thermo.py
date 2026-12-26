"""Thermodynamics of dry air, vapour and condensate (equation set, section 4).

Dry air and vapour are ideal gases with constant heat capacities; the condensate has a heat capacity, no volume and
no gas constant, and is part of the mass. ``mass`` is the mass of everything per layer and unit area (kg/m2), and
``water`` the masses of water in it: ``()`` dry, ``(vapour,)`` or ``(vapour, *condensates)``. All condensates are the
same liquid, so only their sum counts here. ``planet`` is a :class:`climt_fv.planet.Planet`.

The energy variable is sigma = cp ln(T/t_ref) - R ln(p/p_ref), J/kg/K: the entropy without the mixing terms and
the constants.
"""

from typing import NamedTuple

from climt_fv._xp import namespace


class PressureSlopes(NamedTuple):
    """Partial derivatives of the p of ``pressure_temperature`` with each of its arguments, the others held fixed."""

    mass: object    # Pa per kg/m2
    entropy: object     # Pa per J/K/m2
    water: tuple    # one per water, Pa per kg/m2
    depth: object   # with the thickness, Pa/m


def per_water(vapour, condensate, water):
    """One value for each of the masses ``water``: ``vapour`` for the first and ``condensate`` for all others."""
    return tuple(condensate if n else vapour for n in range(len(water)))


def _more_than_dry(water, planet):
    """(R, cp), J/kg/K: what each of ``water`` has more than the dry air it replaces, one tuple each."""
    return (per_water(planet.r_vap - planet.r_dry, -planet.r_dry, water),
            per_water(planet.cp_vap - planet.cp_dry, planet.cp_cond - planet.cp_dry, water))


def mixture(mass, water, planet):
    """(R, cp) of the layers, J/kg/K."""
    q = water[0] / mass if water else 0 * mass
    r_c = sum((w / mass for w in water[1:]), 0 * mass)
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


def pressure_slopes(mass, entropy, water, depth, p, planet):
    """The :class:`PressureSlopes` of the layers, ``p`` being their ``pressure_temperature`` at these arguments.

    With cv = cp - R, cv ln(p/p_ref) = entropy/mass + cp ln(R t_ref mass/(p_ref depth)). Water changes R and cp of
    the mixture as well as entropy/mass at given entropy, hence the terms with ln(p/p_ref) of the slopes with mass
    and water.
    """
    xp = namespace(mass, entropy, depth, p, *water, *planet)
    R, cp = mixture(mass, water, planet)
    cv = cp - R
    volume = xp.log(R * planet.t_ref * mass / (planet.p_ref * depth))
    R_more, cp_more = _more_than_dry(water, planet)
    # cv times the change of ln p with the mass fraction of each water
    each = [c * volume + cp * r / R - xp.log(p / planet.p_ref) * (c - r) for r, c in zip(R_more, cp_more, strict=True)]
    per_entropy = p / cv / mass
    # more mass at fixed waters lowers their mass fractions
    lowered = sum(e * w / mass for e, w in zip(each, water, strict=True))
    by_mass = per_entropy * (cp - entropy / mass - lowered)
    by_water = tuple(per_entropy * e for e in each)
    return PressureSlopes(by_mass, per_entropy, by_water, -p * cp / cv / depth)


def balanced_temperature(mass, entropy, water, p, planet):
    """T (K) from the entropy mass * sigma (J/K/m2) at pressure p (Pa); needs no thickness."""
    xp = namespace(mass, entropy, p, *water, *planet)
    R, cp = mixture(mass, water, planet)
    return planet.t_ref * xp.exp((entropy / mass + R * xp.log(p / planet.p_ref)) / cp)


def latent_heat(T, planet):
    """Latent heat of condensation at T, J/kg: it varies as the heat capacities require."""
    return planet.latent_ref + (planet.cp_vap - planet.cp_cond) * (T - planet.t_ref)


def temperature_after(amount, mass, water, T, fixed_pressure, planet, *, slope=False):
    """The temperature (K) of the layers, now at ``T``, once ``amount`` (kg/m2) of their vapour has become condensate;
    with ``slope`` also its derivative by ``amount``. Below 0 ``amount`` is condensate that evaporates. Its size is not
    checked: more than the vapour leaves negative vapour.

    The layers keep their enthalpy and pressure if ``fixed_pressure``, else their internal energy and volume. Condensate
    has the enthalpy cp_cond T less a constant, the latent heat continued to 0 K, so no iteration is needed.
    """
    R, cp = mixture(mass, water, planet)
    capacity, of_vapour = mass * cp, planet.cp_vap
    if not fixed_pressure:
        capacity, of_vapour = capacity - mass * R, of_vapour - planet.r_vap
    latent = latent_heat(0., planet)
    change = planet.cp_cond - of_vapour
    warm = T + amount * (latent - change * T) / (capacity + change * amount)
    if not slope:
        return warm
    return warm, (latent - change * warm) / (capacity + change * amount)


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
