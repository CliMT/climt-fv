"""Prototype: condensation of cloud, and its evaporation, straight to saturation after a step of the dycore.

Each layer holds vapour, cloud and perhaps rain. Its vapour condenses, or its cloud evaporates, until the air is
saturated or the cloud is gone. Nothing is held over a step, so nothing lags. Mass, water and wind stay, and

- without hydrostatic balance the heights stay, so each layer keeps its volume and its internal energy;
- with it the pressure stays, so each layer keeps its enthalpy, and the heights are balanced again afterwards.

Liquid water has the enthalpy cp_cond T - latent, latent being what the latent heat would be at 0 K, and no volume. So
for a given amount condensed the temperature is explicit, and only that amount has to be sought."""

from climt_fv import dycore
from climt_fv.benard.physics import saturation_pressure
from climt_fv.dycore import namespace, thermo

ITERATIONS = 5


def condensed(mass, water, depth, p, T, hydrostatic, params, iterations=ITERATIONS):
    """(kg/m2 that condense in each layer, the temperature after it); negative is cloud that evaporates. ``water`` is
    (vapour, cloud) or (vapour, cloud, rain)."""
    planet = params.planet
    xp = namespace(mass, *water, depth, p, T, *planet, params.e_ref)
    vapour, cloud = water[:2]
    liquid = sum(water[1:])
    dry = mass - vapour - liquid
    latent = planet.latent_ref - (planet.cp_vap - planet.cp_cond) * planet.t_ref
    less = 0. if hydrostatic else 1.                        # enthalpy or internal energy
    c_dry, c_vap = planet.cp_dry - less * planet.r_dry, planet.cp_vap - less * planet.r_vap
    capacity = dry * c_dry + vapour * c_vap + liquid * planet.cp_cond
    change = planet.cp_cond - c_vap                         # of the capacity per kg condensed

    def temperature(x):
        return (capacity * T + latent * x) / (capacity + change * x)

    def excess(x):
        """(vapour pressure less saturation pressure, times what makes it simplest; its derivative by x)

        It falls with x and is concave, because the saturation pressure is convex in T. So Newton's method lands beyond
        the solution after one step, whatever it starts from, and then comes down to it without passing it again."""
        warm, left = temperature(x), vapour - x
        slope_T = (latent - change * warm) / (capacity + change * x)
        e_s = saturation_pressure(warm, "full", params)
        slope_e = e_s * thermo.latent_heat(warm, planet) / (planet.r_vap * warm**2) * slope_T
        if hydrostatic:                                     # times R of the gas in the layer
            return (left * planet.r_vap * (p - e_s) - e_s * dry * planet.r_dry,
                    -planet.r_vap * (p - e_s) - slope_e * (left * planet.r_vap + dry * planet.r_dry))
        return (left * planet.r_vap * warm / depth - e_s,
                (left * slope_T - warm) * planet.r_vap / depth - slope_e)

    least = -xp.maximum(cloud, 0.)                          # cloud below zero counts as none
    most = xp.maximum(vapour, least)
    x = xp.zeros_like(vapour)
    for _ in range(iterations):
        f, slope = excess(x)
        x = xp.clip(x - f / slope, least, most)
    return x, temperature(x)


def adjust(air, config, params, column, iterations=ITERATIONS):
    """``air`` after its cloud and vapour have come to saturation; ``config`` is a ``DycoreConfig``."""
    planet = params.planet
    xp = namespace(air.mass, air.entropy, *air.water, air.z)
    water = (air.water[0], sum(air.water[1:]))
    depth = air.z[:-1] - air.z[1:]
    p, T = thermo.pressure_temperature(air.mass, air.entropy, water, depth, planet)
    x, T = condensed(air.mass, air.water, depth, p, T, config.hydrostatic, params, iterations)
    new = (air.water[0] - x, air.water[1] + x, *air.water[2:])
    both = (new[0], sum(new[1:]))
    if not config.hydrostatic:
        p = thermo.mixture(air.mass, both, planet)[0] * air.mass * T / depth
    entropy = xp.where(x == 0, air.entropy, air.mass * thermo.sigma(T, p, air.mass, both, planet))
    air = air._replace(entropy=entropy, water=new)
    if config.hydrostatic:
        air = air._replace(z=dycore.balanced_heights(air.mass, entropy, both, air.z[-1], planet, column))
    return air, x
