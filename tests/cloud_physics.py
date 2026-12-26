"""Cloud physics for tests: what climt will hand to the box (CliMT/climt#257), for water on Earth.

``condense`` is the prototype of docs/superpowers/specs/evidence/2026-12-26-cloud-water/cloud.py, on its way to climt;
the rain that sweeps up cloud is the fit of its drops.py.
"""

from typing import Any, NamedTuple

from climt_fv.benard import earth_rain
from climt_fv.benard.physics import Cloud
from climt_fv.dycore import Planet, namespace, thermo

ITERATIONS = 7
# Share of the cloud that rain sweeps up, 1/s: SWEEP content^SWEEP_CONTENT density^SWEEP_DENSITY; within 8 %.
SWEEP = 4.0
SWEEP_CONTENT = .96
SWEEP_DENSITY = -.36


class CloudParams(NamedTuple):
    """The parameters of the functions here."""

    planet: Planet
    e_ref: Any              # saturation pressure at planet.t_ref, Pa
    merging: Any = 1e-3     # rate at which cloud above ``threshold`` turns into rain by itself, 1/s
    threshold: Any = 1e-3   # kg of cloud per kg of air


def saturation_pressure(T, params):
    """Saturation pressure (Pa): Clausius-Clapeyron with the latent heat of the dycore."""
    planet = params.planet
    xp = namespace(T, params.e_ref, *planet)
    slope = planet.cp_vap - planet.cp_cond
    return params.e_ref * xp.exp((planet.latent_ref - slope * planet.t_ref) / planet.r_vap * (1 / planet.t_ref - 1 / T)
                                 + slope / planet.r_vap * xp.log(T / planet.t_ref))


def condense(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params):
    """The vapour (kg/m2) that must condense in each layer until it is saturated; below 0 cloud that evaporates, until
    the air is saturated or the cloud is gone. Cloud below zero counts as none.

    The layer keeps its pressure and enthalpy if ``hydrostatic``, else its volume and internal energy. ``mass`` is that
    of everything, kg/m2, as are the waters.
    """
    planet = params.planet
    xp = namespace(mass, vapour, cloud, rain, T, p, depth, params.e_ref, *planet)
    water = vapour, cloud, rain
    dry = mass - vapour - cloud - rain

    def excess(x):
        """(vapour pressure less saturation pressure, times what makes it simplest; its derivative by x)

        It falls with x and is concave. So Newton's method lands beyond the solution after one step, and then comes
        down to it without passing it again."""
        warm, by_x = thermo.temperature_after(x, mass, water, T, hydrostatic, planet, slope=True)
        left = vapour - x
        e_s = saturation_pressure(warm, params)
        slope_e = e_s * thermo.latent_heat(warm, planet) / (planet.r_vap * warm**2) * by_x
        if hydrostatic:                                     # times R of the gas in the layer
            return (left * planet.r_vap * (p - e_s) - e_s * dry * planet.r_dry,
                    -planet.r_vap * (p - e_s) - slope_e * (left * planet.r_vap + dry * planet.r_dry))
        return (left * planet.r_vap * warm / depth - e_s,
                (left * by_x - warm) * planet.r_vap / depth - slope_e)

    least = -xp.maximum(cloud, 0.)
    most = xp.maximum(vapour, least)
    x = xp.zeros_like(vapour)
    for _ in range(ITERATIONS):
        f, slope = excess(x)
        x = xp.clip(x - f / slope, least, most)
    return x


def rates(vapour, cloud, rain, T, p, density, params):
    """As ``physics.Cloud`` wants them: cloud drops merge above a threshold and rain sweeps them up; the rain evaporates
    and falls as that of ``earth_rain`` does, but for its limit by a time, which the box has for itself."""
    xp = namespace(vapour, cloud, rain, T, p, density, *params.planet, *params[1:])
    drops = earth_rain.evaporation_rate(rain, density, T, p, saturation_pressure(T, params), params.planet.r_vap)
    H = vapour * params.planet.r_vap * T / saturation_pressure(T, params)
    none = rain <= 0
    swept = xp.where(none, 0., SWEEP * xp.where(none, 1., rain)**SWEEP_CONTENT * density**SWEEP_DENSITY)
    turned = (params.merging * xp.maximum(cloud - params.threshold * density, 0.) + swept * xp.maximum(cloud, 0.))
    return turned, drops * xp.clip(1 - H, 0., 1.), earth_rain.fall_speed(rain, density)


def no_rain(vapour, cloud, rain, T, p, density, params):
    """Cloud stays cloud."""
    return 0 * cloud, 0 * rain, 0 * rain


CLOUD = Cloud(condense, rates)
WITHOUT_RAIN = Cloud(condense, no_rain)
