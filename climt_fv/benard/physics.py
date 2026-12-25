"""What the processes in the air of the compressible Bénard box bring: condensation, rain and radiation.

Three kinds of air: "dry"; "dilute" (vapour without weight, rain that leaves at once); "full" (vapour and rain have
weight, rain falls and evaporates). Arrays are (level, y, x), level 0 at the top, as in the dycore.

Fall speed and evaporation of rain are fits to single drops (Loftus & Wordsworth 2021) averaged over a Marshall-Palmer
spectrum with N0 = 8e6 m^-4, from the ground to 300 hPa and 0.1 to 100 mm/h: climt's
scripts/experiments/rain_evaporation_physics.py, fitted in docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/
drops.py (design section 6). They are for Earth's air and water, without ice.
"""

from typing import Any, NamedTuple

from climt_fv import dycore
from climt_fv.dycore import Planet, Sources, namespace

# V = FALL_SPEED content^FALL_CONTENT density^FALL_DENSITY, m/s; within 8 %.
FALL_SPEED = 21.93
FALL_CONTENT = .1911
FALL_DENSITY = -.380
MIN_CONTENT = 1e-9          # floor of the rain content in the fall speed, kg/m3
# Evaporation = (1 - H) EVAPORATION content^EVAPORATION_CONTENT density^EVAPORATION_DENSITY / (F_k + F_d), kg/m3/s;
# within 3 %.
EVAPORATION = 4.42e3
EVAPORATION_CONTENT = .6742
EVAPORATION_DENSITY = .194
# What F_k and F_d were computed with in the fit (rain_evaporation_physics.py, EARTH).
DROP_LATENT_HEAT = 2.47e6   # J/kg
DROP_CONDUCTIVITY = .025    # thermal conductivity of air, W/m/K
# Diffusivity of vapour in air, Fuller et al. (1966), m2/s.
FULLER = 1e-7
FULLER_EXPONENT = 1.75      # of T
FULLER_VOLUMES = (13.1, 19.7)           # diffusion volumes of vapour and air
FULLER_MOLAR_MASSES = (18.015, 28.97)   # of vapour and air, g/mol
FULLER_PRESSURE = 101325.   # Pa in the fit's unit of pressure, one atmosphere


class BoxParams(NamedTuple):
    """The parameters of the compressible box; traced under JAX."""

    planet: Planet          # the real planet, in every kind
    e_ref: Any              # saturation pressure at planet.t_ref, Pa
    exchange: Any           # transfer velocity at the ground, m/s
    tau: Any                # condensation time, s
    t_rad: Any              # temperature that radiation relaxes to, K
    tau_rad: Any            # radiation time, s; inf switches radiation off
    slab_heat: Any          # heat capacity of the slab, J/m2/K
    t_ground: Any           # temperature of the ground, K
    viscosity: Any = 0.     # kg/m/s
    prandtl: Any = 1.       # Prandtl number
    t_lid: Any = 0.         # temperature of the lid, K


def air_planet(kind, planet):
    """The constants the dycore gets. The saturation pressure needs those of real vapour, so it never gets these."""
    return planet.diluted() if kind == "dilute" else planet


def saturation_pressure(T, kind, params):
    """Saturation pressure (Pa) at T (K): Clausius-Clapeyron with the latent heat of ``thermo.latent_heat``, or a
    constant one if dilute."""
    planet = params.planet
    xp = namespace(T, params.e_ref, *planet)
    slope = 0. if kind == "dilute" else planet.cp_vap - planet.cp_cond
    return params.e_ref * xp.exp((planet.latent_ref - slope * planet.t_ref) / planet.r_vap * (1 / planet.t_ref - 1 / T)
                                 + slope / planet.r_vap * xp.log(T / planet.t_ref))


def _gas_ratio(mass, water, kind, params):
    """R of the air over r_vap; dry air's R if dilute."""
    planet = params.planet
    if kind == "dilute":
        return planet.r_dry / planet.r_vap
    return dycore.thermo.mixture(mass, water, planet)[0] / planet.r_vap


def saturation(p, T, mass, water, kind, params):
    """Mass fraction of vapour at saturation, at pressure p (Pa) and temperature T (K).

    Where the saturation pressure reaches p the air boils and nothing can condense: there it is 1.
    """
    e_s = saturation_pressure(T, kind, params)
    xp = namespace(p, e_s, mass, *water)
    return xp.where(e_s >= p, 1., xp.minimum(_gas_ratio(mass, water, kind, params) * e_s / p, 1.))


def fall_speed(content, density):
    """Fall speed (m/s) of rain of ``content`` (kg/m3) in air of ``density`` (kg/m3)."""
    xp = namespace(content, density)
    return FALL_SPEED * xp.maximum(content, MIN_CONTENT)**FALL_CONTENT * density**FALL_DENSITY


def evaporation_rate(content, density, T, p, e_s, r_vap):
    """Evaporation (kg/m3/s per unit of 1 - H, H the relative humidity) of rain of ``content`` (kg/m3) in air of
    ``density`` (kg/m3), temperature T (K) and pressure p (Pa); e_s is the saturation pressure (Pa)."""
    xp = namespace(content, density, T, p, e_s)
    volumes = sum(v**(1 / 3) for v in FULLER_VOLUMES)
    diffusivity = (FULLER * T**FULLER_EXPONENT * sum(1 / m for m in FULLER_MOLAR_MASSES)**.5
                   / (p / FULLER_PRESSURE * volumes**2))
    F_k = (DROP_LATENT_HEAT / (r_vap * T) - 1) * DROP_LATENT_HEAT / (DROP_CONDUCTIVITY * T)
    F_d = r_vap * T / (diffusivity * e_s)
    return EVAPORATION * xp.maximum(content, 0.)**EVAPORATION_CONTENT * density**EVAPORATION_DENSITY / (F_k + F_d)


def _relative_humidity(p, T, mass, water, kind, params):
    """Vapour pressure over saturation pressure; negative where the vapour is."""
    e = water[0] / mass * p / _gas_ratio(mass, water, kind, params)
    return e / saturation_pressure(T, kind, params)


def in_air(state, kind, config, params):
    """({process: Sources}, Fallen) of the processes in the air; ``config`` is a ``DycoreConfig``.

    The processes are "radiation", with water "condensation", and if "full" "rain evaporating" and "falling rain".
    ``Fallen`` is the rain that reaches the ground; dilute rain leaves at once and takes no energy or momentum. In a
    hydrostatic run the caller has balanced ``state.z``.
    """
    xp = namespace(state.mass, *state.water, *params, *params.planet)
    planet = air_planet(kind, params.planet)
    mass = state.mass
    depth = state.z[:-1] - state.z[1:]
    p, T = dycore.thermo.pressure_temperature(mass, state.entropy, state.water, depth, planet)
    _, cp = dycore.thermo.mixture(mass, state.water, planet)
    none = Sources.zero(state)
    zero = xp.zeros_like(mass[0])
    fallen = dycore.sources.Fallen(zero, zero, tuple(zero for _ in state.wind))
    out = {"radiation": none._replace(energy=-mass * cp * (T - params.t_rad) / params.tau_rad)}
    if kind == "dry":
        return out, fallen

    q_s = saturation(p, T, mass, state.water, kind, params)
    rate = mass * xp.maximum(state.water[0] / mass - q_s, 0.) / params.tau
    if kind == "dilute":
        out["condensation"] = none._replace(water=(-rate,), energy=params.planet.latent_ref * rate)
        return out, fallen._replace(mass=xp.sum(rate, axis=0))

    out["condensation"] = dycore.sources.condensation(rate, state)
    rain = state.water[1]
    content, density = rain / depth, mass / depth
    H = _relative_humidity(p, T, mass, state.water, kind, params)
    drops = depth * evaporation_rate(content, density, T, p, saturation_pressure(T, kind, params),
                                     params.planet.r_vap)
    # The deficit is at most 1, also where transport has left the vapour below 0.
    back = xp.minimum(drops, xp.maximum(rain, 0.) / params.tau) * xp.clip(1 - H, 0., 1.)
    out["rain evaporating"] = dycore.sources.condensation(-back, state)
    flux = xp.maximum(rain, 0.) / depth * fall_speed(content, density)
    flux = xp.concatenate([xp.zeros_like(flux[:1]), flux])
    out["falling rain"], fallen = dycore.sources.falling(flux, state, config, planet)
    return out, fallen
