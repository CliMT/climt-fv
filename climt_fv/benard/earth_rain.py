"""Rain on Earth for the compressible Bénard box: the numbers of its published runs, as a ``physics.Cloud``.

Fall speed and evaporation are fits to single drops (Loftus & Wordsworth 2021) averaged over a Marshall-Palmer
spectrum with N0 = 8e6 m^-4, from the ground to 300 hPa and 0.1 to 100 mm/h: climt's
scripts/experiments/rain_evaporation_physics.py, fitted in docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/
drops.py (section 6 of the design). They are for Earth's air and water, without ice. For another planet or condensible
give the box another ``Cloud``.
"""

from typing import Any, NamedTuple

from climt_fv.benard.physics import Cloud, saturation_pressure
from climt_fv.dycore import Planet, namespace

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


class EarthRain(NamedTuple):
    """The parameters of :func:`rates`; traced under JAX."""

    planet: Planet          # for the saturation pressure and r_vap
    e_ref: Any              # saturation pressure at planet.t_ref, Pa
    tau: Any                # rain does not evaporate faster than within this time, s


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
    # 0 without rain. The power has no finite slope at 0, and jax.grad takes that of both branches of a where: it is
    # never taken of 0.
    none = content <= 0
    power = xp.where(none, 0., xp.where(none, 1., content)**EVAPORATION_CONTENT)
    return EVAPORATION * power * density**EVAPORATION_DENSITY / (F_k + F_d)


def rates(vapour, cloud, rain, T, p, density, params):
    """(0, evaporation of the rain in kg/m3/s, its fall speed in m/s), as ``physics.Cloud`` wants them, with ``params``
    an :class:`EarthRain`. ``cloud`` is not used: this rain forms by condensation, not from cloud."""
    planet = params.planet
    e_s = saturation_pressure(T, "full", params)
    drops = evaporation_rate(rain, density, T, p, e_s, planet.r_vap)
    xp = namespace(vapour, rain, drops, params.tau)
    H = vapour * planet.r_vap * T / e_s
    # The deficit is at most 1, also where transport has left the vapour below 0.
    back = xp.minimum(drops, xp.maximum(rain, 0.) / params.tau) * xp.clip(1 - H, 0., 1.)
    return 0. * drops, back, fall_speed(rain, density)


EARTH = Cloud(condense=None, rates=rates)


def parameters(params):
    """The :class:`EarthRain` that belongs to the ``BoxParams`` ``params``, with their planet, ``e_ref`` and ``tau``.

    Whoever changes one of these three calls it anew: ``params._replace(cloud=parameters(params))``."""
    return EarthRain(params.planet, params.e_ref, params.tau)
