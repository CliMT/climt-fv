"""States of the compressible Bénard box for its tests (tests/test_benard_physics.py, _ground.py and _box*.py)."""

import numpy as np

from climt_fv.benard import box, earth_rain
from climt_fv.benard import physics as box_physics
from climt_fv.benard.physics import BoxParams, air_planet, saturation_pressure, slab_at
from climt_fv.dycore import Column, DycoreConfig, DycoreState, Planet, balanced_heights, thermo
from tests.dycore_helpers import rough_state

KINDS = ("dry", "dilute", "full")
MOIST = ("dilute", "full")
LATTICES = ("squares", "hexagons")
SPECIES = {"dry": 0, "dilute": 1, "full": 2}
PARAMS = BoxParams(Planet.earth(), e_ref=3533., exchange=.01, tau=20., t_rad=200., tau_rad=40 * 86400.,
                   slab_heat=1e6, t_ground=300.)
PARAMS = PARAMS._replace(cloud=earth_rain.parameters(PARAMS))


def cloud_of(kind):
    """Earth's rain for "full" air, None for the others."""
    return earth_rain.EARTH if kind == "full" else None


def in_air(state, kind, config, params):
    """``physics.in_air`` with Earth's rain, whose parameters are those of ``params``."""
    return box_physics.in_air(state, kind, config, params._replace(cloud=earth_rain.parameters(params)), cloud_of(kind))


def physics(air, slab, dt, kind, surface, config, params):
    """``physics.physics`` with Earth's rain, whose parameters are those of ``params``."""
    params = params._replace(cloud=earth_rain.parameters(params))
    return box_physics.physics(air, slab, dt, kind, surface, config, params, cloud_of(kind))


def make(kind, lattice="squares", hydrostatic=False, params=PARAMS):
    """(state, column, config) of the air, far from balance and saturation; ``config`` is a ``DycoreConfig``."""
    config = DycoreConfig((6, 8, 8), 2000., lattice=lattice, hydrostatic=hydrostatic)
    state, column = rough_state(config, air_planet(kind, params.planet), SPECIES[kind])
    return state, column, config


def diagnostics(state, kind, params=PARAMS):
    """(depth, p, T, cp) of the layers."""
    planet = air_planet(kind, params.planet)
    depth = state.z[:-1] - state.z[1:]
    p, T = thermo.pressure_temperature(state.mass, state.entropy, state.water, depth, planet)
    return depth, p, T, thermo.mixture(state.mass, state.water, planet)[1]


def start(kind, shape=(8, 6, 6), spacing=1000., params=PARAMS, *, surface="slab", hydrostatic=False, depth=8e3,
          t_ground=300., lapse=6.5e-3, humidity=.8, noise=.5, wind=0., rain=0., slab_water=100., seed=0):
    """(config, column, BoxState): layers of equal depth with a constant lapse rate, noise in T and winds of size
    ``wind`` (m/s), ``rain`` (mass fraction, up to) in "full" air, and the slab at ``t_ground``; a ``BoxConfig``."""
    planet = air_planet(kind, params.planet)
    dycore_config = DycoreConfig(shape, spacing, hydrostatic=hydrostatic)
    config = box.BoxConfig(dycore_config, kind=kind, surface=surface, cloud=cloud_of(kind))
    nz, ny, nx = shape
    z = np.linspace(depth, 0, nz + 1)
    fine = np.linspace(0, depth, 4001)
    profile = np.maximum(t_ground - 1. - lapse * fine, 200.)
    log_p = -np.concatenate([[0], np.cumsum(planet.g0 / (planet.r_dry * .5 * (profile[1:] + profile[:-1]))
                                            * np.diff(fine))])
    interfaces = planet.p_ref * np.exp(np.interp(z, fine, log_p))
    mid = .5 * (interfaces[1:] + interfaces[:-1])[:, None, None]
    rng = np.random.default_rng(seed)
    T = np.interp(.5 * (z[1:] + z[:-1]), fine, profile)[:, None, None] + noise * rng.standard_normal(shape)
    mass = np.diff(interfaces)[:, None, None] / planet.g0 * np.ones(shape)
    water = ()
    if kind != "dry":
        e = humidity * saturation_pressure(T, kind, params)
        ratio = params.planet.r_dry / params.planet.r_vap
        if kind == "dilute":
            water = (mass * planet.r_dry / planet.r_vap * e / mid,)
        else:
            water = (mass * ratio * e / (mid - (1 - ratio) * e), mass * rain * rng.random(shape))
    entropy = mass * thermo.sigma(T, mid, mass, water, planet)
    column = Column(float(interfaces[0]), (np.diff(interfaces) / (interfaces[-1] - interfaces[0]))[:, None, None])
    heights = balanced_heights(mass, entropy, water, np.zeros((ny, nx)), planet, column)
    winds = tuple(wind * rng.standard_normal(shape) for _ in dycore_config.geometry.shifts)
    w = 0 * mass if hydrostatic else .1 * wind * rng.standard_normal(shape)
    air = DycoreState(winds, mass, entropy, water, heights, w)
    slab = slab_at(np.full((ny, nx), t_ground), np.full((ny, nx), slab_water if kind != "dry" else 0.), kind, params)
    return config, column, box.BoxState(air, slab, box.Ledger(0., 0., 0., 0., 0., ()))
