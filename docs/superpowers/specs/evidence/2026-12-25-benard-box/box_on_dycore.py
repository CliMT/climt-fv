"""The compressible Rayleigh-Benard box on the public functions of climt_fv.dycore: rain, a slab and the entropy budget.

Evidence for docs/superpowers/plans/2026-12-25-benard-box.md; not model code. ``lattice.py`` (2026-12-23) had its own
motion and sources. Here both are the dycore's, and what is left is the physics. box_checks.py runs it.

The dycore balances a hydrostatic state itself; ``balanced`` is for the physics of the first step.

Three kinds: "dry"; "dilute" (vapour without weight, rain that leaves at once); "full" (vapour and rain have weight,
rain falls and evaporates). Arrays are (level, y, x), level 0 at the top.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv.dycore import (Column, DycoreConfig, DycoreState, Planet, Sources, balanced_heights, namespace, sources,
                             tendency, thermo)
from climt_fv.dycore import step as dycore_step
from climt_fv.dycore.energy import slopes  # not public yet: the plan's first task exports it


class Physics(NamedTuple):
    planet: Planet
    e_ref: Any = 3533.              # saturation pressure at planet.t_ref, Pa
    exchange: Any = .01             # transfer velocity at the ground, m/s
    tau: Any = 20.                  # condensation, s
    t_rad: Any = 200.
    tau_rad: Any = 40 * 86400.
    slab_heat: Any = 1e6            # J/m2/K


class Slab(NamedTuple):
    energy: Any                     # J/m2, (ny, nx)
    water: Any                      # kg/m2


class Ledger(NamedTuple):
    """Time integrals of box means, per unit area."""
    radiation: Any
    rain: Any
    evaporation: Any


class Box(NamedTuple):
    air: DycoreState
    slab: Slab
    ledger: Ledger


def air_planet(kind, planet):
    """The constants the dycore gets. The saturation pressure needs those of real vapour, so it never gets these."""
    return planet.diluted() if kind == "dilute" else planet


def saturation_pressure(T, kind, c):
    """Clausius-Clapeyron with the latent heat of ``thermo.latent_heat``; a constant one if dilute."""
    p = c.planet
    xp = namespace(T, *p)
    slope = 0. if kind == "dilute" else p.cp_vap - p.cp_cond
    return c.e_ref * xp.exp((p.latent_ref - slope * p.t_ref) / p.r_vap * (1 / p.t_ref - 1 / T)
                            + slope / p.r_vap * xp.log(T / p.t_ref))


def bound(p):
    """h_condensate = cp_cond T - bound."""
    return p.latent_ref - (p.cp_vap - p.cp_cond) * p.t_ref


def slab_temperature(slab, kind, c):
    if kind == "full":
        return (slab.energy + slab.water * bound(c.planet)) / (c.slab_heat + slab.water * c.planet.cp_cond)
    return slab.energy / c.slab_heat


def slab_at(T, water, kind, c):
    p = c.planet
    energy = c.slab_heat * T + (water * (p.cp_cond * T - bound(p)) if kind == "full" else 0.)
    return Slab(energy + 0. * water, water)


def rain_fall(content, rho):
    xp = namespace(content, rho)
    return 21.93 * xp.maximum(content, 1e-9)**.1911 * rho**-.380


def rain_evaporation(content, rho, T, p, e_s, r_vap):
    xp = namespace(content, rho, T)
    L = 2.47e6
    D = 1e-7 * T**1.75 * (1 / 18.015 + 1 / 28.97)**.5 / (p / 101325 * (13.1**(1 / 3) + 19.7**(1 / 3))**2)
    resistance = (L / (r_vap * T) - 1) * L / (.025 * T) + r_vap * T / (D * e_s)
    return 4.42e3 * xp.maximum(content, 0.)**.6742 * rho**.194 / resistance


def physics(air, slab, dt, kind, config, c):
    """({process: Sources}, {what crosses the ground, positive into the slab})."""
    xp = namespace(air.mass)
    p = air_planet(kind, c.planet)
    real = c.planet
    depth = air.z[:-1] - air.z[1:]
    pressure, T = thermo.pressure_temperature(air.mass, air.entropy, air.water, depth, p)
    _, cp = thermo.mixture(air.mass, air.water, p)
    none, zero = Sources.zero(air), xp.zeros_like(air.mass)
    T_s = slab_temperature(slab, kind, c)
    rho = air.mass[-1] / depth[-1]

    def lowest(flux):
        return xp.concatenate([zero[:-1], flux[None]])

    out = {"radiation": none._replace(energy=-air.mass * cp * (T - c.t_rad) / c.tau_rad)}
    heat = rho * c.exchange * cp[-1] * (T_s - T[-1])
    out["sensible heat"] = none._replace(energy=lowest(heat))
    drag = sources.with_local_wind(lowest(-rho * c.exchange), air, config)
    out["friction"] = none._replace(momentum=drag)
    into = {"energy": -heat, "water": 0. * heat, "rain": 0. * heat, "evaporation": 0. * heat}
    if kind == "dry":
        return out, into

    e_s = saturation_pressure(T, kind, c)
    if kind == "dilute":
        q = air.water[0] / air.mass
        R_over = real.r_dry / real.r_vap
        q_s = R_over * e_s / pressure
        rate = air.mass * xp.maximum(q - q_s, 0.) / c.tau
        out["condensation"] = none._replace(water=(-rate,), energy=real.latent_ref * rate)
        rain = xp.sum(rate, axis=0)
        e_1 = q[-1] / R_over * pressure[-1]
    else:
        R, _ = thermo.mixture(air.mass, air.water, p)
        q, r = (w / air.mass for w in air.water)
        q_s = xp.minimum(R * e_s / (p.r_vap * pressure), 1.)
        rate = air.mass * xp.maximum(q - q_s, 0.) / c.tau
        out["condensation"] = sources.condensation(rate, air)
        H = q * p.r_vap / R * pressure / e_s
        back = depth * rain_evaporation(air.water[1] / depth, air.mass / depth, T, pressure, e_s, p.r_vap)
        back = xp.minimum(back, xp.maximum(air.water[1], 0.) / c.tau) * xp.maximum(1 - H, 0.)
        out["re-evaporation"] = sources.condensation(-back, air)
        flux = air.water[1] * rain_fall(air.water[1] / depth, air.mass / depth) / depth
        out["falling rain"], fallen = sources.falling(xp.concatenate([zero[:1], flux]), air, config, p)
        rain = fallen.mass
        into["energy"] = into["energy"] + fallen.energy
        e_1 = H[-1] * e_s[-1]
    evaporation = c.exchange * (saturation_pressure(T_s, kind, c) - e_1) / (real.r_vap * T[-1])
    evaporation = xp.minimum(evaporation, slab.water / dt)
    if kind == "dilute":
        out["evaporation"] = none._replace(water=(lowest(evaporation),))
        into["energy"] = into["energy"] - real.latent_ref * evaporation
    else:
        out["evaporation"] = sources.from_ground(evaporation, T_s, air, config, p)
        into["energy"] = into["energy"] - evaporation * (thermo.enthalpies(T_s, p)[1] + p.g0 * air.z[-1])
    into.update(water=rain - evaporation, rain=rain, evaporation=evaporation)
    return out, into


def balanced(air, config, planet, column):
    if not config.hydrostatic:
        return air
    return air._replace(z=balanced_heights(air.mass, air.entropy, air.water, air.z[-1], planet, column), w=0 * air.w)


def step(box, kind, config, c, column, dt):
    planet = air_planet(kind, c.planet)
    air = balanced(box.air, config, planet, column)
    out, into = physics(air, box.slab, dt, kind, config, c)
    xp = namespace(air.mass)
    air, returned = dycore_step(air, config, planet, column, dt, sources.add(*out.values()))
    slab = Slab(box.slab.energy + dt * into["energy"], box.slab.water + dt * into["water"])
    brought = (xp.mean(xp.sum(out["radiation"].energy, axis=0)), xp.mean(into["rain"]), xp.mean(into["evaporation"]))
    return Box(air, slab, Ledger(*(a + dt * b for a, b in zip(box.ledger, brought)))), returned


# ---------------------------------------------------------------- entropy


def _xlogx(xp, a):
    return xp.log(xp.where(a > 0, a, 1.))


def entropy_slopes(air, planet, c):
    """Derivatives of a layer's entropy with its mass, entropy variable and waters: -R_i ln x_i of the gases, with x_i
    the share of the molecules, plus the constant of the vapour. Closed forms, because the entropy is homogeneous."""
    xp = namespace(air.mass)
    R, _ = thermo.mixture(air.mass, air.water, planet)
    q = [w / air.mass for w in air.water]
    dry = -planet.r_dry * _xlogx(xp, (1 - sum(q)) * planet.r_dry / R)
    out = []
    if q:
        constant = planet.latent_ref / planet.t_ref + planet.r_vap * xp.log(c.e_ref / planet.p_ref)
        out.append(-planet.r_vap * _xlogx(xp, q[0] * planet.r_vap / R) + constant - dry)
    if len(q) > 1:
        out.append(-dry)
    return dry, 1., tuple(out)


def entropy_budget(box, kind, config, c, column, dt):
    """(exchange, production, total): W/m2/K, box means, by process; for "dry" and "full"."""
    planet = c.planet
    air = balanced(box.air, config, planet, column)
    xp = namespace(air.mass)
    out, _ = physics(air, box.slab, dt, kind, config, c)
    slope = slopes(air, config, planet, column)
    X_M, _, X_W = entropy_slopes(air, planet, c)
    T, T_s = slope.entropy, slab_temperature(box.slab, kind, c)

    def mean(f):
        return xp.mean(xp.sum(f + 0 * air.mass, axis=0))

    def change(mass, entropy, water):
        return mean(X_M * mass + entropy + sum(x * w for x, w in zip(X_W, water)))

    exchange = {"radiation": mean(out["radiation"].energy / T),
                "sensible heat": mean(out["sensible heat"].energy / T_s)}
    if kind == "full":
        carried = planet.cp_cond * xp.log(T / planet.t_ref)
        down = -out["falling rain"].mass
        flux = xp.cumsum(down, axis=0)      # out of the bottom of each layer
        exchange["falling rain"] = -xp.mean(flux[-1] * carried[-1])
        e_g = saturation_pressure(T_s, kind, c)
        brings = (planet.cp_vap * xp.log(T_s / planet.t_ref) - planet.r_vap * xp.log(e_g / c.e_ref)
                  + planet.latent_ref / planet.t_ref)
        exchange["evaporation"] = mean(out["evaporation"].mass * brings)
    production = {}
    held = None
    for name, one in out.items():
        from_one = sources.source_rates(one, air, slope, config)
        held = from_one if held is None else held._replace(
            entropy=held.entropy + from_one.entropy, water=tuple(a + b for a, b in zip(held.water, from_one.water)))
        production[name] = change(one.mass, from_one.entropy, one.water) - exchange.get(name, 0.)
    everything = sources.add(*out.values())
    rates, heat = tendency(air, config, planet, column, everything)
    moved = change(rates.mass - everything.mass, rates.entropy - held.entropy,
                   tuple(a - b for a, b in zip(rates.water, held.water)))
    production["scheme: returned heat"] = mean(heat / T)
    production["scheme: mixing"] = moved - production["scheme: returned heat"]
    return exchange, production, change(rates.mass, rates.entropy, rates.water)


# ---------------------------------------------------------------- start


def start(kind, shape, spacing, c, *, hydrostatic=False, scheme="upwind3", lattice="squares", depth=8e3, t_ground=300.,
          lapse=6.5e-3, humidity=.8, noise=.5, wind=0., rain=0., slab_water=100., seed=0):
    """Layers of equal depth with a constant lapse rate, noise in T and winds, and the slab at ``t_ground``."""
    p, planet = c.planet, air_planet(kind, c.planet)
    config = DycoreConfig(shape, spacing, lattice=lattice, hydrostatic=hydrostatic, scalar_scheme=scheme,
                          momentum_scheme=scheme)
    nz, ny, nx = shape
    z = np.linspace(depth, 0, nz + 1)
    fine = np.linspace(0, depth, 4001)
    profile = np.maximum(t_ground - 1. - lapse * fine, 200.)
    log_p = -np.concatenate([[0], np.cumsum(p.g0 / (p.r_dry * .5 * (profile[1:] + profile[:-1])) * np.diff(fine))])
    interfaces = p.p_ref * np.exp(np.interp(z, fine, log_p))
    mid = .5 * (interfaces[1:] + interfaces[:-1])[:, None, None]
    rng = np.random.default_rng(seed)
    T = np.interp(.5 * (z[1:] + z[:-1]), fine, profile)[:, None, None] + noise * rng.standard_normal(shape)
    mass = np.diff(interfaces)[:, None, None] / p.g0 * np.ones(shape)
    e = humidity * saturation_pressure(T, kind, c)
    ratio = p.r_dry / p.r_vap
    water = ()
    if kind == "dilute":
        water = (mass * ratio * e / mid,)
    elif kind == "full":
        water = (mass * ratio * e / (mid - (1 - ratio) * e), mass * rain * rng.random(shape))
    entropy = mass * thermo.sigma(T, mid, mass, water, planet)
    column = Column(float(interfaces[0]), (np.diff(interfaces) / (interfaces[-1] - interfaces[0]))[:, None, None])
    heights = balanced_heights(mass, entropy, water, np.zeros((ny, nx)), planet, column)
    winds = tuple(wind * rng.standard_normal(shape) for _ in config.geometry.shifts)
    w = 0 * mass if hydrostatic else .1 * wind * rng.standard_normal(shape)
    air = DycoreState(winds, mass, entropy, water, heights, w)
    slab = slab_at(np.full((ny, nx), t_ground), np.full((ny, nx), slab_water if kind != "dry" else 0.), kind, c)
    return config, column, Box(air, slab, Ledger(0., 0., 0.))
