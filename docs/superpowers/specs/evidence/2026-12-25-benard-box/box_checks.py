"""Checks of box_on_dycore.py: python box_checks.py space | entropy | time | cost"""

import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import box_on_dycore as B
from climt_fv import driver
from climt_fv.dycore import Planet, max_stable_dt, sources, tendency, totals
from climt_fv.dycore.energy import slopes

C = B.Physics(Planet.earth())


def space():
    """Rates of change of energy, mass and water of air and slab over the sizes of their terms, rough states."""
    print("kind    model            lattice    energy    mass      water   (over the sum of the sizes of the terms)")
    for kind in ("dry", "dilute", "full"):
        for hydrostatic in (True, False):
            for lattice in ("squares", "hexagons"):
                config, column, box = B.start(kind, (8, 6, 6), 1000., C, hydrostatic=hydrostatic, lattice=lattice,
                                              wind=8., noise=2., rain=2e-3, humidity=1.)
                planet = B.air_planet(kind, C.planet)
                air = B.balanced(box.air, config, planet, column)
                out, into = B.physics(air, box.slab, 1., kind, config, C)
                rates, _ = tendency(air, config, planet, column, sources.add(*out.values()))
                s = slopes(air, config, planet, column)
                terms = [s.mass * rates.mass, s.entropy * rates.entropy,
                         *(a * b for a, b in zip(s.water, rates.water))]
                for u, u_t, shift in zip(air.wind, rates.wind, config.geometry.shifts):
                    on_face = .5 * (air.mass + np.roll(air.mass, shift, (-2, -1)))
                    terms.append(config.geometry.weight * on_face * u * u_t)
                if not hydrostatic:
                    mass = .5 * np.concatenate([air.mass[:1], air.mass[1:] + air.mass[:-1]])
                    terms += [mass * air.w * rates.w, s.z * rates.z]
                terms += [into["energy"], -out["radiation"].energy]
                if kind == "dilute":
                    terms.append(C.planet.latent_ref * rates.water[0])

                def ratio(terms):
                    return abs(sum(t.sum() for t in terms)) / sum(abs(t).sum() for t in terms)

                row = [ratio(terms), ratio([rates.mass] + ([into["water"]] if kind == "full" else [])),
                       ratio([*rates.water, into["water"]]) if kind != "dry" else 0.]
                print(f"{kind:8s}{'hydrostatic' if hydrostatic else 'non-hydrostatic':17s}{lattice:9s}"
                      + "".join(f"{x:10.0e}" for x in row))


def entropy():
    for kind in ("dry", "full"):
        config, column, box = B.start(kind, (8, 6, 6), 1000., C, lattice="hexagons", wind=0., noise=2., rain=2e-3,
                                      humidity=1.02)
        air = box.air
        if kind == "full":             # dry air below, so that rain also evaporates
            vapour = air.water[0] * np.where(np.arange(8) > 4, .7, 1.)[:, None, None]
            box = box._replace(air=air._replace(water=(vapour, air.water[1])))
        exchange, production, total = B.entropy_budget(box, kind, config, C, column, 1.)
        parts = [*exchange.values(), *production.values()]
        print(f"{kind}: dS/dt = {1e3 * total:.6f} mW/m2/K; exchange + production differ by "
              f"{abs(total - sum(parts)) / sum(map(abs, parts)):.0e} of the terms")
        air = box.air
        out, _ = B.physics(air, box.slab, 1., kind, config, C)
        T = slopes(air, config, C.planet, column).entropy
        T_s = B.slab_temperature(box.slab, kind, C)
        heat = out["sensible heat"].energy[-1]
        exact = {"sensible heat": np.mean(heat * (1 / T[-1] - 1 / T_s))}
        if kind == "full":
            R, _ = B.thermo.mixture(air.mass, air.water, C.planet)
            p, _ = B.thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], C.planet)
            H = air.water[0] / air.mass * C.planet.r_vap / R * p / B.saturation_pressure(T, kind, C)
            for name in ("condensation", "re-evaporation"):
                exact[name] = np.mean(np.sum(out[name].water[1] * C.planet.r_vap * np.log(H), axis=0))
        for k in production:
            print(f"  {k:24s}{1e3 * exchange.get(k, 0.):12.4f}{1e3 * production[k]:12.4f}"
                  + (f"{1e3 * exact[k]:12.4f}" if k in exact else ""))


def _step(box, t, dt, traced, static):
    c, column = traced
    return B.step(box, *static, c, column, dt)


def advance(box, kind, config, c, column, dt, n):
    def guard(k, dt, ok):
        if not bool(ok):
            raise FloatingPointError(f"step {k}")

    return driver.run(_step, jax.tree.map(jax.numpy.asarray, box), dt, n, health=lambda xp, b: (xp.all(
        xp.isfinite(b.air.entropy)) & xp.all(b.air.mass > 0),), guard=guard, traced=(c, column),
        static=(kind, config), check_every=1000).state


def held(box, kind, config, c, column):
    """(energy, mass, water) of air and slab, box means; the energy with the latent heat of a dilute vapour."""
    t = totals(box.air, config, B.air_planet(kind, c.planet), column)
    latent = c.planet.latent_ref * t.water[0] if kind == "dilute" else 0.
    water = sum(t.water) + np.mean(box.slab.water)
    return (float(t.energy + latent + np.mean(box.slab.energy) - box.ledger.radiation),
            float(t.mass + (np.mean(box.slab.water) if kind == "full" else 0.)), float(water))


def in_time():
    """Energy, mass and water not accounted for over 200 s from one developed state, against the step."""
    c = C._replace(exchange=.05, tau=20., planet=C.planet)
    print("12 x 12 x 12 cells of 667 m; W/m2 and kg/m2 not accounted for over 200 s; step in s")
    for kind in ("dry", "dilute", "full"):
        for hydrostatic in (True, False):
            config, column, box = B.start(kind, (12, 12, 12), 8e3 / 12, c, hydrostatic=hydrostatic, t_ground=305.,
                                          lapse=9e-3, humidity=.9)
            box = advance(box, kind, config, c, column, .8, 1500)
            first = held(box, kind, config, c, column)
            limit = float(max_stable_dt(box.air, config, B.air_planet(kind, c.planet), safety=1.))
            row = []
            for n in (250, 500, 1000):
                end = advance(box, kind, config, c, column, 200 / n, n)
                last = held(end, kind, config, c, column)
                row.append((last[0] - first[0]) / 200)
            rain = (end.ledger.rain - box.ledger.rain) / 200 * 86400
            print(f"{kind:7s} {'hydrostatic' if hydrostatic else 'non-hydrostatic':16s} energy at 0.8, 0.4, 0.2 s: "
                  + " ".join(f"{x:+.2e}" for x in row) + f"  mass {last[1] - first[1]:+.0e}"
                  f" water {last[2] - first[2]:+.0e}"
                  f"  rain {float(rain):.0f} mm/day  largest w {float(abs(end.air.w).max()):.1f}, wind "
                  f"{float(abs(end.air.wind[0]).max()):.1f} m/s  limit {limit:.2f} s", flush=True)


def cost():
    for kind in ("dry", "full"):
        for shape, spacing in (((24, 24, 24), 1000.), ((40, 1, 128), 2000.)):
            for hydrostatic in (True, False):
                config, column, box = B.start(kind, shape, spacing, C, hydrostatic=hydrostatic)
                advance(box, kind, config, C, column, .1, 50)
                t0 = time.time()
                advance(box, kind, config, C, column, .1, 50)
                limit = float(max_stable_dt(box.air, config, B.air_planet(kind, C.planet)))
                print(f"{kind:5s}{shape!s:15s}{'hydrostatic' if hydrostatic else 'full':12s}"
                      f"{(time.time() - t0) / 50 * 1e3:7.1f} ms a step; max_stable_dt {limit:.2f} s", flush=True)


if __name__ == "__main__":
    {"space": space, "entropy": entropy, "time": in_time, "cost": cost}[sys.argv[1]]()
