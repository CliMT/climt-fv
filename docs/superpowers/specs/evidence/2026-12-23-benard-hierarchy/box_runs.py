"""Measurements with box.py. Run: python box_runs.py space|slopes|order|closed|dilute|mistakes|cost, or
python box_runs.py boussinesq full|hydrostatic CELLS ADIABATIC, or python box_runs.py extremes full|hydrostatic"""

import itertools
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from box import (Model, Params, heights, mixture, run, saturation, slab_temperature, start, tendencies, thermo,
                 total_energy, winds)


def rough(m, p, seed=3):
    """A state with noise in every field, far from balance, supersaturated in places."""
    s, b = start(m, p, amplitude=3., seed=seed, humidity=.9, wind=8.)
    rng = np.random.default_rng(seed + 1)
    Q = s.Q * (1 + .3 * rng.uniform(-1, 1, m.shape)) if m.moist else s.Q
    w = jnp.asarray(5. * rng.standard_normal(m.shape)) * (not m.hydrostatic)
    z = s.z.at[:-1].add(jnp.asarray(20. * rng.standard_normal(m.shape)) * (not m.hydrostatic))
    return s._replace(Q=Q, w=w, z=z), b


def space():
    """Rates of change on rough states. Energy: of air, slab and lid. Mass and water: of air and slab."""
    print("rate of change / sum of the absolute terms, 6 x 5 x 8 cells: energy, mass, water, x-momentum less the drag")
    worst = 0
    for hydro, kind, surface, scheme in itertools.product(
            (True, False), ("dry", "dilute", "non-dilute"), ("plate", "slab"), ("centred", "upwind")):
        m = Model((6, 5, 8), (8e3, 5e3), hydrostatic=hydro, dilute=kind == "dilute", moist=kind != "dry",
                  surface=surface, scheme=scheme)
        p = Params(e0=2e4)
        s, b = rough(m, p)
        r, (src, _), heat, (H_M, H_S, H_Q, H_z) = tendencies(s, m, p, b)
        M_u, M_v = .5 * (s.M + jnp.roll(s.M, 1, -1)), .5 * (s.M + jnp.roll(s.M, 1, -2))
        parts = [M_u * s.u * r.u, M_v * s.v * r.v, H_M * r.M, H_S * r.S, H_Q * r.Q, src["Es"], src["lid"]]
        if not hydro:
            mass = jnp.concatenate([.5 * s.M[:1], .5 * (s.M[1:] + s.M[:-1])])
            parts += [mass * s.w * r.w, H_z[:-1] * r.z[:-1]]

        def ratio(parts): return abs(sum(float(jnp.sum(a)) for a in parts)) / sum(float(jnp.sum(abs(a))) for a in parts)
        water = [r.Q, src["Ws"]]
        mass_ = [r.M] + ([src["Ws"]] if kind == "non-dilute" else [])
        momentum = [M_u * r.u + .5 * s.u * (r.M + jnp.roll(r.M, 1, -1)), -src["X"][0], -.5 * s.u * (
            src["M"] + jnp.roll(src["M"], 1, -1))]
        row = [ratio(parts), ratio(mass_), ratio(water) if kind != "dry" else 0., ratio(momentum)]
        worst = max(worst, *row)
        print(f"  hydrostatic={hydro!s:6s}{kind:11s}{surface:6s}{scheme:8s}" + " ".join(f"{a:.0e}" for a in row)
              + "   scheme's heat / all terms "
              f"{float(jnp.sum(abs(heat))) / sum(float(jnp.sum(abs(a))) for a in parts):.0e}")
    print("largest", worst)


def budget(m, p, s, b, dt, steps):
    y, (lid, heat, rain, evaporation), E = run(s, m, p, b, dt, steps)
    t = dt * steps
    drift = (E[-1] - total_energy(s, m, p)) / t + lid
    mass = jnp.mean(jnp.sum(y.M, 0) - jnp.sum(s.M, 0)) + (0. if m.dilute else jnp.mean(y.Ws - s.Ws))
    water = jnp.mean(jnp.sum(y.Q, 0) - jnp.sum(s.Q, 0) + y.Ws - s.Ws)
    return y, dict(drift=float(drift), lid=float(lid), heat=float(heat), rain=float(rain) * 86400, mass=float(mass),
                   water=float(water), evaporation=float(evaporation) * 86400)


def spun_up(m, p, steps, dt):
    s, b = start(m, p, amplitude=1.)
    return run(s, m, p, b, dt, steps)[0], b


def order():
    """Energy not accounted for over 200 s from the same developed state, against the time step."""
    print("12^3 cells of 667 m; W/m2 of energy not accounted for over 200 s with steps of 1, 1/2 and 1/4 s")
    for hydro in (True, False):
        for kind in ("dry", "non-dilute"):
            for convert in ("start", "stage") if kind != "dry" else ("stage",):
                m = Model((12, 12, 12), (8e3, 8e3), hydrostatic=hydro, moist=kind != "dry", surface="slab",
                          scheme="upwind", convert=convert)
                p = Params(e0=1e4)
                s, b = spun_up(m, p, 1500, .8)
                rows = [budget(m, p, s, b, dt, round(200 / dt))[1] for dt in (1., .5, .25)]
                print(f"  hydrostatic={hydro!s:6s} {kind:11s} sources turned into heat at the {convert:6s}"
                      + " ".join(f"{r['drift']:+.2e}" for r in rows) + f"   through the lid {rows[0]['lid']:.0f}  "
                      f"returned by the scheme {rows[0]['heat']:.1f}  rain {rows[0]['rain']:.0f} mm/day  "
                      f"mass {rows[0]['mass']:.0e}")


def to_boussinesq(model, n, adiabatic):
    """Steady rolls in ever thinner, more weakly heated layers: Nu less the part along the adiabat."""
    cp, Rd, g, T = 1004., 287., 9.81, 300.
    """``adiabatic``: the temperature difference along the adiabat over the superadiabatic one."""
    print("two-dimensional rolls in a square, Pr = 1; density contrast between the plates, Nu from the plates")
    hydro, n, adiabatic = model == "hydrostatic", int(n), float(adiabatic)
    Ra = 2e3 if hydro else 1e4
    for contrast in (.2, .1):
        excess = contrast * T
        depth, total = adiabatic * excess * cp / g, (1 + adiabatic) * excess
        p_low = 1e5
        p_top = p_low * ((T - total / 2) / (T + total / 2))**(g * depth / (Rd * total))
        nu_kappa = g * excess * depth**3 / (T * Ra)
        rho = .5 * (p_low + p_top) / (Rd * T)
        p = Params(p_top=p_top, mu=rho * nu_kappa**.5, T_top=T - total / 2, T_ground=T + total / 2)
        m = Model((n, 1, n), (depth, depth), hydrostatic=hydro, moist=False)
        fall = depth / (g * contrast * depth)**.5
        dt = (.45 if not hydro else .6) * depth / n / 350.
        s, b = start(m, p, depth=depth, amplitude=.1 * excess, mode=True)
        s, _, _ = run(s, m, p, b, dt, int((60 if not hydro else 90) * fall / dt))
        _, (lid, *_), _ = run(s, m, p, b, dt, 200)
        k = p.mu * cp
        Nu = (float(lid) * depth / k - (total - excess)) / excess
        print(f"  hydrostatic={hydro!s:6s} Ra {Ra:.0f} {n}^2 contrast {contrast:.2f} adiabatic part {adiabatic:.2f} "
              f"depth {depth:6.0f} m  Nu {Nu:.4f}", flush=True)


def to_dilute():
    """The same start with the dilute and the non-dilute model, for ever smaller saturation pressures."""
    print("rms difference of T after 300 s: dilute - non-dilute, dilute - dry; and both over the largest q")
    for e0 in (4000., 1000., 250., 62.5):
        T, common = {}, None
        for kind in ("dry", "dilute", "non-dilute"):
            m = Model((12, 8, 8), (8e3, 8e3), moist=kind != "dry", dilute=kind == "dilute", surface="slab",
                      scheme="upwind", hydrostatic=True)
            p = Params(e0=e0)
            s, b = start(m, p, amplitude=3., humidity=.98)
            if kind != "dry":
                s = s._replace(Q=s.M * jnp.asarray(1.1 * .98 * saturation(*common, m._replace(dilute=True), p)))
            else:
                common = thermo(s.M, s.S, s.Q, s.z, m, p)
            R, cp = mixture(s.Q / s.M, m, p)
            pressure, temperature = common
            s = s._replace(S=s.M * (cp * jnp.log(temperature / 300.) - R * jnp.log(pressure / 1e5)))
            s, _, _ = run(s, m, p, b, .8, 375)
            z = heights(s.M, s.S, s.Q, m, p)
            T[kind] = thermo(s.M, s.S, s.Q, z, m, p)[1]
            q = float(jnp.max(s.Q / s.M))

        def rms(a): return float(jnp.sqrt(jnp.mean(a**2)))
        apart, effect = rms(T["dilute"] - T["non-dilute"]), rms(T["dilute"] - T["dry"])
        print(f"  largest q {q:.5f}   {apart:.5f} K  {effect:.5f} K   {apart / q:.0f} K  {effect / q:.0f} K")


def cost():
    for n in (16, 32, 48):
        for hydro in (True, False):
            m, p = Model((n, n, n), (8e3, 8e3), surface="slab", scheme="upwind", hydrostatic=hydro), Params()
            s, b = start(m, p)
            jax.block_until_ready(run(s, m, p, b, .1, 20))
            t0 = time.time()
            jax.block_until_ready(run(s, m, p, b, .1, 20))
            print(f"  {n}^3 hydrostatic={hydro!s:6s} {(time.time() - t0) / 20 * 1e3:.1f} ms a step", flush=True)


def mistakes():
    """Energy that goes missing, in W/m2, when one term of the budget is left out."""
    m = Model((12, 12, 12), (8e3, 8e3), surface="slab", scheme="upwind")
    p = Params(e0=1e4)
    s, b = spun_up(m, p, 1500, .8)
    _, r = budget(m, p, s, b, .5, 400)
    r_, (src, _), heat, slopes = tendencies(s, m, p, b)
    pressure, T = thermo(s.M, s.S, s.Q, s.z, m, p)
    rain = s.M * jnp.maximum(s.Q / s.M - saturation(pressure, T, m, p), 0) / p.tau

    def column(a): return float(jnp.mean(jnp.sum(a, 0)))
    evaporation = src["evaporation"]
    print(f"rain {column(rain) * 86400:.0f} mm/day, evaporation {float(jnp.mean(evaporation)) * 86400:.0f} mm/day, "
          f"largest q {float(jnp.max(s.Q / s.M)):.3f}, heat through the lid {r['lid']:.0f}; "
          f"nothing left out: {r['drift']:+.3f}")
    print(f"  potential energy of the rain     {column(rain * .5 * p.g * (s.z[1:] + s.z[:-1])):9.2f}")
    print(f"  kinetic energy of the rain       {column(rain * winds(s, m)):9.2f}")
    print("  vapour from the ground, not from the layer's height   "
          f"{float(jnp.mean(evaporation * .5 * p.g * s.z[-2])):.2f}")
    print(f"  vapour at the slab's temperature, not the air's       "
          f"{float(jnp.mean(evaporation * p.cpv * (slab_temperature(s, m, p) - T[-1]))):.2f}")
    print(f"  heat of condensation constant    {column(rain * (p.cpv - p.cc) * (T - 300.)):9.2f}")
    print(f"  enthalpy carried by diffusing vapour: see box.sources; heat returned by the scheme {column(heat):.2f}")
    _, r = budget(m._replace(remainder=False), p, s, b, .5, 400)
    print(f"  the scheme's heat not returned: measured {r['drift']:+.2f}")


def extremes(model):
    print("from dilute to nearly pure vapour, 12^3, 600 s: largest q, rain, energy and mass not accounted for")
    for e0 in (3e2, 3e3, 3e4):
        for dt in (.5, .25, .125):
            hydro = model == "hydrostatic"
            m = Model((12, 12, 12), (8e3, 8e3), surface="slab", scheme="upwind", hydrostatic=hydro)
            p = Params(e0=e0)
            s, b = start(m, p, amplitude=1.)
            first = float(jnp.max(s.Q / s.M))
            s, r = budget(m, p, s, b, dt, round(600 / dt))
            print(f"  dt {dt} e0 {e0:6.0f} Pa hydrostatic={hydro!s:6s} q {first:.3f} "
                  f"{float(jnp.max(s.Q / s.M)):.3f}  rain {r['rain']:6.0f} mm/day  energy {r['drift']:+.1e} W/m2 of "
                  f"{r['lid']:.0f}  mass {r['mass']:.0e}  water {r['water']:.0e}  "
                  f"top of the box {float(jnp.min(s.z[0])):.0f}-{float(jnp.max(s.z[0])):.0f} m")


def slopes():
    """The derivatives of the energy in closed form, which a NumPy model needs, against automatic differentiation."""
    for kind in ("dry", "dilute", "non-dilute"):
        m = Model((6, 5, 8), (8e3, 5e3), dilute=kind == "dilute", moist=kind != "dry")
        p = Params(e0=2e4)
        s, b = rough(m, p)
        _, _, _, auto = tendencies(s, m, p, b)
        pressure, T = thermo(s.M, s.S, s.Q, s.z, m, p)
        q, sigma = s.Q / s.M, s.S / s.M
        _, cp = mixture(q, m, p)
        by_q = p.L0 + 0 * T if m.dilute else T * (
            (p.cpv - p.cpd) * (1 - jnp.log(T / 300.)) + (p.Rv - p.Rd) * jnp.log(pressure / 1e5))
        latent = p.L0 * q if m.dilute else 0.
        by_M = winds(s, m) + .5 * p.g * (s.z[1:] + s.z[:-1]) + cp * T + latent - T * sigma - q * by_q
        mass = jnp.concatenate([.5 * s.M[:1], .5 * (s.M[1:] + s.M[:-1])])
        above = jnp.concatenate([jnp.full_like(T[:1], p.p_top), pressure[:-1]])
        by_z = p.g * mass + above - pressure
        print(f"  {kind:11s}" + " ".join(f"{float(jnp.max(abs(x - y)) / jnp.max(abs(y))):.0e}" for x, y in zip(
            (by_M, T, by_q, by_z), (auto[0], auto[1], auto[2], auto[3][:-1]))))


def closed():
    """Insulated lid, slab below: nothing enters or leaves. Changes over 1200 s, steps of 1/2 and 1/4 s."""
    for hydro in (True, False):
        m = Model((12, 12, 12), (8e3, 8e3), surface="slab", scheme="upwind", hydrostatic=hydro, lid="insulated")
        p = Params(e0=1e4)
        for dt in (.5, .25):
            s, b = start(m, p, amplitude=1.)
            E0 = float(total_energy(s, m, p))
            y, r = budget(m, p, s, b, dt, round(1200 / dt))
            print(f"  hydrostatic={hydro!s:6s} dt {dt}  energy {r['drift']:+.1e} W/m2, "
                  f"{r['drift'] * 1200 / E0:+.0e} of the whole;  mass {r['mass']:+.0e} water {r['water']:+.0e} kg/m2; "
                  f"evaporation {r['evaporation']:.0f} mm/day; slab "
                  f"{float(jnp.mean(slab_temperature(y, m, p))) - 320:+.2f} K", flush=True)


if __name__ == "__main__":
    {"space": space, "order": order, "boussinesq": to_boussinesq, "dilute": to_dilute, "mistakes": mistakes,
     "extremes": extremes, "cost": cost, "slopes": slopes, "closed": closed}[sys.argv[1]](*sys.argv[2:])
