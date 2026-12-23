"""Checks of lattice.py.

    python lattice_runs.py budgets       # energy, mass, water and momentum in space, squares and hexagons
    python lattice_runs.py entropy       # the entropy budget term by term, against Pauluis and Held's (2002) formulas
    python lattice_runs.py isotropy      # wave speed by direction on both grids
    python lattice_runs.py equilibrium   # their two-dimensional radiative-convective equilibrium, without viscosity
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

import lattice as L
from box import vapour_pressure


def random_state(m, c, wind=8.):
    return L.start(m, L.Params(), c, (8, 6, 6), noise=2., rain=2e-3, wind=wind, humid=.9)


def rates(s, m, p, c, b):
    rate, exchange, production, energy_in = L.tendencies(s, m, p, c, b)
    if m.hydrostatic:
        s = s._replace(z=L.heights(s.M, s.S, s.Q, s.P, p))
    names = ("M", "S", "Q", "P", "z", "u", "w")
    values = [getattr(s, n) for n in names]
    slopes = jax.grad(L.energy, argnums=tuple(range(7)))(*values, m, p)
    terms = [np.asarray(d * getattr(rate, n)) for d, n in zip(slopes, names)]
    return rate, terms, exchange, production, energy_in


def budgets():
    print("rates of change over the summed size of their terms; sources off except none\n"
          "grid      model          faces     energy    mass      water     momentum (each direction)")
    quiet = L.Physics(fall=0., tau=1e30, evaporation=0., exchange=0., tau_rad=1e30)
    worst = 0.
    for name, make in (("squares", L.squares), ("hexagons", L.hexagons)):
        for hydrostatic in (True, False):
            for scheme in ("centred", "upwind"):
                m = L.Setup(make(1000.), hydrostatic, scheme)
                s, p, b = random_state(m, quiet)
                rate, terms, *_ = rates(s, m, p, quiet, b)
                E = sum(t.sum() for t in terms) / sum(abs(t).sum() for t in terms)
                mass = float(rate.M.sum() / abs(rate.M).sum())
                water = float((rate.Q + rate.P).sum() / abs(rate.Q).sum())
                momentum = []
                for u, u_t, a in zip(s.u, rate.u, m.lattice.shifts):
                    M_a, M_t = .5 * (s.M + L.behind(s.M, a)), .5 * (rate.M + L.behind(rate.M, a))
                    d = M_a * u_t + u * M_t
                    momentum.append(float(d.sum() / abs(d).sum()))
                worst = max(worst, abs(E), abs(mass), abs(water), *map(abs, momentum))
                print(f"{name:10s}{'hydrostatic' if hydrostatic else 'non-hydrostatic':16s}{scheme:9s}"
                      f"{E:9.0e} {mass:9.0e} {water:9.0e} ", " ".join(f"{q:8.0e}" for q in momentum))
    print(f"worst {worst:.0e}")


def entropy():
    c = L.Physics(mu=20., T_ground=300., exchange=.02)
    for name, make, wind, drops in (("squares", L.squares, 8., False), ("hexagons", L.hexagons, 8., False),
                                    ("hexagons", L.hexagons, 0., False), ("hexagons", L.hexagons, 0., True)):
        m = L.Setup(make(1000.), False, "upwind", viscous=True, drops=drops)
        s, p, b = random_state(m, c, wind)
        rate, terms, exchange, production, energy_in = rates(s, m, p, c, b)
        n = s.M[0].size
        X = jax.grad(lambda *a: jnp.sum(L.entropy(*a, p)), argnums=(0, 1, 2, 3))(s.M, s.S, s.Q, s.P)
        total = sum(float((x * getattr(rate, k)).sum()) for x, k in zip(X, "MSQP")) / n
        split = sum(map(float, exchange.values())) + sum(map(float, production.values()))
        size = sum(abs(float(v)) for d in (exchange, production) for v in d.values())
        E_t, E_in = sum(t.sum() for t in terms) / n, float(sum(energy_in.values()))
        print(f"\n{name}, winds of {wind:.0f} m/s, rain from {'drops.py' if drops else 'two constants'}: dS/dt = {1e3 * total:.6f} mW/m2/K; exchange + production differ by"
              f" {abs(total - split) / size:.0e} of the terms\nenergy: {E_t:.6f} W/m2, brought by the processes {E_in:.6f}")
        pressure, T = L.thermo(s.M, s.S, s.Q, s.P, s.z, p)
        H = L.humidity(s.M, s.Q, s.P, pressure, T, p)
        f = L.processes(s, m, p, c)
        dz = s.z[:-1] - s.z[1:]
        J = np.asarray(s.P * (L.rain_fall(s.P / dz, s.M / dz) if drops else c.fall) / dz)
        T_, up = np.asarray(T), np.asarray(T)[:-1]
        fallen = p.g * J * np.asarray(dz)
        crossing = p.cc * J[:-1] * (up - T_[1:] - T_[1:] * np.log(up / T_[1:])) / T_[1:]
        mid = np.asarray(.5 * p.g * dz)
        drag = ((J * mid) / T_).sum() + (J[:-1] * mid[1:] / T_[1:]).sum()
        e_g, e_1 = vapour_pressure(c.T_ground, L.NotDilute, p), H[-1] * vapour_pressure(T[-1], L.NotDilute, p)
        E = np.asarray(f["evaporation"].Q[-1])
        warm = p.cpv * (c.T_ground - T_[-1] - T_[-1] * np.log(c.T_ground / T_[-1])) / T_[-1]
        lifted = -mid[-1] / T_[-1]
        exact = {
            "condensation": (f["condensation"].P * p.Rv * jnp.log(H)).sum() / n,
            "re-evaporation": -(f["re-evaporation"].Q * p.Rv * jnp.log(H)).sum() / n,
            "falling rain": (drag + crossing.sum()) / n,
            "evaporation": (E * (p.Rv * np.log(np.asarray(e_g / e_1)) + warm + lifted)).sum() / n,
            "sensible heat": (np.asarray(f["sensible heat"].E[-1]) * (1 / T_[-1] - 1 / c.T_ground)).sum() / n}
        print(f"  {'':24s}{'exchange':>12s}{'production':>12s}{'formula':>12s}   mW/m2/K")
        for k in production:
            print(f"  {k:24s}{1e3 * float(exchange.get(k, 0.)):12.4f}{1e3 * float(production[k]):12.4f}"
                  + (f"{1e3 * float(exact[k]):12.4f}" if k in exact else ""))
        print(f"  work of lifting the condensate at the fall speed, g J dz: {fallen.sum() / n:.3f} W/m2")


def isotropy():
    """Speed of short gravity waves over the exact one, by direction, on grids with cells of the same area."""
    print("cells per wavelength   squares: slowest, fastest direction   hexagons: slowest, fastest")
    angle = np.linspace(0, np.pi, 721)
    for n in (4, 6, 8, 16):
        row = []
        for lat in (L.squares(1.), L.hexagons((2 / 3**.5)**.5)):
            k = 2 * np.pi / n
            phases = [k * lat.distance * (x * np.cos(angle) + y * np.sin(angle)) for x, y in lat.normals]
            total = lat.per_area / lat.distance * 4 * sum(np.sin(q / 2)**2 for q in phases)
            row += [np.sqrt(total.min()) / k, np.sqrt(total.max()) / k]
        print(f"{n:12d}" + "".join(f"{q:14.4f}" for q in row))


def equilibrium(days="60", average="20", moist="1", hydrostatic="1", columns="128", levels="40", dt="4",
                scheme="upwind", out=None, drops="1"):
    """Radiative-convective equilibrium in two dimensions, after Pauluis and Held (2002): ground at 298.15 K, relaxation
    to 200 K in 40 days, 2 km between columns. No viscosity: the scheme decides what is dissipated."""
    m = L.Setup(L.slab(2000.), hydrostatic == "1", scheme, moist == "1", drops=drops == "1")
    c = L.Physics(T_ground=298.15)
    s, p, b = L.start(m, L.Params(), c, (int(levels), 1, int(columns)), depth=18e3,
                      lapse=6.5e-3 if m.moist else 9.7e-3, humid=.6, noise=.2)
    dt, block = float(dt), 5
    n = round(block * 86400 / dt)
    kept = []
    print("days | W/m2: sensible, latent, radiation | W/m2, production x 281.3 K: " +
          "condensation+re-evaporation+evaporation+mixing, falling rain, heat returned, friction, sensible | total | "
          "largest wind, w-cloud water")
    for k in range(int(float(days) / block)):
        before = float(jnp.sum(L.entropy(s.M, s.S, s.Q, s.P, p))) / s.M[0].size
        s, (ex, pr, en) = L.run(s, m, p, c, b, dt, n)
        after = float(jnp.sum(L.entropy(s.M, s.S, s.Q, s.P, p))) / s.M[0].size
        ex, pr, en = ({a: float(q) for a, q in d.items()} for d in (ex, pr, en))
        g = {a: 281.3 * q for a, q in pr.items()}
        moistening = sum(g.get(a, 0.) for a in ("condensation", "re-evaporation", "evaporation", "scheme: mixing"))
        row = [en["sensible heat"], en.get("evaporation", 0.) + en.get("falling rain", 0.), en["radiation"],
               moistening, g.get("falling rain", 0.), g["scheme: returned heat"], g["friction"], g["sensible heat"],
               sum(g.values()),
               281.3 * ((after - before) / (n * dt) - sum(ex.values()) - sum(pr.values()))]
        print(f"{(k + 1) * block:4d} " + " ".join(f"{q:8.2f}" for q in row) + f"  {float(abs(s.u).max()):5.1f}", flush=True)
        kept.append(row)
        if not np.isfinite(row).all():
            break
    last = np.mean(kept[-round(float(average) / block):], 0)
    print("mean " + " ".join(f"{q:8.2f}" for q in last))
    if out:
        np.savez(out, rows=np.array(kept), **{a: np.asarray(getattr(s, a)) for a in s._fields})


if __name__ == "__main__":
    {"budgets": budgets, "entropy": entropy, "equilibrium": equilibrium, "isotropy": isotropy}[sys.argv[1]](*sys.argv[2:])
