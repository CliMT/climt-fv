"""Measurements with boussinesq.py. Run: python boussinesq_runs.py growth|rolls|square|drift|moist, or
python boussinesq_runs.py moist_onset LEVELS, or
python boussinesq_runs.py cube hydrostatic|full centred|upwind RAYLEIGH TIMESTEP"""

import sys
import time

import jax.numpy as jnp
import numpy as np
from boussinesq import Model, Params, kinetic, potential, run, start, tendencies
from onset import growth


def growth_rates():
    print("growth rate per free-fall time, Ra = 1e4, no-slip, one wave across the box: model, linear theory")
    for hydro in (False, True):
        for n in (16, 32, 64):
            m = Model((n, 1, n), hydrostatic=hydro)
            p = Params(1e4)
            x = start(m, p, 1e-6, mode=1)
            dt = .1 / n
            x, _, ke = run(x, m, p, dt, 60 * n)
            rate = float(jnp.log(ke[-1] / ke[-1 - 10 * n]) / 2 / (10 * n * dt))
            print(f"  hydrostatic={hydro!s:6s} {n:3d}^2  {rate:.5f}  {growth(1e4, 2 * np.pi, hydrostatic=hydro):.5f}")


def nusselt(terms, p):
    kappa = (p.Ra * p.Pr)**-.5
    return float(terms["heat_in"]) / kappa, 1 + float(terms["work"]) / kappa


def rolls():
    """Steady two-dimensional rolls, wavelength 2 pi/3.117, Pr = 0.71."""
    print("Nu from the plate flux, from the work of buoyancy, from friction; dissipation by the scheme / friction")
    for scheme in ("centred", "upwind"):
        for Ra in (5e3, 1e4, 5e4):
            for n in (16, 32, 64):
                m = Model((n, 1, 2 * n), size=(2 * np.pi / 3.117, 1.), scheme=scheme)
                p = Params(Ra, Pr=.71)
                nu = (p.Pr / Ra)**.5
                dt = min(.4 / n, .15 / n**2 / max(nu, nu / .71))
                x, _, _ = run(start(m, p, .1, mode=1), m, p, dt, int(120 / dt))
                _, t = tendencies(x, m, p)
                kappa = (Ra * p.Pr)**-.5
                print(f"  {scheme:8s} Ra {Ra:7.0f} nz {n:3d}  {nusselt(t, p)[0]:.5f} {nusselt(t, p)[1]:.5f} "
                      f"{1 + float(t['friction']) / kappa:.5f}   {float(t['numerical'] / t['friction']):.2e}"
                      f"   (out - in)/in {float(t['heat_out'] / t['heat_in'] - 1):.1e}")


def square():
    """Steady rolls in a square, Pr = 1, at the resolutions of ``box_runs.py boussinesq``."""
    for hydro, Ra, exact in ((False, 1e4, 2.265632), (True, 2e3, 1.612376)):
        for n in (12, 24, 48):
            m, p = Model((n, 1, n), hydrostatic=hydro), Params(Ra)
            dt = min(.25 / n, .15 / n**2 * Ra**.5)
            x, _, _ = run(start(m, p, .1, mode=1), m, p, dt, int(150 / dt))
            _, t = tendencies(x, m, p)
            print(f"  hydrostatic={hydro!s:6s} Ra {Ra:.0f} {n}^2 Nu {nusselt(t, p)[0]:.4f}  spectral {exact:.4f}")


def moist_onset(n):
    """Critical Rayleigh number of the saturated state at rest: alpha = 3, beta = 1.1, gamma = 0.19, tau = 1e-3, one
    wave of number 2.68, lower plate no-slip, upper free-slip (Oishi and Brown 2025: 1.56e4)."""
    n, rates = int(n), []
    m = Model((n, 1, 2 * n), size=(2 * np.pi / 2.68, 1.), moist=True, slip=(False, True))
    rest = Model((n, 1, 1), moist=True)
    numbers = (1.4e4, 1.8e4)
    for Ra in numbers:
        p = Params(Ra, b_plates=(0., .1), q_plates=(1., np.exp(-3.)), gamma=.19, alpha=3., beta=1.1, tau=1e-3)
        x, _, _ = run(start(rest, p._replace(Ra=1e3), 0.), rest, p._replace(Ra=1e3), 2e-3, 60000)
        x, _, _ = run(x, rest, p, 2e-3, 10000)
        x = [jnp.broadcast_to(a, m.shape) for a in x]
        x_, z_ = (np.arange(2 * n) + .5) / (2 * n), ((np.arange(n) + .5) / n)[:, None, None]
        wave = np.cos(2 * np.pi * x_) * np.sin(np.pi * z_)
        x[3] = x[3] + 1e-8 * wave
        _, _, ke = run(tuple(x), m, p, 2e-3, 30000)
        rates.append(float(jnp.log(ke[-1] / ke[-5001]) / 2 / 10.))
    print(f"  {n} levels, growth rates at Ra {numbers}: " + " ".join(f"{r:+.5f}" for r in rates)
          + f"   zero at Ra = {float(np.interp(0., rates, numbers)):.0f}")


def drift():
    print("a developed flow, then no viscosity or diffusion for half a free-fall time, 24^3")
    for hydro in (False, True):
        m0 = Model((24, 24, 24), hydrostatic=hydro)
        x, _, _ = run(start(m0, Params(1e5), .1, seed=1), m0, Params(1e5), .01, 2500)
        for scheme, same in (("centred", True), ("upwind", True), ("upwind", False)):
            m, p = m0._replace(scheme=scheme, same_face=same), Params(1e30)
            _, t = tendencies(x, m, p)
            closed = abs(float(t["work"] + t["lifted"])) / abs(float(t["work"]))
            row = []
            for dt in (.01, .005, .0025):
                y, total, _ = run(x, m, p, dt, round(.5 / dt))
                change = kinetic(y, m) + potential(y, m) - kinetic(x, m) - potential(x, m)
                row.append(float(change + .5 * total["numerical"]))
            print(f"  hydrostatic={hydro!s:6s} {scheme:8s} same face value {same!s:6s} "
                  f"work + lifted, over work {closed:.1e}"
                  f"   lost by the scheme {.5 * float(total['numerical']):.2e}   "
                  "unexplained change, dt .01 .005 .0025: "
                  + " ".join(f"{r:+.2e}" for r in row))


def cube(hydro, scheme, Ra, dt):
    n, half = 24, 40
    m, p = Model((n, n, n), hydrostatic=hydro, scheme=scheme), Params(Ra)
    t0, kappa = time.time(), Ra**-.5
    N = int(half / dt)
    x, _, _ = run(start(m, p, .05), m, p, dt, N)
    b0 = jnp.mean(x[3])
    x, t, ke = run(x, m, p, dt, N)
    heat_error = float(jnp.mean(x[3]) - b0 - N * dt * (t["heat_in"] - t["heat_out"]))
    div = ((jnp.roll(x[0], -1, -1) - x[0]) + (jnp.roll(x[1], -1, -2) - x[1])
           + jnp.concatenate([x[2][1:], 0 * x[2][:1]]) - x[2]) * n
    print(f"24^3, Ra {Ra:.0e}, means over free-fall times {half}-{2 * half}: hydrostatic={hydro!s:6s} {scheme:8s} "
          f"Nu {float(t['heat_in']) / kappa:.3f} {float(t['heat_out']) / kappa:.3f}"
          f"  1+work {1 + float(t['work']) / kappa:.3f}  1+friction {1 + float(t['friction']) / kappa:.3f}  "
          f"scheme/friction {float(t['numerical'] / t['friction']):+.3f}  KE {float(jnp.mean(ke)):.4f}  "
          f"heat not accounted for {heat_error:.0e}  div {float(jnp.max(jnp.abs(div))):.0e}  {time.time() - t0:.0f} s")


def moist():
    """Vallis, Parker and Tobias (2019): alpha = 3, beta = 1.2, gamma = 0.19, saturated plates, T = 0 and -1 there."""
    alpha, beta, gamma, Ra = 3., 1.2, .19, 1e3
    p = Params(Ra, b_plates=(0., beta - 1), q_plates=(1., np.exp(-alpha)), gamma=gamma, alpha=alpha, beta=beta, tau=.05)
    n = 32
    m = Model((n, 1, 1), moist=True)
    x, t, _ = run(start(m, p, 0.), m, p, .005, 80000)
    z, b, q = (np.arange(n) + .5) / n, np.asarray(x[3])[:, 0, 0], np.asarray(x[4])[:, 0, 0]
    line = gamma * 1. + (beta - 1 + gamma * np.exp(-alpha) - gamma) * z
    print(f"at rest: b + gamma q departs from a straight line by {np.max(abs(b + gamma * q - line)):.1e};",
          "supersaturation", f"{np.max(q / np.exp(alpha * (b - beta * z)) - 1):.3f}")
    print("two-dimensional, Ra = 2e6, free-fall times 150-250; b + gamma q falls with height only for gamma > "
          f"{(beta - 1) / (1 - np.exp(-alpha)):.3f}")
    n, kappa = 24, 2e6**-.5
    for gamma, hydro, scheme, bulk in ((.19, False, "upwind", False), (.38, False, "centred", False),
                                       (.38, False, "upwind", False), (.38, False, "upwind", True)):
        p = p._replace(Ra=2e6, gamma=gamma)
        m = Model((n, 1, 4 * n), size=(4., 1.), moist=True, scheme=scheme, surface_flux=bulk, hydrostatic=hydro)
        dt = .02
        x, _, _ = run(start(m, p, .3), m, p, dt, round(150 / dt))
        y, t, _ = run(x, m, p, dt, round(100 / dt))
        water = float(jnp.mean(y[4] - x[4])) - 100 * float(t["vapour_in"] - t["vapour_out"] - t["rain"])
        static = float(jnp.mean(y[3] - x[3] + gamma * (y[4] - x[4]))) - 100 * float(
            t["heat_in"] - t["heat_out"] + gamma * (t["vapour_in"] - t["vapour_out"]))
        _, now = tendencies(y, m, p)
        print(f"  gamma {gamma} {scheme:8s} bulk={bulk!s:6s} water not accounted for {water:.0e}  "
              f"b + gamma q {static:.0e}  "
              f"rain/kappa {float(t['rain']) / kappa:.2f}  KE {float(kinetic(y, m)):.1e}  scheme/friction "
              f"{float(t['numerical'] / t['friction']):.3f}  work + lifted, over work "
              f"{abs(float((now['work'] + now['lifted']) / now['work'])):.0e}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "cube":
        cube(sys.argv[2] == "hydrostatic", sys.argv[3], float(sys.argv[4]), float(sys.argv[5]))
    elif sys.argv[1] == "moist_onset":
        moist_onset(sys.argv[2])
    else:
        {"growth": growth_rates, "rolls": rolls, "drift": drift, "moist": moist, "square": square}[sys.argv[1]]()
