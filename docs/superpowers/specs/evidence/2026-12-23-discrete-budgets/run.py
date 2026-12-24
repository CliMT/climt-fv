"""Checks of scheme.py, each well under a minute. The polar filter is climt_fv's own, so put climt-fv on PYTHONPATH.

    python run.py exact                          both budgets, four models, random rough states over terrain
    python run.py resolution Earth 64 32 30      spurious torque and correction heat in smooth flow: planet, nx, ny, nz
    python run.py step Earth 120 flux centred    one day of RK3: planet, dt, torque, momentum
    python run.py column                         whether the hydrostatic heights are a minimum of the energy
    python run.py pole                           tendencies of steady flow across the poles, plain and repaired
    python run.py crossing 16 3 repaired 1       the same flow for some days: rows, days, "plain", "repaired" or
                                                 "filtered" (repaired, with the polar filter), time step / 120 s"""

import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import scheme as s

PLANETS = {"Earth": s.EARTH, "Titan": s.TITAN}


def polar_filter(g, p):
    from climt_fv.filters import polar_filter as library_filter
    from climt_fv.grids.latlon import LatLonGrid

    ny, nx = g.shape[1:]
    grid = LatLonGrid(g.phi, np.linspace(-np.pi / 2, np.pi / 2, ny + 1), nx, p.a, 1)
    return partial(library_filter, grid=grid, lat_cut=np.deg2rad(40.))


def exact():
    print("relative to the sum of absolute terms; energy also without the returned heat")
    for name, planet in PLANETS.items():
        for deep in (True, False):
            g, p = s.Grid(8, 6, 5), planet._replace(deep=deep)
            A, B, M, S, z, b = s.rough_state(g, p)
            k = np.random.default_rng(3)
            w, dz = [jnp.asarray(q * k.standard_normal(g.shape)) for q in (5, 50)]
            for model, heights, wind in (("hydrostatic", z, None), ("non-hydrostatic", z.at[:-1].add(dz), w)):
                for face, smooth in (("centred", None), ("upwind", None), ("centred", polar_filter(g, p)),
                                     ("upwind", polar_filter(g, p))):
                    d = s.derivatives(A, B, M, S, heights, wind, g, p)
                    t = s.tendencies(A, B, M, S, heights, wind, g, p, b, tracer=face, momentum=face, smooth=smooth)
                    terms = [d[0] * t["A"], d[1] * t["B"], d[2] * t["M"], d[3] * t["S"]]
                    if wind is not None:
                        terms += [d[4][:-1] * t["z"], s.interface_mass(M) * w * t["w"]]
                    size = sum(jnp.sum(jnp.abs(q)) for q in terms)
                    dE, dL = sum(jnp.sum(q) for q in terms) / size, jnp.sum(t["MA"]) - t["mountain_torque"]
                    print(f"{name} deep={deep!s:5s} {model:15s} {face:7s} {'filter' if smooth else '':6s} "
                          f"dE/dt {dE:+.0e}  "
                          f"dL/dt - mountain torque {dL / jnp.sum(jnp.abs(t['MA'])):+.0e}  "
                          f"dE/dt without the heat {-jnp.sum(t['heat']) / size:+.0e}")


def resolution(name, *shape):
    p, shape = PLANETS[name], tuple(int(n) for n in shape)
    g, rows = s.Grid(*shape), []
    print("rms over 4 states. Spurious torque (N/m2), globally | by latitude: vector-invariant; flux form with the "
          "energy's pressure force; flux form. Correction heat: global mean (W/m2), rms over rms adiabatic term")
    area = g.area[:, 0] * shape[0]
    lever = area * p.a * g.cos[:, 0]
    both = jax.jit(partial(s.tendencies, torque="flux"), static_argnums=(6, 7))
    force = jax.jit(partial(s.tendencies, torque="energy"), static_argnums=(6, 7))
    vector = jax.jit(s.vector_invariant_MA, static_argnums=(5, 6))
    for seed in range(1, 5):
        A, B, M, S, z, b = s.smooth_state(g, p, seed)
        t = both(A, B, M, S, z, None, g, p, b)
        forms = [vector(A, B, M, S, z, g, p, t), force(A, B, M, S, z, None, g, p, b)["MA"], t["MA"]]
        lat = [np.asarray(jnp.sum(q, (0, 2))) for q in forms]
        rows.append([q.sum() / lever.sum() for q in lat]
                    + [np.sqrt(np.average(((q - lat[2]) / lever)**2, weights=area)) for q in lat[:2]]
                    + [float(jnp.sum(t["heat"])) / area.sum(),
                       float(jnp.sqrt(jnp.mean(t["heat"]**2) / jnp.mean(t["adiabatic"]**2)))])
    r = np.sqrt(np.mean(np.array(rows)**2, 0))
    print(f"{name} {shape}: {r[0]:.1e} {r[1]:.1e} {r[2]:.0e} | {r[3]:.1e} {r[4]:.1e} | heat {r[5]:.1e}, {r[6]:.1e}")


def column():
    print("lowest eigenvalue of d2H/dz2 over the interface masses, in units of g/H; positive means one stable solution")
    hot_jupiter = s.Planet(9.44e7, 2.06e-5, 9.42, 3780., 13200., 0., 1500.)
    for name, planet in (*PLANETS.items(), ("HD 209458b", hot_jupiter)):
        for depth in (3, 10):                                      # scale heights below the lid
            g, p = s.Grid(1, 2, 60), planet._replace(p_top=1e5 * np.exp(-depth))
            zero = np.zeros(g.shape)
            shares = np.diff(np.exp(np.linspace(-depth, 0, 61))) / (1 - np.exp(-depth))        # equal in ln(p)
            A, B, M, S, z, b = s.state(zero, zero[:, :1], zero + p.T_ref, np.full((2, 1), 1e5), np.zeros((2, 1)), g, p,
                                       shares)

            def of_heights(x):
                return s.energy(A, B, M, S, z.at[:-1, 0, 0].set(x), None, g, p)

            root = np.sqrt(np.asarray(s.interface_mass(M))[:, 0, 0])
            hessian = np.asarray(jax.hessian(of_heights)(z[:-1, 0, 0])) / np.outer(root, root)
            lowest = np.linalg.eigvalsh(hessian)[0] * p.Rg * p.T_ref / p.g0**2
            print(f"{name:11s} {depth:2d} scale heights: {lowest:.2f}")


def rigid(ny, nz, weighted=True):
    """Rigid rotation about an axis in the equatorial plane, no planetary rotation, shallow, isothermal: steady."""
    p, U, g = s.EARTH._replace(Omega=0., deep=False), 30., s.Grid(2 * ny, ny, nz, weighted)
    edge = .5 * (g.phi[1:] + g.phi[:-1])[:, None]
    u = np.broadcast_to(U * np.sin(g.phi[:, None]) * np.cos(g.lam + .5 * g.dlam), g.shape)
    v = np.broadcast_to(-U * np.sin(g.lam) * np.ones_like(edge), (nz, ny - 1, 2 * ny))
    speed2 = U**2 * (np.sin(g.phi[:, None])**2 * np.cos(g.lam)**2 + np.sin(g.lam)**2)
    return p, U, g, s.state(u, v, np.full(g.shape, p.T_ref), 1e5 * np.exp(.5 * speed2 / (p.Rg * p.T_ref)),
                            np.zeros(g.shape[1:]), g, p)


def pole():
    print("steady flow over the poles; largest |dv/dt| and |du/dt| in U^2/a")
    for repairs, weighted, nz in (("", False, 24), ("12", True, 3), ("12", True, 24)):
        for ny in (16, 32, 64):
            p, U, g, (A, B, M, S, z, b) = rigid(ny, nz, weighted)
            t = s.tendencies(A, B, M, S, z, None, g, p, b, repairs=repairs)
            v_t, u_t = np.abs(np.asarray(t["B"])) / U**2, np.abs(np.asarray(t["A"]) / g.cos) / U**2
            name = "repaired" if weighted else "plain"
            print(f"{name:8s} {ny:3d} rows, {nz:2d} layers: v {v_t.max():.3f}, u {u_t.max():.3f}")


def unpack(y):
    return (y[0] / (.5 * (y[2] + s.east(y[2]))),) + tuple(y[1:])


def rk3(y, z, g, p, b, dt, steps, **options):
    def rhs(y, z):
        z = s.hydrostatic_heights(*unpack(y), z, g, p, 2)
        t = s.tendencies(*unpack(y), z, None, g, p, b, **options)
        return (t["MA"], t["B"], t["M"], t["S"]), z

    def one(carry, _):
        y, z = carry
        k, z_new = rhs(y, z)
        for divisor in (3., 2.):
            k, z_new = rhs(jax.tree.map(lambda q, d: q + dt / divisor * d, y, k), z_new)
        return (jax.tree.map(lambda q, d: q + dt * d, y, k), z_new), None

    return jax.lax.scan(one, (y, z), None, length=steps)[0]


def total_energy(y, z, g, p):
    return float(s.energy(*unpack(y), s.hydrostatic_heights(*unpack(y), z, g, p, 5), None, g, p))


def crossing(rows, days, form, factor):
    """The same steady flow, integrated in time without damping."""
    ny, dt = int(rows), 120. * float(factor)
    p, U, g, (A, B, M, S, z, b) = rigid(ny, 3, form != "plain")
    options = dict(repairs="" if form == "plain" else "12", smooth=polar_filter(g, p) if form == "filtered" else None)
    y = now = (.5 * (M + s.east(M)) * A, B, M, S)
    start, line = total_energy(y, z, g, p), f"{ny} rows, {form}, dt={dt:.0f} s: largest error of v / U"
    for day in range(int(days)):
        now, z = rk3(now, z, g, p, b, dt, int(round(86400 / dt)), **options)
        line += f"  day {day + 1}: {float(jnp.max(jnp.abs(now[1] - B))) / p.a / U:.3f}"
    drift = (total_energy(now, z, g, p) - start) / float(jnp.sum(g.area) * 2 * ny) / 86400 / int(days)
    change = float(jnp.sum(now[0] - y[0])) / float(jnp.sum(jnp.abs(y[0])))
    print(line + f"; energy drift {drift:+.0e} W/m2, angular momentum {change:+.0e}")


def step(name, dt, torque, momentum):
    p, g, dt = PLANETS[name], s.Grid(24, 12, 8), float(dt)
    A, B, M, S, z, b = s.smooth_state(g, p, 1)
    mass_u = .5 * (M + s.east(M))
    start = (mass_u * A, B, M, S)
    end, z_end = rk3(start, z, g, p, b, dt, int(round(86400 / dt)), torque=torque, momentum=momentum)
    dE = (total_energy(end, z_end, g, p) - total_energy(start, z, g, p)) / float(jnp.sum(g.area) * 24) / 86400
    wind_part = float(jnp.sum(mass_u * (A - p.Omega * (p.a * g.cos)**2)))
    dL = float(jnp.sum(end[0]) - jnp.sum(start[0]))
    print(f"{name} dt={dt:4.0f} s, torque={torque}, momentum={momentum}: energy drift {dE:+.1e} W/m2, "
          f"angular momentum change {dL / wind_part:+.0e} of the winds'")


if __name__ == "__main__":
    {"exact": exact, "resolution": resolution, "step": step, "column": column, "pole": pole,
     "crossing": crossing}[sys.argv[1]](*sys.argv[2:])
