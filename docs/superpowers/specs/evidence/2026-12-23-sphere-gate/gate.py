"""The numbers in docs/sphere_gate.md. Run with PYTHONPATH at the repository root; each command takes about a minute or
less on one core, so several can run side by side.

    python gate.py budgets                    1  energy and angular momentum on rough states
    python gate.py accuracy                   2  tendencies of flow across the poles
    python gate.py polar_heat                 2  3-D: false heating next to the poles
    python gate.py three_d                    2  3-D: both budgets with the ring sum and the filter
    python gate.py general 32                 2  3-D: general smooth flow across the poles; rows
    python gate.py time_step Earth            3  the step the filter allows; also HD
    python gate.py entropy_step               3  3-D: the step that entropy alone allows, with either filter
    python gate.py filter_heat                3  3-D: heat that makes up for the filter
    python gate.py run_3d                     3  3-D: five days across the poles, with and without the filter
    python gate.py noise 1 am flux 0          4  100 undamped or upwind days: spin / Earth's, form, filter, upwind
    python gate.py hot_jupiter flux 1 1       4  transonic flow: filter, upwind, divisor of the time step
    python gate.py growth 24                  5  growth rates in thin layers; rows
    python gate.py thin                       5  the same in time
    python gate.py growth_3d 10 30            5  3-D growth rates; layers, wind"""

import sys
from pathlib import Path

import numpy as np

import sphere as sp

HERE = Path(__file__).resolve().parent
sys.path += [str(HERE.parent / "2026-12-23-discrete-budgets"), str(HERE.parent / "2026-12-23-horizontal-grids")]

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import measure  # noqa: E402
import run as run3d  # noqa: E402
import scheme as s3  # noqa: E402

DAY, AXIS = 86400., np.array([1., 0., 0.])


# ------------------------------------------------------------------ shallow water


def rough(form, filtered="none", n=24, **options):
    k = np.random.default_rng(1)
    model = sp.Sphere(n, 1., 1., 1., form, filtered, b=.2 * k.random((n, 1)), **options)
    h, u, v = 1 + .3 * k.random((n, 2 * n)), k.standard_normal((n, 2 * n)), k.standard_normal((n - 1, 2 * n))
    return model, model.pack(h, u, v)


def budgets():
    print("d/dt of energy and angular momentum over the sizes of their parts; random numbers in every cell")
    cases = [(form, dict(filtered=f)) for form in ("am", "energy") for f in ("none", "wind", "flux")]
    for form, options in cases + [("am", dict(third="weighted")), ("am", dict(polar=False))]:
        model, y = rough(form, **options)
        y_t = model.tendency(y)
        print(f"{form:7s}{str(options):26s} energy {sp.rate(model.energy, y, y_t):+.0e}   "
              f"angular momentum {sp.rate(model.angular_momentum, y, y_t):+.0e}")


def pole_errors(n, seed, form="am", **options):
    """Largest and rms errors of du/dt and dv/dt on the unit sphere, as measure.pole_errors. seed None: steady flow at
    speed 1 over the poles, whose exact tendency is 0."""
    omega, g = (0. if seed is None else 1.), 3.
    model = sp.Sphere(n, 1., omega, g, form, nlon=2 * n - 1, **options)

    def exact(x):
        if seed is None:
            return np.cross(AXIS, x), 0 * x
        w, w_t = measure.smooth_wind(x, seed)
        return w, w_t - 2 * omega * x[..., 2:] * np.cross(x, w) - .1 * g * sp.waves(x, seed + 2000)[1]

    def depth(x):
        return 5 - .5 * (x @ AXIS)**2 / g if seed is None else 1 + .1 * sp.waves(x, seed + 2000)[0]

    y = sp.sample(model, lambda x: exact(x)[0], depth)
    u_t, v_t = jax.jvp(model.unpack, (y,), (model.tendency(y),))[1][1:]
    x_u, east, _ = sp.points(model.rows, model.lon - .5 * model.dlam)
    x_v, _, north = sp.points(model.edges[1:-1], model.lon)
    errors = np.asarray(u_t) - (exact(x_u)[1] * east).sum(-1), np.asarray(v_t) - (exact(x_v)[1] * north).sum(-1)
    weights = np.cos(model.rows), np.cos(model.edges[1:-1])
    rms = [np.sqrt(np.average((e**2).mean(1), weights=w)) for e, w in zip(errors, weights)]
    return [abs(e).max() for e in errors] + rms


def accuracy():
    schemes = (("ring sum", {}), ("v^2 by edge length", dict(third="weighted")), ("plain", dict(polar=False)),
               ("vector-invariant", dict(form="energy")))
    flows = ("steady flow over the poles", [None]), ("smooth random flows with rotation, rms of 4", range(4))
    for title, seeds in flows:
        print(f"{title}: largest error of du/dt, dv/dt; rms error of du/dt, dv/dt")
        for name, options in schemes:
            for n in (32, 64, 128):
                e = np.sqrt(np.mean([np.square(pole_errors(n, seed, **options)) for seed in seeds], 0))
                print(f"  {name:20s}{n:4d} rows " + "".join(f"{q:9.1e}" for q in e))


def time_step(planet):
    from scipy.sparse.linalg import LinearOperator, eigs

    r, c, winds = {"Earth": (6.371e6, 300., (0., 20., 60.)), "HD": (9.44e7, 2400., (0., 500., 2000.))}[planet]
    print(f"{planet}, waves of {c:.0f} m/s, steady flow at W over the poles: largest stable RK3 step in s")
    for form, filtered in (("am", "wind"), ("am", "tendencies"), ("am", "flux"), ("energy", "flux")):
        for W in winds:
            line = f"  {form:7s}filter on the {filtered:10s} W ={W:5.0f} m/s:"
            for n in (24, 48, 96):
                model = sp.Sphere(n, r, 0., 1., form, filtered)
                y = sp.sample(model, lambda x: W * np.cross(AXIS, x),
                              lambda x: c**2 - .5 * W**2 * ((x @ AXIS)**2 - 1 / 3))
                linear = jax.jit(jax.linearize(model.tendency, y)[1])
                scale = [model.area * c, model.area * c**2 * model.R if form == "am" else 1., 1.]
                cuts = np.cumsum([q.size for q in y])

                def apply(x):
                    pieces = zip(np.split(x, cuts[:-1]), y, scale)
                    parts = [jnp.asarray(q.reshape(like.shape) * s) for q, like, s in pieces]
                    return np.concatenate([np.ravel(q / s) for q, s in zip(linear(tuple(parts)), scale)])

                operator = LinearOperator((cuts[-1],) * 2, apply, dtype=float)
                fastest = abs(eigs(operator, k=2, which="LM", tol=1e-3, ncv=40, return_eigenvectors=False)).max()
                line += f"  {n} rows {3**.5 / fastest:6.0f}"
            print(line, flush=True)
    estimate = "  ".join(f"{n} rows {3**.5 * r * np.pi**2 / (2 * n**2 * winds[-1]):6.0f}" for n in (24, 48, 96))
    print(f"  sqrt(3) a dphi dlam / 2W at the largest W:             {estimate}")


def zonal_noise(u, n):
    """Share of the variance of u, equatorward of 60 degrees, in zonal waves shorter than three cells."""
    power = abs(np.fft.rfft(np.asarray(u)[n // 6:-(n // 6)], axis=1))[:, 1:]**2
    return power[:, 2 * n // 3:].sum() / power.sum()


def noise(spin, form, filtered, upwind, across="spin", n=32, days=100):
    U = eddy = 30.
    r, omega, c = 6.371e6, 7.292e-5 * float(spin), 300.
    rows = -np.pi / 2 + (np.arange(n) + .5) * np.pi / n
    b = -(r * omega * U + .5 * U**2) / 9.81 * np.sin(rows)[:, None]**2
    model = sp.Sphere(n, r, omega, 9.81, form, filtered, upwind=float(upwind), b=b, across=across)
    y = sp.sample(model, lambda x: U * np.cross([0., 0., 1.], x) + eddy * sp.eddies(x, 1, 8.),
                  lambda x: c**2 / 9.81 + 0 * x[..., 0])
    steps = int(np.ceil(days * DAY / 330))
    end, lowest = sp.rk3(model, days * DAY / steps, steps)(y)
    name = f"spin {spin}, {form}, filter on the {filtered}, upwind {upwind} on {across}, {n} rows"
    if not float(lowest) > 0:
        return print(f"{name}: failed")
    (K, P), (K_e, P_e) = model.energy(y), model.energy(end)
    L, L_e = model.angular_momentum(y), model.angular_momentum(end)
    u, v = model.unpack(end)[1:]
    enstrophy, wind = model.enstrophy(end) / model.enstrophy(y), max(float(abs(q).max()) for q in (u, v))
    print(f"{name}: energy {float(K_e + P_e - K - P) / float(K):+.1e} of the kinetic, angular momentum "
          f"{float(sum(L_e) - sum(L)) / float(L[0]):+.0e}, enstrophy x {float(enstrophy):.2f}, "
          f"short waves {zonal_noise(u, n):.3f}, largest wind {wind:.0f}")


def hot_jupiter(filtered, upwind, divisor, across="spin"):
    """measure.strong() of the horizontal grids: HD 209458b, eddies of 1500 m/s, 36 rows, 10 days, 5 initial states."""
    planet = measure.PLANETS["HD 209458b"]
    a, omega, c, rigid, eddy = planet
    model = sp.Sphere(36, a, omega, c**2, "am", filtered, upwind=float(upwind), across=across)
    dt = np.sqrt(4 * np.pi / 2592) * a / 2.8 / (c + rigid + 2 * eddy) / float(divisor)
    steps = int(np.ceil(DAY / 4 / dt))
    quarter_day, days = sp.rk3(model, DAY / 4 / steps, steps), []
    for seed in range(5):
        y = sp.sample(model, lambda x: measure.wind(x, planet, seed),
                      lambda x: measure.thickness(x, planet, seed, .02, True))
        start, day = model.energy(y), 0.
        while day < 10:
            y, lowest = quarter_day(y)
            day += .25
            if not float(lowest) > 0:
                days.append(f"failed by {day:g}")
                break
        else:
            days.append(f"ran, energy {float((sum(model.energy(y)) - sum(start)) / start[0]):+.0e}")
    print(f"filter on the {filtered}, upwind {upwind} on {across}, step {DAY / 4 / steps:.0f} s: " + "; ".join(days))


FORMS = (("angular momentum", {}), ("vector-inv. energy, plain corner", dict(form="energy", corner="plain")),
         ("vector-inv. energy, area corner", dict(form="energy")),
         ("vector-inv. enstrophy, area corner", dict(form="enstrophy")))


def growth(n):
    print(f"Earth, {n} rows, no filter: largest growth rate per day; the exact answer is 0")
    for name, options in FORMS:
        for U in (30., 60.):
            rates = [sp.growth_rate(*sp.thin_layer(int(n), U, depth, **options)) for depth in (1000., 100., 10., 1.)]
            print(f"  {name:35s} U = {U:.0f} m/s, depth 1000, 100, 10, 1 m: " + " ".join(f"{q:8.1e}" for q in rates),
                  flush=True)


def thin():
    print("eddies of 0.1 m/s on 30 m/s, waves of 10 m/s, 32 rows: rms wind of the eddies every 10 days, m/s")
    for name, options in FORMS:
        model, y = sp.thin_layer(32, 30., 100 / 9.81, filtered="wind", wind=lambda x: .1 * sp.eddies(x, 1, 8.),
                                 **options)
        rows, edges = np.cos(model.rows), np.cos(model.edges[1:-1])
        ten_days, sizes = sp.rk3(model, 720., 1200), []
        for block in range(7):
            u, v = [np.asarray(q) for q in model.unpack(y)[1:]]
            sizes.append(np.sqrt(np.average(((u - 30 * rows[:, None])**2).mean(1), weights=rows)
                                 + np.average((v**2).mean(1), weights=edges)))
            y = ten_days(y)[0] if block < 6 else y
        print(f"  {name:35s}" + " ".join(f"{q:6.3f}" for q in sizes), flush=True)


# ------------------------------------------------------------------ three dimensions


def longitude_filter(g):
    grid = sp.LatLonGrid.from_latitudes(np.degrees(g.phi), g.shape[2], radius=1.)
    return lambda q: sp.polar_filter(q, grid)


def entropy_step():
    """Winds, mass and heights are held in steady flow over the poles, so only the entropy equation is tested."""
    from scipy.sparse.linalg import LinearOperator, eigs

    print("3-D, 3 layers, steady flow over the poles: largest stable RK3 step in s of the entropy equation alone")
    for ny, W in ((48, 30.), (48, 60.), (96, 60.)):
        p, g = s3.EARTH._replace(Omega=0., deep=False), s3.Grid(2 * ny, ny, 3, weighted=False)
        x = sp.points(g.phi, g.lam)[0]
        x_u, east, _ = sp.points(g.phi, g.lam + .5 * g.dlam)
        x_v, _, north = sp.points(.5 * (g.phi[1:] + g.phi[:-1]), g.lam)
        u, v = [np.stack([(W * np.cross(AXIS, q) * e).sum(-1)] * 3) for q, e in ((x_u, east), (x_v, north))]
        ground = 1e5 * np.exp(.5 * W**2 * (1 - (x @ AXIS)**2) / (p.Rg * p.T_ref))
        A, B, M, S, z, b = s3.state(u, v, np.full(g.shape, p.T_ref), ground, np.zeros(g.shape[1:]), g, p)
        line = f"  {ny} rows, {W:.0f} m/s: sqrt(3) a dphi dlam / 2W {3**.5 * p.a * (np.pi / ny)**2 / 2 / W:4.0f}"
        for name, options in (("no filter", {}), ("on the wind", dict(smooth=longitude_filter(g))),
                              ("on the flux", dict(polar=longitude_filter(g)))):
            def transport(S):
                t = s3.tendencies(A, B, M, S, z, None, g, p, b, repairs="123", **options)
                return t["S"] - t["heat"] / s3.thermo(M, S, z, g, p)[1]

            linear = jax.jit(jax.linearize(transport, S)[1])
            operator = LinearOperator((S.size,) * 2, dtype=float,
                                      matvec=lambda q: np.ravel(linear(q.reshape(S.shape) * M) / M))
            fastest = abs(eigs(operator, k=2, which="LM", tol=1e-3, ncv=40, return_eigenvectors=False)).max()
            line += f"   {name} {3**.5 / fastest:4.0f}"
        print(line, flush=True)


def polar_heat():
    print("3-D, steady flow at 30 m/s over the poles, 24 layers. Exact tendencies and heating are 0")
    print("largest dv/dt, du/dt in U^2/a; largest returned heat in K/day; W^3/(a dphi c_p) 2/(3 sqrt 3) in K/day")
    for name, weighted, repairs in (("v^2 by edge length", True, "12"), ("ring sum", False, "123")):
        for ny in (16, 32, 64):
            p, U, g, (A, B, M, S, z, b) = run3d.rigid(ny, 24, weighted)
            t = s3.tendencies(A, B, M, S, z, None, g, p, b, repairs=repairs)
            heat = float(abs(t["heat"] / M).max()) / p.cp * DAY
            v_t, u_t = float(abs(t["B"]).max()) / U**2, float(abs(t["A"] / g.cos).max()) / U**2
            formula = U**3 / (p.a * g.dphi * p.cp) * 2 / 27**.5 * DAY
            print(f"  {name:20s}{ny:3d} rows: {v_t:.4f} {u_t:.4f}   {heat:.4f}   {formula:.4f}")


def three_d():
    print("3-D, ring sum, rough states over terrain: largest of 16 cases (Earth, Titan; deep, shallow; hydrostatic or")
    print("not; centred, upwind) of |dE/dt| and |dL/dt - mountain torque| over the sum of absolute terms")
    for filtered in (False, True):
        worst = np.zeros(2)
        options = dict(repairs="123", polar=longitude_filter(s3.Grid(12, 8, 5)) if filtered else None)
        for planet in (s3.EARTH, s3.TITAN):
            for deep in (True, False):
                g, p, k = s3.Grid(12, 8, 5, weighted=False), planet._replace(deep=deep), np.random.default_rng(3)
                A, B, M, S, z, b = s3.rough_state(g, p)
                w, dz = [jnp.asarray(q * k.standard_normal(g.shape)) for q in (5, 50)]
                for heights, wind in ((z, None), (z.at[:-1].add(dz), w)):
                    for values in ("centred", "upwind"):
                        d = s3.derivatives(A, B, M, S, heights, wind, g, p)
                        t = s3.tendencies(A, B, M, S, heights, wind, g, p, b, tracer=values, momentum=values, **options)
                        terms = [d[0] * t["A"], d[1] * t["B"], d[2] * t["M"], d[3] * t["S"]]
                        if wind is not None:
                            terms += [d[4][:-1] * t["z"], s3.interface_mass(M) * w * t["w"]]
                        energy = sum(jnp.sum(q) for q in terms) / sum(jnp.sum(abs(q)) for q in terms)
                        torque = (jnp.sum(t["MA"]) - t["mountain_torque"]) / jnp.sum(abs(t["MA"]))
                        worst = np.maximum(worst, [abs(float(energy)), abs(float(torque))])
        print(f"  filter {'on ' if filtered else 'off'}: {worst[0]:.0e} {worst[1]:.0e}")


def general(rows):
    """horizontal_limit.main with the ring sum added: errors against the exact horizontal limit."""
    import horizontal_limit as limit

    ny, NZ, SHARES = int(rows), limit.NZ, limit.SHARES
    print("3-D, general smooth flow across the poles: error in 1e-4 m/s2, largest (row from the pole) and rms")
    for planet, deep in (("still", False), ("Earth", True), ("Titan", True)):
        p = {"Earth": s3.EARTH, "Titan": s3.TITAN, "still": s3.EARTH._replace(Omega=0.)}[planet]._replace(deep=deep)
        g = s3.Grid(2 * ny, ny, NZ)
        half, edge = g.lam + np.pi / (2 * ny), .5 * (g.phi[1:] + g.phi[:-1])

        def on_grid(function, lam, phi, p=p):
            return limit.on_grid(lambda x, y: function(x, y, p), lam, phi)

        A, B = on_grid(limit.column, half, g.phi)[0], on_grid(limit.column, g.lam, edge)[1]
        _, _, m, S, heights = on_grid(limit.column, g.lam, g.phi)
        A_t, B_t = on_grid(limit.exact, half, g.phi)[0], on_grid(limit.exact, g.lam, edge)[1]
        for name, weighted, repairs in (("v^2 by edge length", True, "12"), ("ring sum", False, "123")):
            g = s3.Grid(2 * ny, ny, NZ, weighted)
            M = m * g.area
            z = s3.hydrostatic_heights(A, B, M, S * g.area, heights, g, p, 4)
            t = s3.tendencies(A, B, M, S * g.area, z, None, g, p, SHARES, repairs=repairs)
            limit.show(f"{planet} {'deep' if deep else 'shallow'} {ny:3d} rows, {name:20s}",
                       (("u", (t["A"] - A_t) / (p.a * g.cos), g.cos),
                        ("v", (t["B"] - B_t) / p.a, np.cos(edge)[:, None])))


def across_the_poles(ny, nz, weighted=False):
    """Earth, shallow: 30 m/s over the poles, eddies of 10 m/s, temperature waves of 1 %, all smooth on the sphere."""
    p, g = s3.EARTH._replace(deep=False), s3.Grid(2 * ny, ny, nz, weighted)
    x = sp.points(g.phi, g.lam)[0]
    x_u, east, _ = sp.points(g.phi, g.lam + .5 * g.dlam)
    x_v, _, north = sp.points(.5 * (g.phi[1:] + g.phi[:-1]), g.lam)

    def wind(x, k):
        return 30 * np.cross(AXIS, x) + 10 * sp.eddies(x, 10 + k, 4., 6)

    u = np.stack([(wind(x_u, k) * east).sum(-1) for k in range(nz)])
    v = np.stack([(wind(x_v, k) * north).sum(-1) for k in range(nz)])
    T = p.T_ref * (1 + .01 * np.stack([sp.waves(x, 50 + k)[0] for k in range(nz)]))
    return p, g, s3.state(u, v, T, 1e5 * (1 + .005 * sp.waves(x, 99)[0]), np.zeros(g.shape[1:]), g, p)


def filter_heat():
    print("3-D, smooth flow at 30 m/s over the poles with eddies, 6 layers: returned heat in K/day")
    print("largest in the row next to a pole, largest poleward of 45, largest equatorward of 45, rms over the globe")
    cases = (("v^2 by edge length", True, "12", False), ("ring sum", False, "123", False),
             ("ring sum, filter", False, "123", True))
    for name, weighted, repairs, filtered in cases:
        for ny in (16, 32, 64):
            p, g, (A, B, M, S, z, b) = across_the_poles(ny, 6, weighted)
            polar = longitude_filter(g) if filtered else None
            t = s3.tendencies(A, B, M, S, z, None, g, p, b, repairs=repairs, polar=polar)
            heat, high = np.asarray(t["heat"] / M) / p.cp * DAY, abs(g.phi) > np.pi / 4
            rms = np.sqrt(np.average((heat**2).mean((0, 2)), weights=np.cos(g.phi)))
            cap = heat[:, high & (abs(g.phi) < abs(g.phi).max() - 1e-9)]
            print(f"  {name:20s}{ny:3d} rows: {abs(heat[:, sp.ENDS]).max():7.2f} {abs(cap).max():7.2f} "
                  f"{abs(heat[:, ~high]).max():7.2f}   {rms:.3f}")


def run_3d(ny=16, days=5):
    print(f"3-D, the same flow for {days} days on {ny} rows, no damping")
    p, g, (A, B, M, S, z, b) = across_the_poles(ny, 6)
    y = (.5 * (M + s3.east(M)) * A, B, M, S)
    wind = float(jnp.sum(y[0] - .5 * (M + s3.east(M)) * p.Omega * (p.a * g.cos)**2))
    polar, start, area = longitude_filter(g), run3d.total_energy(y, z, g, p), float(jnp.sum(g.area)) * 2 * ny
    for name, polar, dt in (("filter", polar, 900.), ("filter", polar, 450.), ("no filter", None, 900.)):
        end, z_end = run3d.rk3(y, z, g, p, b, dt, int(days * DAY / dt), repairs="123", polar=polar)
        energy = (run3d.total_energy(end, z_end, g, p) - start) / area / days / DAY
        change = float(jnp.sum(end[0] - y[0])) / wind
        print(f"  {name:10s} step {dt:.0f} s: energy {energy:+.1e} W/m2, angular momentum {change:+.0e} of the winds', "
              f"largest v {float(abs(end[1]).max()) / p.a:.0f} m/s", flush=True)


def growth_3d(layers, wind, ny=12):
    """Growth rates on an isothermal hydrostatic atmosphere in rigid zonal rotation, neutral in the exact equations."""
    nz, U, nx, ny, p = int(layers), float(wind), 2 * int(ny), int(ny), s3.EARTH._replace(deep=False)
    print(f"3-D, {nz} layers, {ny} rows, U = {U:.0f} m/s: largest growth rate per day; the exact answer is 0")
    for name, vector in (("angular momentum", False), ("vector-invariant", True)):
        g = s3.Grid(nx, ny, nz, weighted=vector)
        slope = (p.Omega * U * p.a + .5 * U**2) / (p.Rg * p.T_ref)
        ground = 1e5 * np.exp(-slope * np.sin(g.phi)[:, None]**2) * np.ones((ny, nx))
        A, B, M, S, z, b = s3.state(U * g.cos * np.ones(g.shape), np.zeros((nz, ny - 1, nx)), np.full(g.shape, p.T_ref),
                                    ground, np.zeros((ny, nx)), g, p)

        def rates(y):
            heights = s3.hydrostatic_heights(*y, z, g, p, 3)
            t = (s3.vector_invariant(*y, heights, g, p, b) if vector else
                 s3.tendencies(*y, heights, None, g, p, b, repairs="123"))
            return t["A"], t["B"], t["M"], t["S"]

        def with_entropy(s):
            return A, B, M, M * jnp.broadcast_to(s.reshape(nz, ny, 1), M.shape)

        def unbalanced(s):
            return rates(with_entropy(s))[1][..., 0].ravel()

        s = (S / M)[..., 0].ravel()                                  # least change of entropy that balances all layers
        for _ in range(4):
            s = s - jnp.linalg.lstsq(jax.jacfwd(unbalanced)(s), unbalanced(s), rcond=1e-10)[0]
        y = with_entropy(s)
        mass = np.asarray(M[..., :1]) / 300
        scale = [p.a * g.cos * np.ones((nz, ny, 1)), p.a * np.ones((nz, ny - 1, 1)), mass, mass * p.cp]
        cuts, linear = np.cumsum([0] + [q.size for q in scale]), jax.linearize(rates, y)[1]

        def column(i):
            parts = [jnp.zeros((q.size, nx)).at[:, 0].set(jnp.arange(q.size) == i - cut) for q, cut in zip(scale, cuts)]
            d = linear(tuple(q.reshape(s.shape[:2] + (nx,)) * s for q, s in zip(parts, scale)))
            return jnp.concatenate([(q / s).reshape(-1, nx) for q, s in zip(d, scale)])

        many = jax.jit(jax.vmap(column))
        response = np.concatenate([np.asarray(many(jnp.arange(i, i + 32))) for i in range(0, cuts[-1], 32)])[:cuts[-1]]
        matrices = np.moveaxis(np.fft.rfft(np.swapaxes(response, 0, 1), axis=-1), -1, 0)
        print(f"  {name:18s}{np.linalg.eigvals(matrices).real.max() * DAY:8.1e}", flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
