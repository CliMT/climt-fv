"""The numbers in docs/horizontal_grids.md.

    python measure.py torque      # section 3: spurious torque against resolution
    python measure.py coriolis    # section 3: accuracy of the turning operator N on hexagons
    python measure.py pole        # section 5: accuracy of the latitude-longitude schemes
    python measure.py runs Earth  # section 6: 10-day runs; also Titan and HD 209458b
    python measure.py strong      # section 6: which runs survive transonic flow

Run it with PYTHONPATH at the repository root. NumPy only; each takes less than a minute on four cores."""

import multiprocessing
import sys

import numpy as np

from cgrid_meshes import CGrid, ShallowWater, cubed_sphere, icosahedral
from latlon_schemes import AngularMomentumForm, VectorInvariant

DAY = 86400.
# radius, rotation rate, speed of gravity waves, rigid wind, eddy wind (SI)
PLANETS = {"Earth": (6.371e6, 7.292e-5, 300., 15., 15.),
           "Titan": (2.575e6, 4.56e-6, 200., 80., 20.),
           "HD 209458b": (9.44e7, 2.06e-5, 2400., 1500., 1500.)}


# ------------------------------------------------------------------ smooth random flows


def waves(x, seed):
    """Six plane waves of wavenumber 3 per radius at the points x of the unit sphere: value and gradient."""
    rng = np.random.default_rng(seed)
    k = rng.standard_normal((6, 3))
    k *= 3 / np.linalg.norm(k, axis=1, keepdims=True)
    phase = x @ k.T + 2 * np.pi * rng.random(6)
    return np.sin(phase).sum(-1) / 6**.5, np.cos(phase) @ k / 6**.5


def wind(x, planet, seed):
    """Rigid rotation plus eddies, a tenth of them divergent."""
    rigid, eddy = planet[3:]
    stream, potential = waves(x, seed)[1], waves(x, seed + 1000)[1]
    potential = potential - (potential * x).sum(-1, keepdims=True) * x
    return eddy / 3 * (np.cross(x, stream) + .1 * potential) + rigid * np.cross([0., 0., 1.], x)


def thickness(x, planet, seed, amplitude, balanced):
    """1 plus waves, plus the tilt that balances the rigid wind if ``balanced``."""
    a, omega, c, rigid, _ = planet
    tilt = (2 * a * omega + rigid) * rigid / c**2 if balanced else 0.
    return 1 + tilt * (1 / 6 - .5 * x[..., 2]**2) + amplitude * waves(x, seed + 2000)[0]


def points(lat, lon):
    """Points of a latitude-longitude mesh and the unit vectors east and north there."""
    lat, lon = np.meshgrid(lat, lon, indexing="ij")
    x = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    return x, east, np.cross(x, east)


def on_mesh(grid, planet, seed, amplitude, balanced):
    U = (wind(grid.crossing, planet, seed) * (grid.x[grid.c2] - grid.x[grid.c1])).sum(-1) * grid.r
    return thickness(grid.x, planet, seed, amplitude, balanced), U


def on_latlon(model, planet, seed, amplitude, balanced):
    x = points(model.rows, model.lon)[0]
    xu, east, _ = points(model.rows, model.lon - model.dlam / 2)
    xv, _, north = points(model.edges, model.lon)
    v = (wind(xv, planet, seed) * north).sum(-1)
    v[[0, -1]] = 0.
    return thickness(x, planet, seed, amplitude, balanced), (wind(xu, planet, seed) * east).sum(-1), v


# ------------------------------------------------------------------ torque


def torque():
    print("Spurious torque over relative angular momentum, per Earth day: rms of 8 flows. Last column: rms change of")
    print("the potential-vorticity factor that removes it, over the rms factor.")
    for name, planet in PLANETS.items():
        a, omega, c = planet[:3]
        titles = ("pressure", "planetary", "advection", "total", "change")
        print(f"\n{name:34s}{'cells':>7s}" + "".join(f"{title:>10s}" for title in titles))

        def row(label, cells, cases):
            T = np.array([[*(t.values()), sum(t.values())] for t, _, _ in cases]) / np.array([[m] for _, m, _ in cases])
            rms = np.sqrt((T**2).mean(0)) * DAY
            change = np.sqrt(np.mean([s**2 for _, _, s in cases]))
            print(f"{label:34s}{cells:7d}" + "".join(f"{v:10.1e}" for v in rms) + (f"{change:10.1e}" if change else ""))

        def case(model, state):
            G = model.grid
            q = G.to_pairs((model.f + G.curl(state[1]) / G.corner_area) / G.to_corners(state[0]))
            change = np.sqrt((model.correction(*state)**2).mean() / (q**2).mean())
            return model.torques(*state), model.angular_momentum(*state)[0], change

        meshes = [("hexagonal", icosahedral(n), True) for n in (3, 4, 5)]
        meshes += [("cubed sphere", cubed_sphere(n), True) for n in (10, 20, 41)]
        meshes += [("cubed sphere, M_i not adjusted", cubed_sphere(41), False)]
        for label, mesh, balanced in meshes:
            model = ShallowWater(CGrid(*mesh, r=a, balanced=balanced), omega, c**2)
            row(label, model.grid.n_cells, [case(model, on_mesh(model.grid, planet, s, .1, False)) for s in range(8)])
        for n, weighted in ((18, True), (36, True), (72, True), (72, False)):
            model = VectorInvariant(n, 2 * n, a, omega, c**2, filtered=False, weighted_h=weighted)
            states = [on_latlon(model, planet, s, .1, False) for s in range(8)]
            row("lat-lon" + ("" if weighted else ", h_q as in shallow_water"), 2 * n * n,
                [(model.torques(*s), model.angular_momentum(*s)[0], 0.) for s in states])


def turning_error(level):
    """Hexagons: cells, and largest and rms error of the wind along the edges that N gives for unit rigid rotation about
    a tilted axis."""
    G = CGrid(*icosahedral(level))
    w = np.cross([np.sin(.8), 0., np.cos(.8)], G.crossing)
    across, side = G.x[G.c2] - G.x[G.c1], G.corners[G.v2] - G.corners[G.v1]
    U = (w * across).sum(-1) * G.d / np.linalg.norm(across, axis=1)
    along = (w * side).sum(-1) / np.linalg.norm(side, axis=1)
    error = G.turn(1., G.flux(np.ones(G.n_cells), U)) / G.d - along
    return G.n_cells, np.abs(error).max(), np.sqrt((error**2).mean())


def coriolis():
    print("Turning operator on hexagons: error of the wind along the edges for unit rigid rotation about a tilted axis")
    print(f"{'cells':>7s}{'largest':>10s}{'rms':>10s}")
    for level in (3, 4, 5, 6):
        print("{:7d}{:10.1e}{:10.1e}".format(*turning_error(level)))


# ------------------------------------------------------------------ accuracy at the pole


def smooth_wind(x, seed):
    """A smooth flow with every kind of motion at the poles, and the exact rate at which it advects itself."""
    def wind_at(x):
        stream, potential = waves(x, seed)[1], waves(x, seed + 1000)[1]
        potential = potential - (potential * x).sum(-1, keepdims=True) * x
        return np.cross(x, stream) / 3 + potential / 30 + np.cross([.3, .2, .5], x)

    w, step = wind_at(x), 1e-4
    ahead, behind = (wind_at((x + s * w) / np.linalg.norm(x + s * w, axis=-1, keepdims=True)) for s in (step, -step))
    return w, -(ahead - behind) / (2 * step)


def pole_errors(scheme, n, seed, **options):
    """Largest and rms error of du/dt and dv/dt (u max, v max, u rms, v rms) on the unit sphere. ``seed`` None: steady
    rigid flow over the poles, omega = 0. Otherwise a smooth random flow, omega = 1."""
    omega, g = (0. if seed is None else 1.), 3.
    model = scheme(n, 2 * n - 1, 1., omega, g, filtered=False, **options)
    x = points(model.rows, model.lon)[0]
    axis = np.array([1., 0., 0.])

    def exact(x):
        if seed is None:
            return np.cross(axis, x), np.zeros_like(x)
        w, dw = smooth_wind(x, seed)
        return w, dw - 2 * omega * x[..., 2:] * np.cross(x, w) - .1 * g * waves(x, seed + 2000)[1]

    h = 5 - .5 * (x @ axis)**2 / g if seed is None else 1 + .1 * waves(x, seed + 2000)[0]
    xu, east, _ = points(model.rows, model.lon - model.dlam / 2)
    xv, _, north = points(model.edges, model.lon)
    (wu, du), (wv, dv) = exact(xu), exact(xv)
    v = (wv * north).sum(-1)
    v[[0, -1]] = 0.
    rates = model.tendency(h, (wu * east).sum(-1), v)
    e_u, e_v = rates[1] - (du * east).sum(-1), (rates[2] - (dv * north).sum(-1))[1:-1]
    weights = np.cos(model.rows), np.cos(model.edges)[1:-1]
    return [np.abs(e).max() for e in (e_u, e_v)] + [np.sqrt(np.average((e**2).mean(1), weights=w))
                                                    for e, w in zip((e_u, e_v), weights)]


def pole():
    schemes = [("vector-invariant", VectorInvariant, {}),
               ("angular momentum, plain", AngularMomentumForm, {"polar": False}),
               ("angular momentum", AngularMomentumForm, {})]
    for title, seeds in (("Steady rigid flow over the poles", [None]), ("Smooth random flows, rms over 4", range(4))):
        print(f"{title}: error of the tendency, unit sphere")
        print(f"{'':26s}{'rows':>5s}{'max u':>10s}{'max v':>10s}{'rms u':>10s}{'rms v':>10s}")
        for label, scheme, options in schemes:
            for n in (32, 64, 128):
                errors = np.sqrt(np.mean([np.square(pole_errors(scheme, n, seed, **options)) for seed in seeds], 0))
                print(f"{label:26s}{n:5d}" + "".join(f"{e:10.1e}" for e in errors))


# ------------------------------------------------------------------ runs


def run(job):
    """WS-RK3 without dissipation. Returns the first and last totals, the time step, and the day it failed or None."""
    planet, kind, correct, halve, days, seed = job
    a, omega, c, rigid, eddy = planet
    if kind.startswith("lat-lon"):
        model = (AngularMomentumForm(36, 72, a, omega, c**2) if kind == "lat-lon, ang. mom." else
                 VectorInvariant(36, 72, a, omega, c**2, correct=correct))
        cells, state = 36 * 72, on_latlon(model, planet, seed, .02, True)
    else:
        grid = CGrid(*(icosahedral(4) if kind == "hexagonal" else cubed_sphere(20)), r=a)
        model = ShallowWater(grid, omega, c**2, correct=correct)
        cells, state = grid.n_cells, on_mesh(grid, planet, seed, .02, True)
    packed = hasattr(model, "pack")
    tendency, unpack = (model.packed_tendency, model.unpack) if packed else (model.tendency, lambda *y: y)
    state = model.pack(*state) if packed else state
    dt = np.sqrt(4 * np.pi / cells) * a / 2.8 / (c + rigid + 2 * eddy) / (2 if halve else 1)
    steps = int(np.ceil(days * DAY / dt))
    dt = days * DAY / steps

    def ahead(y, s, f):
        return [q + s * dq for q, dq in zip(y, f)]

    def totals():
        y = unpack(*state)
        return np.array([*model.energy(*y), *model.angular_momentum(*y)])

    start = totals()
    for step in range(steps):
        stage = ahead(state, dt / 3, tendency(*state))
        stage = ahead(state, dt / 2, tendency(*stage))
        state = ahead(state, dt, tendency(*stage))
        if not state[0].min() > 0:
            return start, None, dt, step * dt / DAY
    return start, totals(), dt, None


def runs(name):
    planet = PLANETS[name]
    if name == "HD 209458b":
        planet = (*planet[:4], 500.)             # with 1500 m/s eddies the layer empties: see strong()
    print(f"{name}: 10 days, about 2500 cells, WS-RK3, no dissipation. Changes of energy over the initial kinetic")
    print("energy and of angular momentum over the initial relative one")
    print(f"{'':20s}{'corrected':>10s}{'dt (s)':>8s}{'energy':>10s}{'ang. mom.':>10s}")
    cases = [(kind, correct, False) for kind in ("hexagonal", "cubed sphere", "lat-lon") for correct in (False, True)]
    cases += [("lat-lon, ang. mom.", False, False)]
    if name == "Earth":
        cases += [("hexagonal", True, True), ("lat-lon, ang. mom.", False, True)]
    with multiprocessing.Pool(4) as pool:
        results = pool.map(run, [(planet, *case, 10, 0) for case in cases], 1)
        for (kind, correct, _), (start, end, dt, _) in zip(cases, results):
            change = end - start
            print(f"{kind:20s}{'yes' if correct else 'no':>10s}{dt:8.0f}{change[:2].sum() / start[0]:10.1e}"
                  f"{change[2:].sum() / start[2]:10.1e}")


def strong():
    print("HD 209458b with 1500 m/s eddies: day on which the thickness reaches zero, 5 initial states, 10 days")
    kinds, seeds = ("hexagonal", "lat-lon", "lat-lon, ang. mom."), range(5)
    np.seterr(all="ignore")
    with multiprocessing.Pool(4) as pool:
        jobs = [(PLANETS["HD 209458b"], kind, False, False, 10, seed) for kind in kinds for seed in seeds]
        days = pool.map(run, jobs, 1)
    for k, kind in enumerate(kinds):
        row = ["-" if day is None else f"{day:.1f}" for *_, day in days[5 * k:5 * k + 5]]
        print(f"{kind:20s}" + "".join(f"{day:>6s}" for day in row))


if __name__ == "__main__":
    {"torque": torque, "coriolis": coriolis, "pole": pole, "runs": runs, "strong": strong}[sys.argv[1]](*sys.argv[2:])
