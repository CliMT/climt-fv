"""Williamson et al. (1992) tests 2, 5 and 6 and the jet of Galewsky et al. (2004), run with the two forms of
../2026-12-23-sphere-gate/sphere.py. Evidence for the design of shallow water on the sphere, not model code.

    python cases.py steady | over_the_pole | mountain | wave | jet    [rows ...] [form, all of FORMS if none]
    python cases.py loss
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "2026-12-23-sphere-gate"))

import numpy as np  # noqa: E402
import sphere  # noqa: E402

A, OMEGA, G, DAY = 6.37122e6, 7.292e-5, 9.80616, 86400.
FORMS = {"am centred": {"form": "am"}, "am upwind": {"form": "am", "upwind": 1.},
         "am upwind wind": {"form": "am", "upwind": 1., "across": "wind"},
         "vi energy": {"form": "energy"}, "vi enstrophy": {"form": "enstrophy"}}


def steps_of(model, depth, days, wind):
    """Steps of 0.8 of the limit of gravity waves and wind at 45 degrees, where the filter starts."""
    d = model.r * model.dphi
    fastest = 2 * np.sqrt(G * depth) * np.sqrt(1 + 2.) / d + wind * np.sqrt(2) / d
    n = int(np.ceil(days * DAY * fastest / (.8 * np.sqrt(3))))
    return days * DAY / n, n


def start(n, form, depth_at, u_at, v_at, *, omega=OMEGA, b=None, filtered="wind"):
    """Point values; ``b`` is the height of the ground."""
    model = sphere.Sphere(n, A, omega, G, filtered=filtered, **FORMS[form])
    lat, lon = np.meshgrid(model.rows, model.lon, indexing="ij")
    if b is not None:
        model.b = b(lat, lon)
    lat_v, lon_v = np.meshgrid(model.edges[1:-1], model.lon, indexing="ij")
    h = depth_at(lat, lon) - (model.b if b is not None else 0.)
    return model, model.pack(h, u_at(lat, lon - .5 * model.dlam), v_at(lat_v, lon_v)), lat, lon


def norms(model, h, exact):
    w = np.asarray(model.area) * np.ones(h.shape)
    e = np.asarray(h) - exact
    return ((w * abs(e)).sum() / (w * abs(exact)).sum(), np.sqrt((w * e**2).sum() / (w * exact**2).sum()),
            abs(e).max() / abs(exact).max())


def budgets(model, y0, y1):
    k0, p0 = map(float, model.energy(y0))
    a0, a1 = float(sum(model.angular_momentum(y0))), float(sum(model.angular_momentum(y1)))
    return (float(sum(model.energy(y1))) - k0 - p0) / k0, (a1 - a0) / abs(float(model.angular_momentum(y0)[0]) + 1e-300)


def steady(rows, days=5, omega=OMEGA, tilt=0., filtered="wind"):
    """Test 2. With ``omega`` = 0 the flow can cross the poles in a model whose Coriolis force is about the grid's axis."""
    u0, gh0 = 2 * np.pi * A / (12 * DAY), 2.94e4
    c, s = np.cos(tilt), np.sin(tilt)

    def depth(lat, lon):
        return (gh0 - (A * omega * u0 + u0**2 / 2) * (np.sin(lat) * c - np.cos(lon) * np.cos(lat) * s)**2) / G

    print(f"test 2, tilt {np.degrees(tilt):.0f}, omega {omega}: l1, l2, linf of h after {days} days")
    for form in FORMS:
        last = None
        for n in rows:
            model, y, lat, lon = start(n, form, depth, lambda p, q: u0 * (np.cos(p) * c + np.cos(q) * np.sin(p) * s),
                                       lambda p, q: -u0 * np.sin(q) * s, omega=omega, filtered=filtered)
            dt, steps = steps_of(model, gh0 / G, days, u0)
            if tilt:                                                 # the wind crosses the cells at the pole
                dt, steps = dt / max(1, dt * 2 * u0 / (1.2 * A * model.dphi * model.dlam)), 0
                steps = int(np.ceil(days * DAY / dt))
                dt = days * DAY / steps
            end, low = sphere.rk3(model, dt, steps)(y)
            e = norms(model, model.unpack(end)[0], depth(lat, lon))
            order = "" if last is None else f"  order {np.log2(last / e[1]):.2f}"
            print(f"  {form:13s} {n:4d} rows  " + "  ".join(f"{q:.2e}" for q in e) + order, flush=True)
            last = e[1]


def mountain(rows, days=15):
    """Test 5: changes of energy (over the kinetic) and angular momentum (over that of the winds), and the smallest h."""
    def height(lat, lon):
        r = np.minimum(np.pi / 9, np.hypot(np.mod(lon, 2 * np.pi) - 1.5 * np.pi, lat - np.pi / 6))
        return 2000 * (1 - r / (np.pi / 9))

    def surface(lat, lon):
        return 5960 - (A * OMEGA * 20 + 200) * np.sin(lat)**2 / G

    print(f"test 5 after {days} days: energy, winds' angular momentum, potential enstrophy, short waves in u; l2 of h+b "
          "against the finest")
    finest = {}
    for form in FORMS:
        ends = []
        for n in rows:
            model, y, lat, lon = start(n, form, surface, lambda p, q: 20 * np.cos(p), lambda p, q: 0 * p, b=height)
            dt, steps = steps_of(model, 5960, days, 40)
            end, low = sphere.rk3(model, dt, steps)(y)
            h, u, _ = model.unpack(end)
            top = np.asarray(h + model.b)
            ends.append((model, top))
            print(f"  {form:13s} {n:4d} rows  {budgets(model, y, end)[0]:+.1e}  {budgets(model, y, end)[1]:+.1e}  "
                  f"{float(model.enstrophy(end) / model.enstrophy(y)) - 1:+.1e}  {short(u):.1e}  {float(low):.0f} m",
                  flush=True)
        finest[form] = ends[-1]
        for model, top in ends[:-1]:
            print(f"    {model.n} rows against {ends[-1][0].n}: l2 {norms(model, top, coarse(ends[-1][1], model.n))[1]:.2e}")
    if "vi energy" in finest:
        for form, (model, top) in finest.items():
            print(f"  finest {form} against vi energy: l2 {norms(model, top, finest['vi energy'][1])[1]:.2e}")


def coarse(q, n):
    """Values at the centres of the coarse cells. Columns sit at i dlam, so those coincide; rows are averaged in pairs."""
    while q.shape[0] > n:
        q = .5 * (q[::2] + q[1::2])[:, ::2]
    return q


def short(u):
    """Share of the variance of u in zonal waves shorter than three cells, equatorward of 60 degrees."""
    u = np.asarray(u)
    n = u.shape[0]
    power = abs(np.fft.rfft(u[n // 6:-(n // 6)], axis=1))**2
    return power[:, u.shape[1] // 3:].sum() / power[:, 1:].sum()


def wave(rows, days=14):
    """Test 6, the Rossby-Haurwitz wave 4: budgets, and how much of the wave is still in wavenumber 4."""
    w = 7.848e-6

    def u(p, q):
        c = np.cos(p)
        return A * w * c + A * w * c**3 * (4 * np.sin(p)**2 - c**2) * np.cos(4 * q)

    def depth(p, q):
        c = np.cos(p)
        a = .5 * w * (2 * OMEGA + w) * c**2 + .25 * w**2 * c**8 * (5 * c**2 + 26 - 32 / c**2)
        b = 2 * (OMEGA + w) * w / 30 * c**4 * (26 - 25 * c**2)
        return 8000 + A**2 / G * (a + b * np.cos(4 * q) + .25 * w**2 * c**8 * (5 * c**2 - 6) * np.cos(8 * q))

    print(f"test 6 after {days} days: energy, winds' angular momentum, enstrophy, short waves, "
          "share of the waves of h in zonal wavenumber 4, 8, 12 ...")
    for form in FORMS:
        for n in rows:
            model, y, lat, lon = start(n, form, depth, u, lambda p, q: -4 * A * w * np.cos(p)**3 * np.sin(p) * np.sin(4 * q))
            dt, steps = steps_of(model, 1e4, days, 100)
            end, low = sphere.rk3(model, dt, steps)(y)
            h, u_end, _ = model.unpack(end)
            power = (abs(np.fft.rfft(np.asarray(h), axis=1))**2 * np.cos(model.rows)[:, None]).sum(0)[1:]
            print(f"  {form:13s} {n:4d} rows  {budgets(model, y, end)[0]:+.1e}  {budgets(model, y, end)[1]:+.1e}  "
                  f"{float(model.enstrophy(end) / model.enstrophy(y)) - 1:+.1e}  {short(u_end):.1e}  "
                  f"{power[3::4].sum() / power.sum():.4f}", flush=True)


def jet(rows, days=6, bump=120.):
    """Galewsky et al.: the balanced jet without its bump, l2 of h after 5 days, and with it the largest vorticity and
    the budgets after 6."""
    p0, p1 = np.pi / 7, np.pi / 2 - np.pi / 7

    def u(p, q=None):
        inside = (p > p0) & (p < p1)
        x = np.where(inside, (p - p0) * (p - p1), -1.)
        return np.where(inside, 80 / np.exp(-4 / (p1 - p0)**2) * np.exp(1 / x), 0.)

    fine = np.linspace(-np.pi / 2, np.pi / 2, 200001)
    slope = A * u(fine) * (2 * OMEGA * np.sin(fine) + np.tan(np.clip(fine, -1.57, 1.57)) / A * u(fine)) / G
    drop = np.concatenate([[0.], np.cumsum(.5 * (slope[1:] + slope[:-1]) * np.diff(fine))])
    mean = np.trapezoid(drop * np.cos(fine), fine) / 2

    def depth(p, q):
        return 1e4 + mean - np.interp(p, fine, drop)

    def bumped(p, q):
        lon = np.mod(q + np.pi, 2 * np.pi) - np.pi
        return depth(p, q) + bump * np.cos(p) * np.exp(-(3 * lon)**2 - (15 * (np.pi / 4 - p))**2)

    print("jet: l2 of h after 5 days without the bump; with it after 6 days energy, angular momentum, enstrophy, short "
          "waves, vorticity (1e-5/s)")
    for form in FORMS:
        for n in rows:
            model, y, lat, lon = start(n, form, depth, u, lambda p, q: 0 * p)
            dt, steps = steps_of(model, 1e4, 5, 80)
            quiet = norms(model, model.unpack(sphere.rk3(model, dt, steps)(y)[0])[0], depth(lat, lon))[1]
            model, y, lat, lon = start(n, form, bumped, u, lambda p, q: 0 * p)
            dt, steps = steps_of(model, 1e4, days, 80)
            end, low = sphere.rk3(model, dt, steps)(y)
            _, u_end, v_end = model.unpack(end)
            zeta = sphere.cgrid.corner_vorticity(u_end, sphere.poles(v_end), model.metrics)
            print(f"  {form:13s} {n:4d} rows  {quiet:.2e}   {budgets(model, y, end)[0]:+.1e}  "
                  f"{budgets(model, y, end)[1]:+.1e}  {float(model.enstrophy(end) / model.enstrophy(y)) - 1:+.1e}  "
                  f"{short(u_end):.1e}  {1e5 * float(zeta[1:-1].min()):+.1f} {1e5 * float(zeta[1:-1].max()):+.1f}", flush=True)


def loss(n=32, U=30., eddy=30.):
    """Kinetic energy that the upwind part of the u-equation adds per day, for the two choices of ``across`` on the same
    winds: the globe, and poleward of 60 degrees."""
    print("upwind part of u, change of kinetic energy per day: globe with spin, wind; poleward of 60 with spin, wind")
    for wavenumber in (4., 8.):
        rows = []
        for seed in range(8):
            work = []
            for upwind, across in ((0., "spin"), (1., "spin"), (1., "wind")):
                model = sphere.Sphere(n, 6.371e6, OMEGA, 9.81, "am", "wind", upwind=upwind, across=across)
                y = sphere.sample(model, lambda x: U * np.cross([0., 0., 1.], x) + eddy * sphere.eddies(x, seed, wavenumber),
                                  lambda x: 9174. + 0 * x[..., 0])
                u = np.asarray(model.unpack(y)[1])
                work.append((np.asarray(model.tendency(y)[1]) * u / model.R).sum(1) * DAY / float(model.energy(y)[0]))
            old, new, cap = work[1] - work[0], work[2] - work[0], abs(model.rows) > np.pi / 3
            rows.append([old.sum(), new.sum(), old[cap].sum(), new[cap].sum()])
        print(f"  wavenumber {wavenumber:.0f}: " + "  ".join(f"{q:+.4f}" for q in np.mean(rows, 0)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "loss":
        sys.exit(loss())
    rows = [int(q) for q in sys.argv[2:] if q.isdigit()] or [32, 64]
    FORMS = {q: FORMS[q] for q in sys.argv[2:] if not q.isdigit()} or FORMS
    if sys.argv[1] == "over_the_pole":
        steady(rows, omega=0., tilt=np.pi / 2)
    else:
        {"steady": steady, "mountain": mountain, "wave": wave, "jet": jet}[sys.argv[1]](rows)
