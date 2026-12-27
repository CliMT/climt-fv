"""Does noise grow on air that rests in a turning frame, in a whole column of the hexagonal model? The scheme of
docs/superpowers/specs/2026-12-26-hexagonal-sphere-design.md, section 4, dry, on climt's 28 levels, but with centred potential vorticity and without the heat of the filter.

    nice python hexagons.py LEVEL WIND HOURS DAYS [FACES [SEED]]

Rigid rotation with temperature uniform on pressure surfaces is an exact steady state, and the exact growth is 0. The
rates are linearised about it and its own false tendency is left out. HOURS is the time in which the biharmonic filter
damps the shortest wave, 0 for none. FACES of entropy: "centred" or "third" (third order, upwind)."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "2026-12-23-horizontal-grids"))
from cgrid_meshes import CGrid, icosahedral  # noqa: E402
from climt_fv.dycore.config import layer_mean, with_ends  # noqa: E402
from climt_fv.dycore.motion import by_height, by_mass  # noqa: E402
from climt_fv.dycore.thermo import balanced_temperature, gibbs, mixture, sigma  # noqa: E402
from latlon import DAY, EARTH as planet, surface_pressure, temperature  # noqa: E402

HERE = Path(__file__).parent


def mesh(level):
    """The mesh, kept on disk: its smoothing takes a while at the finer levels."""
    path = HERE / "output" / f"mesh{level}.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        x, corners, polygons = icosahedral(level)
        np.savez(path, x=x, corners=corners, polygons=np.array([p + [-1] * (6 - len(p)) for p in polygons]))
    kept = np.load(path)
    return CGrid(kept["x"], kept["corners"], [[n for n in p if n >= 0] for p in kept["polygons"].tolist()], r=planet.radius)


def gather(target, n, source, weight):
    """(source, weight) tables with a fixed number of places for each of the n targets: sums become gathers."""
    order = np.argsort(target, kind="stable")
    target, source, weight = target[order], source[order], weight[order]
    count = np.bincount(target, minlength=n)
    place = np.arange(len(target)) - np.repeat(np.cumsum(count) - count, count)
    s, w = np.zeros((n, count.max()), int), np.zeros((n, count.max()))
    s[target, place], w[target, place] = source, weight
    return jnp.asarray(s), jnp.asarray(w)


def climt_levels():
    """(pressure at the lid, shares, thickness of the layers in Pa at 1e5 Pa), top first, of climt's 28 levels."""
    path = HERE / "output" / "levels28.npz"
    if not path.exists():
        import climt
        grid = climt.get_grid(nx=1, ny=1, nz=28)
        a, b = (grid[f"atmosphere_hybrid_sigma_pressure_{k}_coordinate_on_interface_levels"].values[::-1] for k in "ab")
        np.savez(path, a=a, b=b / b[-1])
    kept = np.load(path)
    return kept["a"], kept["b"]


class Hexagons:
    """Rates of (m, U, S) per layer; m in kg/m2, U = wind x d in m2/s, S = m sigma."""

    def __init__(self, level, hours=0., faces="centred"):
        G = self.G = mesh(level)
        self.faces, self.ratio, self.area = faces, jnp.asarray(G.length / G.d), jnp.asarray(G.area)
        e, ones = np.arange(G.n_edges), np.ones(G.n_edges)
        self.out = gather(np.r_[G.c1, G.c2], G.n_cells, np.r_[e, e], np.r_[ones, -ones])
        self.half = gather(np.r_[G.c1, G.c2], G.n_cells, np.r_[e, e], np.r_[ones, ones] / 2)
        self.around = gather(np.r_[G.v2, G.v1], G.n_corners, np.r_[e, e], np.r_[ones, -ones])
        self.kites = gather(G.kite_v, G.n_corners, G.kite_i, G.kite / G.corner_area[G.kite_v])
        self.turning = gather(np.r_[G.pair_e, G.pair_f], G.n_edges, np.r_[G.pair_f, G.pair_e], np.r_[G.weight, -G.weight])
        self.f = jnp.asarray(2 * planet.omega * G.corners[:, 2])
        self.c1, self.c2, self.v1, self.v2 = (jnp.asarray(k) for k in (G.c1, G.c2, G.v1, G.v2))
        a, b = climt_levels()
        self.p_top, self.shares = a[0], jnp.asarray(np.diff(b)[:, None])
        self.a, self.b = a, b
        self.curvature = self._fits() if faces == "third" else None
        self.nu = 0.
        x = jnp.asarray(np.random.default_rng(9).standard_normal((1, G.n_edges)) * G.d)
        for _ in range(100):
            x = self.laplacian(x)
            self.largest = float(jnp.sqrt((self.ratio * x**2).sum()))
            x = x / self.largest
        if hours:
            self.nu = 1 / (3600 * hours * self.largest**2)

    @staticmethod
    def sum(table, q):
        return (q[..., table[0]] * table[1]).sum(-1)

    def mean(self, q):
        return .5 * (q[..., self.c1] + q[..., self.c2])

    def diff(self, q):
        return q[..., self.c2] - q[..., self.c1]

    def curl(self, U):
        return self.sum(self.around, U) / self.G.corner_area

    def laplacian(self, U):
        z = self.curl(U)
        return (self.diff(self.sum(self.out, self.ratio * U) / self.area)
                - (z[..., self.v2] - z[..., self.v1]) / self.ratio)

    def _fits(self):
        """Second derivative along each edge, in the cell on either side, from a parabola fitted to the neighbours
        (Skamarock and Gassmann 2011): two gather tables, times d²."""
        G, near = self.G, [[] for _ in range(self.G.n_cells)]
        for i, j in zip(np.r_[G.c1, G.c2].tolist(), np.r_[G.c2, G.c1].tolist()):
            near[i].append(j)
        fits = []
        for i, js in enumerate(near):
            x = G.x[i]
            e1 = np.cross([0., 0., 1.] if abs(x[2]) < .9 else [1., 0., 0.], x)
            e1 /= np.linalg.norm(e1)
            e2, r = np.cross(x, e1), G.x[js] - x
            distance = 2 * np.arcsin(np.linalg.norm(r, axis=1) / 2)
            way = np.stack([r @ e1, r @ e2], 1)
            way *= (distance / np.linalg.norm(way, axis=1))[:, None]
            X, Y = way.T
            P = np.linalg.pinv(np.stack([X, Y, X * X / 2, X * Y, Y * Y / 2], 1))
            fits.append((dict(zip(js, way / distance[:, None])), P[2:]))
        tables = []
        for here, there in ((G.c1, G.c2), (G.c2, G.c1)):
            t, s, w = [], [], []
            for e, (i, j) in enumerate(zip(here.tolist(), there.tolist())):
                (nx, ny), P = fits[i][0][j], fits[i][1]
                each = (nx * nx * P[0] + 2 * nx * ny * P[1] + ny * ny * P[2]) * (G.d[e] / G.r)**2
                t += [e] * (len(near[i]) + 1)
                s += near[i] + [i]
                w += [*each, -each.sum()]
            tables.append(gather(np.array(t), G.n_edges, np.array(s), np.array(w)))
        return tables

    def face(self, c, F):
        if self.faces == "centred":
            return self.mean(c)
        behind, ahead = (self.sum(t, c) for t in self.curvature)
        return self.mean(c) - (behind + ahead) / 12 + jnp.sign(F) * (ahead - behind) / 12

    def column(self, m, S):
        p_i = self.p_top + planet.g0 * jnp.concatenate([0 * m[:1], jnp.cumsum(m, 0)])
        p = .5 * (p_i[1:] + p_i[:-1])
        T = balanced_temperature(m, S, (), p, planet)
        depth = mixture(m, (), planet)[0] * T / p * m
        return p_i, p, T, depth, jnp.concatenate([jnp.cumsum(depth[::-1], 0)[::-1], 0 * m[:1]])

    def rates(self, y):
        m, U, S = y
        p_i, p, T, depth, z = self.column(m, S)
        m_e, ratio, area = self.mean(m), self.ratio, self.area
        F = ratio * U * m_e
        lost = self.sum(self.out, F) / area
        down = with_ends(-jnp.cumsum(lost - self.shares * lost.sum(0), 0)[:-1])
        s = S / m
        s_e, s_i = self.face(s, F), by_height(.5 * (s[1:] + s[:-1]), s, depth, None)
        static = planet.g0 * layer_mean(z) + gibbs(T, p, planet)[0]
        climb, climb_z = self.diff(static) + s_e * self.diff(T), jnp.diff(static, axis=0) + s_i * jnp.diff(T, axis=0)
        dS = -self.sum(self.out, F * s_e) / area - jnp.diff(with_ends(down[1:-1] * s_i), axis=0)
        push = self.mean(p_i) * self.diff(z)
        force = (self.diff(p * depth) + push[1:] - push[:-1]) / m_e
        q = (self.curl(U) + self.f) / self.sum(self.kites, m)
        q_e = .5 * (q[:, self.v1] + q[:, self.v2])
        kinetic = self.sum(self.half, .5 * ratio * U**2) / area
        turning = .5 * (q_e * self.sum(self.turning, F) + self.sum(self.turning, q_e * F)) - self.diff(kinetic)
        sinking, jump = self.mean(down)[1:-1], U[1:] - U[:-1]
        vertical = -layer_mean(with_ends(sinking * jump)) / m_e
        heat = -self.sum(self.half, F * (climb - force)) / area - by_mass(down[1:-1] * climb_z, m)
        dU = turning + vertical - force
        if self.nu:
            dU = dU - self.nu * self.laplacian(self.laplacian(U))
        return -lost - jnp.diff(down, axis=0), dU, dS + heat / T

    def rotation(self, W):
        """(m, U, S) of rigid rotation at W on the equator."""
        G = self.G
        p_s = surface_pressure((.5 * W**2 + W * planet.omega * planet.radius) * (1 - G.x[:, 2]**2))
        p_i = self.a[:, None] + self.b[:, None] * (p_s - self.p_top)
        m, p = np.diff(p_i, axis=0) / planet.g0, .5 * (p_i[1:] + p_i[:-1])
        U = np.broadcast_to(G.rotation / planet.radius * W, (len(m), G.n_edges))
        return tuple(jnp.asarray(q) for q in (m, U, m * sigma(temperature(p), p, m, (), planet)))


if __name__ == "__main__":
    level, W, hours, days = (float(k) for k in sys.argv[1:5])
    faces, seed = sys.argv[5] if len(sys.argv) > 5 else "centred", int(sys.argv[6]) if len(sys.argv) > 6 else 0
    model = Hexagons(int(level), hours, faces)
    G, base, start = model.G, model.rotation(W), time.time()
    m0, U0, S0 = base
    false = model.rates(base)
    small = 1e-4                        # with disturbances of about 1 m/s; round-off is then 1e-9 of them

    def linear(x):                      # a difference, because it is seven times as fast as jax.linearize here
        moved = model.rates(jax.tree.map(lambda q, d: q + small * d, base, x))
        return jax.tree.map(lambda p, q: (p - q) / small, moved, false)

    dt = 350. * 2**(5 - level)
    steps = round(DAY / 4 / dt)
    dt = DAY / 4 / steps
    T0 = model.column(m0, S0)[2]

    @jax.jit
    def quarter(x):
        def one(x, _):
            k = linear(x)
            for divisor in (4., 3., 2.):                                # four stages of order four for linear rates
                k = linear(jax.tree.map(lambda a, b: a + dt / divisor * b, x, k))
            return jax.tree.map(lambda a, b: a + dt * b, x, k), None
        return jax.lax.scan(one, x, None, length=steps)[0]

    def parts(x):
        """Energy-like sizes of the winds and of the temperature, J; that of the surface pressure is left out."""
        m, U, S = x
        wind = .5 * jnp.sum(model.mean(m0) * model.ratio * U**2, 1)
        s = (S - S0 / m0 * m) / m0
        return wind, .5 * jnp.sum(m0 * T0 / planet.cp_dry * s**2 * G.area, 1)

    noise, about = np.random.default_rng(seed), 1.6e9                   # the root of the energy of winds of 1 m/s, J
    x = (0 * m0, jnp.asarray(noise.standard_normal(U0.shape) * G.d), 0 * S0)
    title = (f"level {level:.0f}, {G.n_cells} cells, 28 layers, wind {W:.0f} m/s, filter {hours:g} h, {faces}, step "
             f"{dt:.0f} s, noise {seed}: ")

    logs = [0.]
    for _ in range(round(days * 4)):
        x = quarter(x)
        size = float(jnp.sqrt(sum(q.sum() for q in parts(x)))) / about
        logs.append(logs[-1] + np.log(size))
        x = jax.tree.map(lambda q: q / size, x)
    text = "growth per day, day by day " + " ".join(f"{q:.2f}" for q in np.diff(logs[::4])[1:])

    wind = np.asarray(parts(x)[0]) / float(parts(x)[0].sum())
    p = .5 * (model.a[1:] + model.a[:-1] + (model.b[1:] + model.b[:-1]) * (1e5 - model.p_top)) / 100
    middle = np.searchsorted(np.cumsum(wind), [.1, .5, .9])
    false_wind = float(jnp.sqrt(jnp.mean((false[1] / G.d)**2))) * DAY
    print(title + text + "; 10, 50, 90 % of its winds' energy lie above " + ", ".join(f"{p[k]:.0f}" for k in middle)
          + f" hPa; own false acceleration {false_wind:.2f} m/s per day rms [{time.time() - start:.0f} s]", flush=True)
