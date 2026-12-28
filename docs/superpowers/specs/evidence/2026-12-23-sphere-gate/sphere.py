"""Shallow water on a rotating sphere: the angular-momentum form and climt_fv.cgrid's vector-invariant form, with the
polar filter. JAX, C grid, "dh" rows. Evidence for docs/sphere_gate.md, not model code.

State: M, the mass of a cell (density 1); Z, the mass of a u-cell times its angular momentum per unit mass (u itself in
the vector-invariant form); v on the n - 1 inner row edges. u sits on the west face of its cell. ``b`` is the height of
the ground."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from climt_fv import cgrid  # noqa: E402
from climt_fv.filters import polar_filter  # noqa: E402
from climt_fv.grids import LatLonGrid  # noqa: E402

jax.config.update("jax_enable_x64", True)
ENDS = np.array([0, -1])


def west(q):
    return jnp.roll(q, 1, -1)


def east(q):
    return jnp.roll(q, -1, -1)


def poles(q):
    """Adds the zero values at the two poles to a field on the inner row edges."""
    return jnp.concatenate([0 * q[:1], q, 0 * q[:1]])


def third_difference(q_2w, q_w, q, q_e):
    """At the face between q_w and q, 0 for a parabola. Times |flux|/12 it is the part of a third-order upwind flux that
    damps (Wicker and Skamarock 2002)."""
    return q_e - q_2w - 3 * (q - q_w)


class Sphere:
    """form      "am", the angular-momentum form; "energy" or "enstrophy", cgrid's vector-invariant schemes
    filtered  "none"; "wind": mass flux = mass x filtered wind, and the pressure force is filtered (every force in the
              vector-invariant form); "tendencies": the same mass flux, and all tendencies of the winds are filtered;
              "flux": the mass fluxes themselves and all tendencies of the winds are filtered;
              "twice" (angular-momentum form only, issue 33): "wind", and mass x filtered wind is filtered again. The
              pressure force takes the transpose, S(mass x S(force / mass))
    upwind    0 for centred face values, 1 for third-order upwind ones; angular-momentum form only
    polar     False: plain face values and no treatment of the poles; angular-momentum form only
    across    what the upwind flux of angular momentum between rows damps: "spin", differences of u/R, which leave rigid
              rotation about the grid's axis alone; "wind", differences of u that leave rigid rotation about any axis alone
    third     v^2 next to the poles: "ring", a plain mean and one sum around the pole, or "weighted" by edge length
    corner    mean depth at a corner, by "area" or "plain"; vector-invariant forms only"""

    def __init__(self, n, r, omega, g, form="am", filtered="none", upwind=0., polar=True, third="ring", corner="area",
                 b=0., nlon=None, across="spin"):
        self.n, self.nlon, self.r, self.omega, self.g, self.b = n, nlon or 2 * n, r, omega, g, b
        self.form, self.filtered, self.upwind, self.polar, self.third = form, filtered, upwind, polar, third
        self.across = across
        self.dphi, self.dlam = np.pi / n, 2 * np.pi / self.nlon
        self.edges = -np.pi / 2 + np.arange(n + 1) * self.dphi
        self.rows, self.lon = self.edges[:-1] + .5 * self.dphi, np.arange(self.nlon) * self.dlam
        c, c_edge = np.cos(self.rows)[:, None], np.cos(self.edges)[:, None]
        c_edge[ENDS] = 0.
        self.R, self.dx, self.dy = r * c, r * c * self.dlam, r * self.dphi
        self.grid = LatLonGrid.from_latitudes(np.degrees(self.rows), self.nlon, radius=r)
        self.metrics = cgrid.CGridMetrics.latlon(self.grid)
        self.area = self.dx * self.dy if form == "am" else np.asarray(self.metrics.area)
        one = np.ones_like(c)
        self.south, self.north = (c_edge[:-1] / c, c_edge[1:] / c) if third == "weighted" else (one, one)
        self.corner_weight = self.area[:, :1] if corner == "area" else one
        self.f = 2 * omega * np.sin(self.edges)[:, None]

    def S(self, q):
        return q if self.filtered == "none" else polar_filter(q, self.grid)

    def S_v(self, q):
        return self.S(poles(q))[1:-1]

    def pack(self, h, u, v):
        M = jnp.asarray(self.area * h)
        momentum = .5 * (M + west(M)) * self.R * (u + self.omega * self.R) if self.form == "am" else jnp.asarray(u)
        return M, momentum, jnp.asarray(v)

    def unpack(self, y):
        M, Z, v = y
        u = Z / (.5 * (M + west(M)) * self.R) - self.omega * self.R if self.form == "am" else Z
        return M / self.area, u, v

    def mass_v(self, M):
        return .5 * ((self.south * M)[1:] + (self.north * M)[:-1])

    def tendency(self, y):
        return self.angular_momentum_form(y) if self.form == "am" else self.vector_invariant_form(y)

    def angular_momentum_form(self, y):
        (M, _, v), (h, u, _) = y, self.unpack(y)
        S, S_v, R, omega = self.S, self.S_v, self.R, self.omega
        M_u, M_v, a, p = .5 * (M + west(M)), self.mass_v(M), R * (u + omega * R), self.g * (h + self.b)
        if self.filtered == "flux":
            F, G = S(M_u * u) / self.dx, poles(S_v(M_v * v) / self.dy)
        else:
            F, G = M_u * S(u) / self.dx, poles(M_v * S_v(v) / self.dy)
        if self.filtered == "twice":
            F, G = S(F), S(G)
        M_t = -(east(F) - F) - (G[1:] - G[:-1])

        # Angular momentum moves from cell to cell. The face value between rows sets the curvature force on v.
        R1, R2, u1, u2 = R[:-1], R[1:], u[:-1], u[1:]
        if self.polar:
            u_mean, R_mean = .5 * (u1 + u2), .5 * (R1 + R2)
            carried = R1 * R2 * (u_mean / R_mean + omega)
            turning = (R2 - R1) * (u_mean**2 / R_mean + 2 * omega * u_mean)
        else:
            carried = .5 * (a[:-1] + a[1:])
            turning = (R2**2 - R1**2) * (.5 * u1 * u2 / (R1 * R2) + .5 * omega * (u1 / R1 + u2 / R2))
        F_c, G_c = .5 * (F + east(F)), .5 * (G + west(G))[1:-1]
        flux_x, flux_y = F_c * .5 * (a + east(a)), G_c * carried
        if self.polar:                                               # flow over the pole: no torque, no work
            q, q_e = u[ENDS], east(u[ENDS])
            row = jnp.mean(h[ENDS], -1, keepdims=True) * R[ENDS]**2
            flux_x = flux_x.at[ENDS].add(-row * (q**2 + q * q_e + q_e**2) / 6)
        if self.upwind:
            spin = u / R                                             # so that rigid rotation is not damped
            along = third_difference(west(spin), spin, east(spin), east(east(spin)))
            flux_x = flux_x + self.upwind / 12 * abs(F_c) * R**2 * along
            if self.across == "spin":                                # not at the edges next to a pole
                across = R1[1:-1] * R2[1:-1] * third_difference(spin[:-3], spin[1:-2], spin[2:-1], spin[3:])
            else:                                                    # 0 for u = 1, sin(phi) and cos(phi)
                across = .5 * (R1 + R2)[1:-1] * (u[3:] - u[:-3] - (1 + 2 * np.cos(self.dphi)) * (u[2:-1] - u[1:-2]))
            flux_y = flux_y.at[1:-1].add(self.upwind / 12 * abs(G_c)[1:-1] * across)
        flux_y = poles(flux_y)
        Z_t = -(flux_x - west(flux_x)) - (flux_y[1:] - flux_y[:-1])
        push = -M_u * (p - west(p)) / self.dlam

        # v is carried like a scalar. ``left`` is what the change of v^2/2 in the cells' energy still needs.
        F_v = .5 * (self.south[1:] * F[1:] + self.north[:-1] * F[:-1])
        across_x, across_y = F_v * (v - west(v)), .5 * (G[1:] + G[:-1]) * poles(v[1:] - v[:-1])
        V_t = -.5 * (across_x + east(across_x)) - .5 * (across_y[1:] + across_y[:-1])
        if self.upwind:
            G_v = .5 * (G[1:] + G[:-1])[2:-2]
            d_x = self.upwind / 12 * abs(F_v) * third_difference(west(west(v)), west(v), v, east(v))
            d_y = self.upwind / 12 * abs(G_v) * third_difference(v[:-3], v[1:-2], v[2:-1], v[3:])
            d_y = jnp.concatenate([0 * v[:2], d_y, 0 * v[:2]])
            V_t = V_t - (east(d_x) - d_x) - (d_y[1:] - d_y[:-1])
        half = poles(.5 * v**2)
        kinetic, change = .5 * (self.north * half[1:] + self.south * half[:-1]), poles(half[2:-1] - half[1:-2])
        left = kinetic[1:] - kinetic[:-1] - .5 * (change[1:] + change[:-1])
        if self.polar and self.third == "ring":                      # the same work around the pole, spread as G/M_v
            G_1, w_1 = G[1:-1][ENDS], (G[1:-1] / M_v)[ENDS]
            size = jnp.sum(G_1 * w_1, -1, keepdims=True)
            left = left.at[ENDS].set(w_1 * jnp.sum(G_1 * left[ENDS], -1, keepdims=True) / jnp.where(size > 0, size, 1.))
        force = M_v * (.5 * (turning + east(turning)) - (p[1:] - p[:-1]) - left) / self.dy
        if self.filtered in ("flux", "tendencies"):
            moved = a * .5 * (M_t + west(M_t))
            return M_t, S(Z_t + push - moved) + moved, S_v(V_t + force) / M_v
        if self.filtered == "twice":
            push, force = M_u * S(push / M_u), M_v * S_v(force / M_v)
        return M_t, Z_t + S(push), (V_t + S_v(force)) / M_v

    def corner_depth(self, h_u):
        w = self.corner_weight
        return jnp.concatenate([h_u[:1], (w[1:] * h_u[1:] + w[:-1] * h_u[:-1]) / (w[1:] + w[:-1]), h_u[-1:]])

    def vector_invariant_form(self, y):
        M, u, v = y
        m, S, h, v = self.metrics, self.S, M / self.area, poles(v)
        h_u, h_v = (cgrid.to_faces(h, axis, m, existing=True) for axis in (-1, -2))
        flux = self.filtered == "flux"
        F, G = (S(h_u * u), S(h_v * v)) if flux else (h_u * S(u), h_v * S(v))
        G = poles(G[1:-1])
        q = (cgrid.corner_vorticity(u, v, m) + self.f) / self.corner_depth(h_u)
        C_u, C_v = cgrid.pv_flux(q, F, G, m, self.form)
        B = self.g * (h + self.b) + cgrid.kinetic_energy(u, v, m)
        u_t, v_t = C_u - cgrid.grad_to_faces(B, -1, m), C_v - cgrid.grad_to_faces(B, -2, m)
        u_t, v_t = (S(u_t), S(v_t)) if flux else (S(h_u * u_t) / h_u, S(h_v * v_t) / h_v)
        return -cgrid.divergence(F, G, m) * self.area, u_t, v_t[1:-1]

    # ------------------------------------------------------------- diagnostics

    def energy(self, y):
        """Kinetic, potential."""
        M, (h, u, v) = y[0], self.unpack(y)
        if self.form == "am":
            kinetic = .5 * jnp.sum(.5 * (M + west(M)) * u**2) + .5 * jnp.sum(self.mass_v(M) * v**2)
        else:
            kinetic = jnp.sum(M * cgrid.kinetic_energy(u, poles(v), self.metrics))
        return kinetic, self.g * jnp.sum(M * (.5 * h + self.b))

    def angular_momentum(self, y):
        """Of the winds, of the planet's rotation."""
        M_u, u = .5 * (y[0] + west(y[0])), self.unpack(y)[1]
        return jnp.sum(M_u * self.R * u), self.omega * jnp.sum(M_u * self.R**2)

    def enstrophy(self, y):
        """Potential enstrophy."""
        (h, u, v), m = self.unpack(y), self.metrics
        zeta = cgrid.corner_vorticity(u, poles(v), m) + self.f
        return .5 * jnp.sum(m.corner_area * zeta**2 / self.corner_depth(cgrid.to_faces(h, -1, m, existing=True)))


def rate(total, y, y_t):
    """d/dt of the sum of the parts of ``total`` along a tendency, over the sum of the sizes of the parts' changes."""
    parts = jax.jvp(total, (y,), (y_t,))[1]
    return float(sum(parts) / sum(abs(q) for q in parts))


def rk3(model, dt, steps):
    """A function that advances a state by ``steps`` WS-RK3 steps and returns it with the smallest depth on the way."""
    def ahead(y, s, f):
        return jax.tree.map(lambda q, d: q + s * d, y, f)

    def step(carry, _):
        y, lowest = carry
        stage = ahead(y, dt / 3, model.tendency(y))
        stage = ahead(y, dt / 2, model.tendency(stage))
        y = ahead(y, dt, model.tendency(stage))
        depth = jnp.where(jnp.isfinite(y[1]).all(), jnp.min(y[0] / model.area), -1.)
        return (y, jnp.minimum(lowest, depth)), None

    return jax.jit(lambda y: jax.lax.scan(step, (y, jnp.inf), None, length=steps)[0])


# ------------------------------------------------------------------ flows


def points(lat, lon):
    """Points of a latitude-longitude mesh on the unit sphere, and the unit vectors east and north there."""
    lat, lon = np.meshgrid(lat, lon, indexing="ij")
    x = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    return x, e, np.cross(x, e)


def waves(x, seed, wavenumber=3., count=6):
    """Plane waves at points of the unit sphere: value and gradient."""
    k = np.random.default_rng(seed)
    waves = k.standard_normal((count, 3))
    waves *= wavenumber / np.linalg.norm(waves, axis=1, keepdims=True)
    phase = x @ waves.T + 2 * np.pi * k.random(count)
    return np.sin(phase).sum(-1) / count**.5, np.cos(phase) @ waves / count**.5


def eddies(x, seed, wavenumber, count=40):
    """A non-divergent wind with an rms speed near 1."""
    return np.cross(x, waves(x, seed, wavenumber, count)[1]) / wavenumber * 2**.5


def sample(model, wind, depth):
    """The state for a wind and a depth given as functions of the position on the unit sphere."""
    x_u, e, _ = points(model.rows, model.lon - .5 * model.dlam)
    x_v, _, n = points(model.edges[1:-1], model.lon)
    return model.pack(depth(points(model.rows, model.lon)[0]), (wind(x_u) * e).sum(-1), (wind(x_v) * n).sum(-1))


def thin_layer(n, U, depth, form="am", wind=None, r=6.371e6, omega=7.292e-5, g=9.81, **options):
    """A model and a layer of uniform depth in rigid zonal rotation at speed U cos(phi), held in balance by the ground.
    It is a state of rest in a turning frame, so it is neutral. ``wind`` is added to it."""
    rows = -np.pi / 2 + (np.arange(n) + .5) * np.pi / n
    b = -(r * omega * U + .5 * U**2) / g * np.sin(rows)[:, None]**2
    model = Sphere(n, r, omega, g, form, b=b, **options)

    def rigid(x):
        return U * np.cross([0., 0., 1.], x)

    y = sample(model, rigid, lambda x: depth + 0 * x[..., 0])
    left = np.asarray(model.tendency(y)[2]).mean(1) * model.dy / g                 # exact balance on the grid
    model.b = b + np.concatenate([[0.], np.cumsum(left)])[:, None]
    if wind is not None:
        y = sample(model, lambda x: rigid(x) + wind(x), lambda x: depth + 0 * x[..., 0])
    return model, y


def growth_rate(model, y):
    """Largest growth rate per day of small waves on a zonally symmetric state: dense eigenvalues, one zonal wavenumber
    at a time."""
    speed = float(np.sqrt(model.g * np.mean(y[0] / model.area)))
    momentum = np.asarray(y[0][:, :1]) * model.R if model.form == "am" else 1.
    scale = [np.asarray(y[0][:, :1]), momentum * speed * np.ones((model.n, 1)), speed * np.ones((model.n - 1, 1))]
    linear = jax.jit(jax.linearize(model.tendency, y)[1])
    sizes, columns = [len(q) for q in scale], []
    for k, size in enumerate(sizes):
        for row in range(size):
            impulse = [jnp.zeros((s, model.nlon)) for s in sizes]
            impulse[k] = impulse[k].at[row, 0].set(scale[k][row, 0])
            columns.append(np.concatenate([np.asarray(q / s) for q, s in zip(linear(tuple(impulse)), scale)]))
    matrices = np.moveaxis(np.fft.rfft(np.stack(columns, 1), axis=-1), -1, 0)
    return float(np.linalg.eigvals(matrices).real.max()) * 86400
