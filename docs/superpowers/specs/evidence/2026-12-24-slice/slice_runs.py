"""The box scheme as a vertical slice (x, z), dry and with explicit time steps, against references.

    python slice_runs.py waves upwind 0      # error against linear_waves.py at 3 resolutions; last argument 1 = hydrostatic
    ... extrapolate balanced                 # any of them, with the two repairs of lattice_terrain.py
    python slice_runs.py rest                # air at rest over a mountain: spurious acceleration by resolution
    python slice_runs.py current 200         # density current of Straka et al. (1993) with cells of 200 m
"""

import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

import lattice_terrain as L
import linear_waves as W

QUIET = L.Physics(fall=0., tau=1e30, evaporation=0., exchange=0., tau_rad=1e30)


def column(T_of_z, nz, depth, p_ground, p, even_mass=False):
    """Interface pressures and layer temperatures of a resting column whose layers have equal depth."""
    z = np.linspace(depth, 0, nz + 1)
    fine = np.linspace(0, depth, 4001)
    T = T_of_z(fine)
    ln_p = np.log(p_ground) - np.concatenate([[0], np.cumsum(p.g / p.Rd * .5 * (1 / T[1:] + 1 / T[:-1]) * np.diff(fine))])
    p_i = np.exp(np.interp(z, fine, ln_p))
    return p_i, T_of_z(.5 * (z[1:] + z[:-1]))


def state(p_i, T, p, wind=0., ground=0.):
    """Layers with interface pressures ``p_i`` and temperature ``T``, both (level, 1, x), in hydrostatic balance."""
    shape = np.broadcast_shapes(p_i[1:].shape, T.shape)
    M = jnp.asarray(np.broadcast_to(np.diff(p_i, axis=0) / p.g, shape))
    mid = .5 * (p_i[1:] + p_i[:-1])
    S = M * (p.cpd * np.log(T / L.T0) - p.Rd * np.log(mid / L.P0))
    zero = jnp.zeros(shape)
    z = L.heights(M, S, zero, zero, p, jnp.asarray(ground))
    return L.State(jnp.full((1,) + shape, wind), M, S, zero, zero, z, zero)


def adiabatic(s, m, p, b):
    if m.hydrostatic:
        s = s._replace(z=L.heights(s.M, s.S, s.Q, s.P, p, s.z[-1:]))
    slopes = jax.grad(L.energy, argnums=(0, 1, 2, 3, 4))(s.M, s.S, s.Q, s.P, s.z, s.u, s.w, m, p)
    v = L.motion(s, slopes, 0 * s.M, m, p, b)
    M_a = jnp.stack([.5 * (s.M + L.behind(s.M, a)) for a in m.lattice.shifts])
    return L.State(v["u"] / M_a, v["M"], v["S"], v["Q"], v["P"], v["z"], v["w"]), v["heat"]


def diffusion(s, m, p, nu):
    """nu times the Laplacian of u, w and potential temperature along layers and across them; no frictional heating, as Straka et al."""
    pressure, T = L.thermo(s.M, s.S, s.Q, s.P, s.z, p)
    dz, d, a = s.z[:-1] - s.z[1:], m.lattice.distance, m.lattice.shifts[0]
    exner = (pressure / L.P0)**(p.Rd / p.cpd)

    def spread(f, mass, depth):
        """Divergence of nu mass grad f for cells of mass ``mass`` and depth ``depth``."""
        x = nu * .5 * (mass + L.behind(mass, a)) * (f - L.behind(f, a)) / d
        rho = (mass[1:] + mass[:-1]) / (depth[1:] + depth[:-1])
        z = L.ends(nu * rho * (f[:-1] - f[1:]) / (.5 * (depth[1:] + depth[:-1])))
        return (L.ahead(x, a) - x) / d + z[:-1] - z[1:]

    M_u = .5 * (s.M + L.behind(s.M, a))
    u = spread(s.u[0], M_u, .5 * (dz + L.behind(dz, a))) / M_u
    S = p.cpd * exner / T * spread(T / exner, s.M, dz)
    # w lives on interfaces 0 ... nz - 1, with w = 0 at the ground
    M_w = L.interface_mass(s.M)
    full = jnp.concatenate([s.w, 0 * s.w[:1]])
    flux = nu * s.M / dz * (full[:-1] - full[1:]) / dz
    x = nu * .5 * (M_w + L.behind(M_w, a)) * (s.w - L.behind(s.w, a)) / d
    w = ((L.ahead(x, a) - x) / d + jnp.concatenate([0 * flux[:1], flux[:-1]]) - flux) / M_w
    return s._replace(u=u[None], M=0 * s.M, S=S, Q=0 * s.M, P=0 * s.M, z=0 * s.z, w=0 * s.w if m.hydrostatic else w)


@partial(jax.jit, static_argnums=(1, 5, 6))
def run(s, m, p, b, dt, n, nu=0.):
    def step(s, _):
        extra = diffusion(s, m, p, nu) if nu else None
        x = s
        for share in (1 / 3, 1 / 2, 1.):
            rate, _ = adiabatic(x, m, p, b)
            if nu:
                rate = jax.tree.map(jnp.add, rate, extra)
            x = jax.tree.map(lambda a, r: a + share * dt * r, s, rate)
        return x, None
    s, _ = jax.lax.scan(step, s, None, length=n)
    if m.hydrostatic:
        s = s._replace(z=L.heights(s.M, s.S, s.Q, s.P, p, s.z[-1:]))
    return s


def longest_step(d, dz, hydrostatic, T=300., wind=0.):
    """1.73 is the limit of the third-order Runge-Kutta scheme on the imaginary axis."""
    c = np.sqrt(1.4 * 287 * T)
    return .8 * 1.73 / (2 * (c + wind) * np.sqrt(1 / d**2 + (0 if hydrostatic else 1 / dz**2)))


def waves(scheme, hydrostatic, time=1200., length=1.6e5, wind=20.):
    p = L.Params(g=9.81, Rd=287., cpd=1004.)
    T0, ground, top = 250., 1e5, 2.5e4
    depth = p.Rd * T0 / p.g * np.log(ground / top)
    p = p._replace(p_top=top)
    print("cells   dx m   steps   largest error over largest value: T', u, w       rms error over rms: T', u, w", flush=True)
    for nz in (10, 20, 40):
        nx = 16 * nz
        d = length / nx
        m = L.Setup(L.slab(d), hydrostatic, scheme, moist=False)
        p_i, T = column(lambda z: 0 * z + T0, nz, depth, ground, p)
        b = jnp.asarray(np.diff(p_i) / (ground - top))[:, None, None]
        x = (np.arange(nx) + .5) * d
        z = np.linspace(depth, 0, nz + 1)
        mid = .5 * (z[1:] + z[:-1])
        start = T[:, None, None] + W.bubble(x, (mid / depth)[:, None])[:, None]
        s = state(p_i[:, None, None], start, p, wind)
        n = int(np.ceil(time / longest_step(d, depth / nz, hydrostatic, T0, wind)))
        s = run(s, m, p, b, time / n, n)
        T_end = np.asarray(L.thermo(s.M, s.S, s.Q, s.P, s.z, p)[1])[:, 0] - T0
        T_r, u_r, _ = W.solve(W.bubble, length, time, mid, nx, hydrostatic=hydrostatic, wind=wind, n=32)
        w_r = W.solve(W.bubble, length, time, z[:-1], nx, hydrostatic=hydrostatic, wind=wind, n=32)[2]
        pairs = [(T_end, T_r), (np.asarray(s.u)[0, :, 0] - wind, u_r)] + ([] if hydrostatic else [(np.asarray(s.w)[:, 0], w_r)])
        print(f"{nz}x{nx:<6d}{d:6.0f}{n:7d}     ", *(f"{np.abs(a - r).max() / np.abs(r).max():9.2e}" for a, r in pairs), "    ",
              *(f"{np.sqrt(((a - r)**2).mean() / (r**2).mean()):9.2e}" for a, r in pairs),
              f"   T' without the 2 outer layers at each end {np.abs(T_end - T_r)[2:-2].max() / np.abs(T_r).max():9.2e}", flush=True)


def rest():
    """Isothermal air and air with a lapse rate, at rest over a mountain of 1000 m with half-width 10 km, layers with fixed shares."""
    p0 = L.Params(g=9.81, Rd=287., cpd=1004.)
    print("atmosphere    cells    largest |du/dt| m/s2 hydrostatic, full    after 1 hour: largest |u| hydrostatic, full (6 h: not run)")
    for name, lapse in (("isothermal", 0.), ("6.5 K/km", 6.5e-3)):
        for nz in (10, 20, 40):
            nx, length, top = 6 * nz, 1.2e5, 2e4
            d = length / nx
            x = (np.arange(nx) + .5) * d
            ground = 1000. / (1 + ((x - length / 2) / 1e4)**2)
            p = p0._replace(p_top=top)

            def pressure(z):
                return 1e5 * np.exp(-p.g * z / p.Rd / 288) if lapse == 0 else 1e5 * (1 - lapse * z / 288)**(p.g / p.Rd / lapse)

            def temperature(q):
                return 288 + 0 * q if lapse == 0 else 288 * (q / 1e5)**(p.Rd * lapse / p.g)
            share = np.linspace(0, 1, nz + 1)[:, None, None]
            p_i = top + share * (pressure(ground) - top)
            s = state(p_i, temperature(.5 * (p_i[1:] + p_i[:-1])), p, 0., ground)
            b = jnp.full((nz, 1, 1), 1 / nz)
            row, winds = [], []
            for hydrostatic in (True, False):
                m = L.Setup(L.slab(d), hydrostatic, "upwind", moist=False)
                row.append(float(np.abs(adiabatic(s, m, p, b)[0].u).max()))
                if nz < 40:
                    dt = longest_step(d, 300. * 20 / nz, hydrostatic)
                    n = int(3600 / dt) + 1
                    winds.append(float(np.abs(run(s, m, p, b, 3600 / n, n).u).max()))
            print(f"{name:12s}{nz}x{nx:<5d}", *(f"{r:10.2e}" for r in row), "    ", *(f"{r:8.4f}" for r in winds), flush=True)


def current(d, hydrostatic=False):
    p = L.Params(g=9.81, Rd=287., cpd=1004.)
    nz, nx = round(6400 / d), round(51200 / d)
    pi = lambda z: 1 - p.g * z / (p.cpd * 300)                                                                       # noqa: E731
    top = float(1e5 * pi(6400.)**(p.cpd / p.Rd))
    p = p._replace(p_top=top)
    p_i = 1e5 * pi(np.linspace(6400, 0, nz + 1))**(p.cpd / p.Rd)
    z, x = 6400 - (np.arange(nz) + .5) * d, (np.arange(nx) + .5) * d - 25600
    r = np.minimum(np.sqrt((x / 4000)**2 + ((z[:, None] - 3000) / 2000)**2), 1)
    mid = .5 * (p_i[1:] + p_i[:-1])
    T = 300 * (mid / 1e5)[:, None]**(p.Rd / p.cpd) - 7.5 * (1 + np.cos(np.pi * r))
    s = state(p_i[:, None, None], T[:, None], p)
    b = jnp.asarray(np.diff(p_i) / (1e5 - top))[:, None, None]
    m = L.Setup(L.slab(d), hydrostatic, "upwind", moist=False)
    n = int(np.ceil(900 / longest_step(d, .9 * d, False)))
    e0, mass = float(L.energy(s.M, s.S, s.Q, s.P, s.z, s.u, s.w, m, p)), float(s.M.sum())
    s = run(s, m, p, b, 900 / n, n, 75.)
    pressure, T = (np.asarray(f)[:, 0] for f in L.thermo(s.M, s.S, s.Q, s.P, s.z, p))
    theta = T * (pressure / 1e5)**(-p.Rd / p.cpd) - 300
    low = theta[-1, nx // 2:]
    i = np.max(np.where(low < -1)[0])
    front = x[nx // 2 + i] + d * (-1 - low[i]) / (low[i + 1] - low[i])
    print(f"cells {d:.0f} m, {n} steps: front (-1 K, lowest layer) at {front:.0f} m; theta' {theta.min():.3f} to {theta.max():.3f} K; largest wind"
          f" {np.abs(s.u).max():.2f}, w {float(s.w.min()):.2f} to {float(s.w.max()):.2f}; asymmetry {np.abs(theta - theta[:, ::-1]).max():.1e} K;"
          f" mass {float(s.M.sum()) / mass - 1:.1e}", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    L.EXTRAPOLATE = "extrapolate" in sys.argv
    L.BALANCED = "balanced" in sys.argv
    if kind == "waves":
        waves(sys.argv[2], bool(int(sys.argv[3])))
    elif kind == "rest":
        rest()
    else:
        current(float(sys.argv[2]))
