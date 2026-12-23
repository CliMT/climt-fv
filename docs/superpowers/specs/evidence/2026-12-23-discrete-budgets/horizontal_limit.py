"""How accurate is scheme.py for smooth flow across the poles?

    python horizontal_limit.py Earth deep 32        planet, deep or shallow, rows; "still" is an Earth without rotation,
                                                   for which the library's vector-invariant operators are shown too

The layers stay fixed and the horizontal grid is refined, so the exact answer is the limit of the scheme at infinite
horizontal resolution. It is evaluated here at single points: each column is solved for its heights as a function of
longitude and latitude, and that function is differentiated automatically. No horizontal difference is involved. Wind,
entropy and surface mass are polynomials in Cartesian coordinates, so they are smooth at the poles, and the flow crosses
them. "f" is the repaired form with the polar filter.
Only the layers' formulas (energy per column, interface values) are the same as in the scheme."""

import sys

import jax
import jax.numpy as jnp
import numpy as np

import scheme as s
from run import polar_filter

NZ = 4
SHARES = jnp.full(NZ, 1 / NZ)


def fields(lam, phi, p):
    """u, v, sigma and mass per unit reference area of the layers in one column."""
    k = np.random.default_rng(7)
    x = jnp.array([jnp.cos(phi) * jnp.cos(lam), jnp.cos(phi) * jnp.sin(lam), jnp.sin(phi)])
    east = jnp.array([-jnp.sin(lam), jnp.cos(lam), 0.])
    north = jnp.array([-jnp.sin(phi) * jnp.cos(lam), -jnp.sin(phi) * jnp.sin(lam), jnp.cos(phi)])
    wind = 12 * (k.standard_normal((NZ, 3)) + k.standard_normal((NZ, 3, 3)) @ x
                 + jnp.einsum("kabc,b,c->ka", k.standard_normal((NZ, 3, 3, 3)), x, x))
    warm = k.standard_normal((NZ, 3)) @ x + jnp.einsum("kab,a,b->k", k.standard_normal((NZ, 3, 3)), x, x)
    T = p.T_ref * (1 + .02 * warm)
    dp = SHARES * (1e5 * (1 + .01 * (k.standard_normal(3) @ x)) - p.p_top)
    p_low = p.p_top + jnp.cumsum(dp)
    sigma = p.cp * jnp.log(T / s.T0) - p.Rg * jnp.log((p_low - .5 * dp) / s.P0)
    return wind @ east, wind @ north, sigma, dp / p.g0


def column_energy(A, B, m, S, z, phi, p):
    r = p.a + (.5 * (z[1:] + z[:-1]) if p.deep else 0.)
    R = r * jnp.cos(phi)
    alpha = (s.volume(z[:-1], p) - s.volume(z[1:], p)) / m
    T = s.T0 * jnp.exp((S / m + p.Rg * jnp.log(p.Rg * s.T0 / (s.P0 * alpha))) / (p.cp - p.Rg))
    layer = (.5 * ((A / R - p.Omega * R)**2 + (B / r)**2) + (p.cp - p.Rg) * T
             + .5 * (s.geopotential(z[1:], p) + s.geopotential(z[:-1], p)))
    return jnp.sum(m * layer) + p.p_top * s.volume(z[0], p)


def column(lam, phi, p):
    """Everything about one column: A, B, m, S, and heights in balance by Newton's method."""
    u, v, sigma, m = fields(lam, phi, p)
    A, B, S = p.a * jnp.cos(phi) * (u + p.Omega * p.a * jnp.cos(phi)), p.a * v, m * sigma

    def slope(x):
        return jax.grad(column_energy, 4)(A, B, m, S, jnp.append(x, 0.), phi, p)[:-1]

    x = p.Rg * p.T_ref / p.g0 * jnp.log(1e5 / (p.p_top + SHARES[0] * jnp.arange(NZ) * (1e5 - p.p_top)))
    for _ in range(9):
        x = x - jnp.linalg.solve(jax.jacfwd(slope)(x), slope(x))
    return A, B, m, S, jnp.append(x, 0.)


def exact(lam, phi, p):
    """dA/dt and dB/dt of the layers in one column, with the pressure torque in flux form."""
    def everything(lam, phi):
        A, B, m, S, z = column(lam, phi, p)
        H_A, H_B, H_m, H_S, H_z = jax.grad(column_energy, (0, 1, 2, 3, 4))(A, B, m, S, z, phi, p)
        V = s.volume(z, p)
        alpha = (V[:-1] - V[1:]) / m
        P = p.Rg * H_S / alpha                                     # dH/dS is the temperature
        return dict(A=A, B=B, m=m, s=S / m, H_m=H_m, T=H_S, V=V, P=P, pV=P * m * alpha, ground=P[-1] + H_z[-1],
                    eastward=H_A, northward=jnp.cos(phi) * H_B, lam_t=H_A / m, phi_t=H_B / m)

    q = everything(lam, phi)
    d_lam = jax.jvp(lambda x: everything(x, phi), (lam,), (1.,))[1]
    d_phi = jax.jvp(lambda y: everything(lam, y), (phi,), (1.,))[1]
    div = d_lam["eastward"] + d_phi["northward"] / jnp.cos(phi)
    W = jnp.concatenate([jnp.zeros(1), -jnp.cumsum(div - SHARES * jnp.sum(div))[:-1], jnp.zeros(1)])

    def through_interfaces(f):
        jump = W[1:-1] * (f[1:] - f[:-1])
        return .5 * (jnp.append(jump, 0.) + jnp.append(0., jump)) / q["m"]

    P_i = jnp.concatenate([jnp.array([p.p_top]), .5 * (q["P"][1:] + q["P"][:-1]), q["ground"][None]])
    slope = P_i * d_lam["V"]
    A_t = (-q["lam_t"] * d_lam["A"] - q["phi_t"] * d_phi["A"] - through_interfaces(q["A"])
           - (d_lam["pV"] - slope[:-1] + slope[1:]) / q["m"])
    B_t = (-q["lam_t"] * d_lam["B"] - through_interfaces(q["B"]) + q["lam_t"] * d_phi["A"]
           - d_phi["H_m"] - q["s"] * d_phi["T"])
    return A_t, B_t


def show(line, errors):
    """Adds the largest error, its row and the rms of each field in ``errors``: (name, error in m/s2, weights)."""
    for wind, error, weight in errors:
        error = 1e4 * np.abs(np.asarray(error))
        row = error.max((0, 2)).argmax()
        rms = np.sqrt((error**2 * weight).mean() / weight.mean())
        line += f"   {wind} {error.max():7.3f} ({min(row, error.shape[1] - 1 - row) + 1:2d}) {rms:.4f}"
    print(line)


def on_grid(function, lam, phi):
    """The values of a function of one column at all points of a grid, layers first."""
    values = jax.jit(jax.vmap(jax.vmap(function)))(*jnp.meshgrid(jnp.asarray(lam), jnp.asarray(phi)))
    return [jnp.moveaxis(q, -1, 0) for q in values]


def library(rows):
    """The error of climt_fv.cgrid's vector-invariant advection for the same winds, without rotation."""
    from climt_fv import cgrid
    from climt_fv.grids.latlon import LatLonGrid

    p, g = s.EARTH._replace(Omega=0., deep=False), s.Grid(2 * rows, rows, NZ)
    edges = np.linspace(-np.pi / 2, np.pi / 2, rows + 1)
    m = cgrid.CGridMetrics.latlon(LatLonGrid(g.phi, edges, 2 * rows, p.a, 1))

    def winds(lam, phi):
        return fields(lam, phi, p)[:2]

    def advection(lam, phi):
        (u, v), cos = winds(lam, phi), jnp.cos(phi)
        d_lam = jax.jvp(lambda x: winds(x, phi), (lam,), (1.,))[1]
        d_phi = jax.jvp(lambda y: winds(lam, y), (phi,), (1.,))[1]
        zeta = (d_lam[1] - d_phi[0] * cos + u * jnp.sin(phi)) / (p.a * cos)
        return (zeta * v - (u * d_lam[0] + v * d_lam[1]) / (p.a * cos),
                -zeta * u - (u * d_phi[0] + v * d_phi[1]) / p.a)

    west_faces, inner = g.lam - .5 * g.dlam, edges[1:-1]
    u = np.asarray(on_grid(winds, west_faces, g.phi)[0])
    v = np.zeros((NZ, rows + 1, 2 * rows))
    v[:, 1:-1] = np.asarray(on_grid(winds, g.lam, inner)[1])
    C_u, C_v = cgrid.pv_flux(cgrid.corner_vorticity(u, v, m), u, v, m, "energy")
    K = cgrid.kinetic_energy(u, v, m)
    show(f"library, vector-invariant, {rows:3d} rows:       ",
         (("u", C_u - cgrid.grad_to_faces(K, -1, m) - on_grid(advection, west_faces, g.phi)[0], g.cos),
          ("v", (C_v - cgrid.grad_to_faces(K, -2, m))[:, 1:-1] - on_grid(advection, g.lam, inner)[1],
           np.cos(inner)[:, None])))


def main(name, depth, rows):
    planets = {"Earth": s.EARTH, "Titan": s.TITAN, "still": s.EARTH._replace(Omega=0.)}
    p, ny = planets[name]._replace(deep=depth == "deep"), int(rows)
    print("error of the wind tendencies in 1e-4 m/s2: largest (row, counted from the nearer pole) and rms by area")
    if name == "still":
        library(ny)
    grid = s.Grid(2 * ny, ny, NZ)
    lam, phi = grid.lam, grid.phi
    half, edge = lam + np.pi / (2 * ny), .5 * (phi[1:] + phi[:-1])
    A, B = on_grid(lambda x, y: column(x, y, p), half, phi)[0], on_grid(lambda x, y: column(x, y, p), lam, edge)[1]
    _, _, m, S, heights = on_grid(lambda x, y: column(x, y, p), lam, phi)
    A_t = on_grid(lambda x, y: exact(x, y, p), half, phi)[0]
    B_t = on_grid(lambda x, y: exact(x, y, p), lam, edge)[1]
    for weighted, variants in ((False, ("",)), (True, ("", "1", "2", "12", "12f"))):
        g = s.Grid(2 * ny, ny, NZ, weighted)
        M = m * g.area
        z = s.hydrostatic_heights(A, B, M, S * g.area, heights, g, p, 4)
        for repairs in variants:
            t = s.tendencies(A, B, M, S * g.area, z, None, g, p, SHARES, repairs=repairs,
                             smooth=polar_filter(g, p) if "f" in repairs else None)
            label = repairs + "3" * weighted or "none"
            errors = ("u", (t["A"] - A_t) / (p.a * g.cos), g.cos), ("v", (t["B"] - B_t) / p.a, np.cos(edge)[:, None])
            show(f"{name} {depth} {ny:3d} rows, repairs {label:4s}:", errors)
    print(f"rms of the exact dv/dt: {1e4 * float(jnp.sqrt(jnp.mean((B_t / p.a)**2))):.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
