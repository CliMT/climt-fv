"""Prototype of a spatial discretisation that conserves total energy and axial angular momentum together.

Evidence for docs/dycore_equations.md, section 6; not model code. True radius r = a + z, any of the four models, C grid
in longitude and latitude, Lorenz staggering, terrain-following mass coordinate. Prognostic, per cell or edge:

    A = r cos(phi) (u + Omega r cos(phi))   u-edges (k, j, i+1/2)
    B = r v                                 v-edges (k, j+1/2, i); no edge at the poles
    M, S = M sigma                          cells (k, j, i), mass per a^2
    z (and w if non-hydrostatic)            interfaces (k-1/2, j, i); the ground is the last one

``energy`` is the only place where the physics enters. Its derivatives give the mass fluxes, the Bernoulli function, the
temperature and hydrostatic balance (Dubos and Tort 2014; Dubos et al. 2015)."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


class Planet(NamedTuple):
    a: float
    Omega: float
    g0: float
    Rg: float
    cp: float
    p_top: float
    T_ref: float            # only for initial states
    deep: bool = True


T0, P0 = 300., 1e5          # reference values in sigma
EARTH = Planet(6.371e6, 7.292e-5, 9.81, 287., 1004., 1e4, 250.)
TITAN = Planet(2.575e6, 4.56e-6, 1.35, 290., 1040., 1e4, 130.)


class Grid:
    def __init__(self, nx, ny, nz, weighted=True):
        self.shape = (nz, ny, nx)
        self.dlam, self.dphi = 2 * np.pi / nx, np.pi / ny
        self.phi = -np.pi / 2 + (np.arange(ny) + .5) * self.dphi
        self.lam = np.arange(nx) * self.dlam
        self.cos = np.cos(self.phi)[:, None]
        self.area = self.cos * self.dlam * self.dphi
        # Weights of the v^2 of a cell's southern and northern edge in its kinetic energy. If they are 1, a polar cell
        # misses half of v^2, because its edge at the pole has length zero.
        edge = np.cos(-np.pi / 2 + np.arange(ny + 1) * self.dphi)[:, None]
        self.south, self.north = (edge[:-1] / self.cos, edge[1:] / self.cos) if weighted else (1. + 0 * self.cos,) * 2


def east(q):
    return jnp.roll(q, -1, -1)


def west(q):
    return jnp.roll(q, 1, -1)


def with_poles(q):
    """Adds the zero values at the two poles to a field on v-edges."""
    zero = jnp.zeros_like(q[..., :1, :])
    return jnp.concatenate([zero, q, zero], -2)


def with_ends(q):
    """Adds zeros at the top and the ground to a field on interior interfaces."""
    return jnp.concatenate([0 * q[:1], q, 0 * q[:1]])


def volume(z, p):
    return ((p.a + z)**3 - p.a**3) / (3 * p.a**2) if p.deep else z


def geopotential(z, p):
    return p.g0 * p.a * z / (p.a + z) if p.deep else p.g0 * z


def thermo(M, S, z, g, p):
    """Pressure and temperature of the cells."""
    alpha = g.area * (volume(z[:-1], p) - volume(z[1:], p)) / M
    log_p = (S / M + p.cp * jnp.log(p.Rg * T0 / (P0 * alpha))) / (p.cp - p.Rg)
    pressure = P0 * jnp.exp(log_p)
    return pressure, pressure * alpha / p.Rg


def interface_mass(M):
    return jnp.concatenate([.5 * M[:1], .5 * (M[1:] + M[:-1])])


def energy(A, B, M, S, z, w, g, p):
    """Total energy plus the work against the lid. Each cell uses its own radius for the winds on its edges, so that
    dH/dz = 0 is a separate problem in every column."""
    r = p.a + (.5 * (z[1:] + z[:-1]) if p.deep else 0 * z[1:])
    R = r * g.cos
    u_e, u_w = A / R - p.Omega * R, west(A) / R - p.Omega * R
    Bp = with_poles(B)
    kinetic = .25 * (u_e**2 + u_w**2) + .25 * (g.north * Bp[:, 1:]**2 + g.south * Bp[:, :-1]**2) / r**2
    potential = .5 * (geopotential(z[1:], p) + geopotential(z[:-1], p))
    internal = (p.cp - p.Rg) * thermo(M, S, z, g, p)[1]
    H = jnp.sum(M * (kinetic + potential + internal)) + p.p_top * jnp.sum(g.area * volume(z[0], p))
    return H if w is None else H + jnp.sum(.5 * interface_mass(M) * w**2)


def derivatives(A, B, M, S, z, w, g, p):
    return jax.grad(energy, argnums=(0, 1, 2, 3, 4))(A, B, M, S, z, w, g, p)


@partial(jax.jit, static_argnums=(5, 6, 7))
def hydrostatic_heights(A, B, M, S, z, g, p, iterations):
    """Newton's method on dH/dz = 0 at fixed A and B: a symmetric tridiagonal system per column."""
    ground, x, N = z[-1:], z[:-1], g.shape[0]

    def residual(x):
        return derivatives(A, B, M, S, jnp.concatenate([x, ground]), None, g, p)[4][:-1]

    def newton(x, _):
        probes = jnp.stack([jax.jvp(residual, (x,), (jnp.zeros_like(x).at[m::3].set(1.),))[1] for m in range(3)])
        J = jnp.zeros((N,) + x.shape)
        for off in (-1, 0, 1):
            row = np.arange(max(0, -off), min(N, N - off))
            J = J.at[row, row + off].set(probes[(row + off) % 3, row])
        rhs = jnp.moveaxis(residual(x), 0, -1)[..., None]
        return x - jnp.moveaxis(jnp.linalg.solve(jnp.moveaxis(J, (0, 1), (-2, -1)), rhs)[..., 0], -1, 0), None

    x, _ = jax.lax.scan(newton, x, None, length=iterations)
    return jnp.concatenate([x, ground])


def tendencies(A, B, M, S, z, w, g, p, b, torque="flux", tracer="centred", momentum="centred",
               repairs="12", smooth=None, polar=None):
    """Time derivatives, with b_k the layers' fixed shares of the column mass.

    torque   "flux":   the pressure torque is a difference of face values: angular momentum is exact, and the work it
                       fails to do, with that of vertical transport, is returned as heat, so energy is exact too.
             "energy": the pressure force from the energy's derivatives: energy is exact but for vertical transport.
    tracer, momentum:  "centred" or "upwind" face values of sigma, and of A in the horizontal.
    repairs  which repairs for flow across the poles to use, "" for none. "3" is the sum around the pole, for a Grid
             with ``weighted=False``; Grid's ``weighted`` is the older form of it, which leaves a false heating in the
             polar rows. All three are needed for accuracy; the budgets are exact with any of them.
    smooth, polar      two ways to use a polar filter, a symmetric linear map of each row that keeps its sum, on ny
             rows, or on ny + 1 with the poles. At most one of them; both act on mass x acceleration at the end.
             ``smooth`` acts on the velocities before they carry mass. The work of the forces is then the same either
             way, so nothing is lost. ``polar`` acts on the mass fluxes. The work it withholds is returned as heat."""
    if smooth is not None and polar is not None:
        raise ValueError("give smooth (filters the velocity) or polar (filters the mass flux), not both")
    H_A, H_B, H_M, H_S, H_z = derivatives(A, B, M, S, z, w, g, p)
    F, G = H_A / g.dlam, with_poles(H_B / g.dphi)                  # mass fluxes across u- and v-edges
    M_u, M_v = .5 * (M + east(M)), .5 * ((g.south * M)[:, 1:] + (g.north * M)[:, :-1])
    if smooth is not None:
        F, G = M_u * smooth(F / M_u), with_poles(M_v * smooth(with_poles(G[:, 1:-1] / M_v))[:, 1:-1])
    if polar is not None:
        F, G = polar(F), polar(G)
    s = S / M
    s_x, s_y, s_z = .5 * (s + east(s)), .5 * (s[:, 1:] + s[:, :-1]), .5 * (s[1:] + s[:-1])

    div = F - west(F) + G[:, 1:] - G[:, :-1]
    column = -jnp.sum(div, 0)
    W = with_ends(-jnp.cumsum(div + b[:, None, None] * column, 0)[:-1])      # downward, across interfaces
    if tracer == "upwind":
        s_x = jnp.where(F > 0, s, east(s))
        s_y = jnp.where(G[:, 1:-1] > 0, s[:, :-1], s[:, 1:])
        s_z = jnp.where(W[1:-1] > 0, s[:-1], s[1:])
    Fs, Gs, Ws = F * s_x, G * with_poles(s_y), W * with_ends(s_z)
    M_t = -div - (W[1:] - W[:-1])
    S_t = -(Fs - west(Fs)) - (Gs[:, 1:] - Gs[:, :-1]) - (Ws[1:] - Ws[:-1])
    heat = jnp.zeros_like(M)

    lam_t, phi_t = F * g.dlam / M_u, G[:, 1:-1] * g.dphi / M_v     # angular velocities

    # For each face of a momentum cell: flux x difference is the advection, mean velocity x difference is its work.
    # Faces of u-cells are at cell centres, corners and interfaces.
    dA_x, dA_y, dA_z = A - west(A), A[:, 1:] - A[:, :-1], A[1:] - A[:-1]
    flux_x, flux_y = .5 * (F + west(F)), .5 * (G + east(G))[:, 1:-1]
    R = (p.a + (.25 * (z[1:] + z[:-1] + east(z[1:] + z[:-1])) if p.deep else 0 * M)) * g.cos       # of the u-edges
    R_s, R_n, spin = R[:, :-1], R[:, 1:], A / R**2 - p.Omega
    # Any face value of A conserves both. The mean makes the curvature force 4/3 too large next to a pole.
    A_y = .5 * (A[:, 1:] + A[:, :-1])
    if "1" in repairs:
        A_y = R_s * R_n * ((R_s * spin[:, :-1] + R_n * spin[:, 1:]) / (R_s + R_n) + p.Omega)
    a_x, to_n, to_s = flux_x * dA_x, with_poles(flux_y * (A_y - A[:, :-1])), with_poles(flux_y * (A[:, 1:] - A_y))
    a_z = with_ends(.5 * (W + east(W))[1:-1] * dA_z)
    advect_A = .5 * (a_x + east(a_x) + a_z[1:] + a_z[:-1]) + to_n[:, 1:] + to_s[:, :-1]
    work_x = .5 * (lam_t + west(lam_t)) * dA_x
    work_y = lam_t[:, :-1] * (A_y - A[:, :-1]) + lam_t[:, 1:] * (A[:, 1:] - A_y)
    if "2" in repairs:
        # That face value misses a flux of A that is the same on every row edge, except at the pole, where there is
        # none. A zonal flux in the polar row makes up for it: it telescopes, and its work is a difference of cubes.
        cap = np.array([0, -1])
        weight = jnp.mean(M[:, cap], -1, keepdims=True) / g.area[cap] * g.cos[cap]**2
        weight = weight * jnp.mean(R[:, cap]**2, -1, keepdims=True)
        l_w, l_e = west(lam_t[:, cap]), lam_t[:, cap]
        flux = weight * (l_w**2 + l_w * l_e + l_e**2) / 6
        advect_A = advect_A.at[:, cap].add(-(east(flux) - flux))
    work_z = .5 * (lam_t[1:] + lam_t[:-1]) * dA_z
    if momentum == "upwind":
        d_x, d_y = -.5 * jnp.abs(flux_x) * dA_x, -.5 * jnp.abs(flux_y) * dA_y          # flux minus centred flux
        if "1" in repairs:
            d_y = -.5 * jnp.abs(flux_y) * R_s * R_n * (spin[:, 1:] - spin[:, :-1])
        advect_A = advect_A + east(d_x) - d_x + with_poles(d_y)[:, 1:] - with_poles(d_y)[:, :-1]
        heat = heat - d_x * (lam_t - west(lam_t))
        q = with_poles(d_y * (lam_t[:, 1:] - lam_t[:, :-1]))
        q = .5 * (q[:, 1:] + q[:, :-1])
        heat = heat - .5 * (q + west(q))

    # Faces of v-cells are at corners, cell centres and interfaces. Next to a pole the face value is the edge's own B.
    dB_x, dB_z = east(B) - B, B[1:] - B[:-1]
    dB_y = with_poles(B[:, 1:] - B[:, :-1])
    b_x, b_y = .5 * (F[:, 1:] + F[:, :-1]) * dB_x, .5 * (G[:, 1:] + G[:, :-1]) * dB_y
    b_z = with_ends(.5 * (W[:, 1:] + W[:, :-1])[1:-1] * dB_z)
    advect_B = .5 * (b_x + west(b_x) + b_y[:, 1:] + b_y[:, :-1] + b_z[1:] + b_z[:-1])
    work_bx = with_poles(.5 * (phi_t + east(phi_t)) * dB_x)
    work_by = .5 * (with_poles(phi_t)[:, 1:] + with_poles(phi_t)[:, :-1]) * dB_y
    work_bz = with_poles(.5 * (phi_t[1:] + phi_t[:-1]) * dB_z)

    # The forces that make the work of the horizontal fluxes vanish: pressure, gravity, curvature and rotation in one.
    force_A = (east(H_M) - H_M + s_x * (east(H_S) - H_S) - .5 * (work_x + east(work_x))
               - .5 * (work_bx[:, 1:] + work_bx[:, :-1]))
    force_B = (H_M[:, 1:] - H_M[:, :-1] + s_y * (H_S[:, 1:] - H_S[:, :-1]) - .5 * (work_by[:, 1:] + work_by[:, :-1])
               - .5 * (work_y + west(work_y)))
    if "3" in repairs:
        # With a plain mean of v^2 (Grid's weighted=False) the edges next to the poles feel a spurious force of v^2/4.
        # The same total work around the pole, spread as v, vanishes for uniform flow over it.
        ends, sign = np.array([0, -1]), np.array([1., -1.])[:, None]
        g_1, v_1, q = G[:, 1:-1][:, ends], phi_t[:, ends], .25 * sign * phi_t[:, ends] * B[:, ends]
        size = jnp.sum(g_1 * v_1, -1, keepdims=True)
        total = jnp.sum(g_1 * q, -1, keepdims=True) / jnp.where(size > 0, size, 1.)
        force_B = force_B.at[:, ends].add(v_1 * total - q)
    vertical = (H_M[1:] - H_M[:-1] + s_z * (H_S[1:] - H_S[:-1]) - .5 * (work_z + west(work_z))
                - .5 * (work_bz[:, 1:] + work_bz[:, :-1]))
    out = {}
    if w is not None:
        mass = interface_mass(M)
        lift = H_z[:-1] / mass                                     # minus the net vertical force per unit mass
        w_t, z_t = -lift, w

        def to_interfaces(q):
            return jnp.concatenate([.5 * q[:1], .5 * (q[1:] + q[:-1])])

        def to_layers(q):
            return .5 * (q + jnp.concatenate([q[1:], 0 * q[:1]]))

        F_w, G_w, W_l = to_interfaces(F), to_interfaces(G), .5 * (W[1:] + W[:-1])
        vertical_l = 0
        for sign, q, mate in ((1, w, w), (-1, z[:-1], lift)):      # sign only documents which equation is advanced
            d_x, d_y = east(q) - q, q[:, 1:] - q[:, :-1]
            d_z = jnp.concatenate([q[1:] - q[:-1], 0 * q[:1]])
            t_x, t_y, t_z = F_w * d_x, with_poles(G_w[:, 1:-1] * d_y), W_l * d_z
            above = jnp.concatenate([0 * t_z[:1], t_z[:-1]])
            advection = .5 * (t_x + west(t_x) + t_y[:, 1:] + t_y[:, :-1] + t_z + above) / mass
            if sign == 1:
                w_t = w_t - advection
            else:
                z_t = z_t - advection
            force_A = force_A - to_layers(.5 * (mate + east(mate)) * d_x)
            force_B = force_B - to_layers(.5 * (mate[:, 1:] + mate[:, :-1]) * d_y)
            vertical_l = vertical_l + .5 * (mate + jnp.concatenate([mate[1:], mate[-1:]])) * d_z
        vertical = vertical - .5 * (vertical_l[1:] + vertical_l[:-1])
        out.update(w=w_t, z=z_t)

    pressure, T = thermo(M, S, z, g, p)
    if torque == "flux":
        V = volume(z, p)
        dV = V[:-1] - V[1:]
        V_z = (1 + z[-1] / p.a)**2 if p.deep else 1.
        ground = pressure[-1] + derivatives(A, B, M, S, z, None, g, p)[4][-1] / (g.area * V_z)
        p_i = jnp.concatenate([jnp.full_like(z[:1], p.p_top), .5 * (pressure[1:] + pressure[:-1]), ground[None]])
        on_slope = .5 * (p_i + east(p_i)) * (east(V) - V)
        flux_form = g.area * (east(pressure * dV) - pressure * dV - on_slope[:-1] + on_slope[1:]) / M_u
        lost = F * (force_A - flux_form)
        heat = heat - .5 * (lost + west(lost))
        lost = with_ends(W[1:-1] * vertical)
        heat = heat - .5 * (lost[1:] + lost[:-1])
        force_A = flux_form
        out["mountain_torque"] = -jnp.sum(g.area * on_slope[-1]) / g.dlam
        out["adiabatic"] = with_ends(W[1:-1] * .5 * (p.Rg * T[1:] / pressure[1:] + p.Rg * T[:-1] / pressure[:-1])
                                     * (pressure[1:] - pressure[:-1]))
    push_A, push_B = -advect_A - M_u * force_A / g.dlam, -advect_B - M_v * force_B / g.dphi
    if smooth is not None:
        push_A, push_B = smooth(push_A), smooth(with_poles(push_B))[:, 1:-1]
    if polar is not None:
        # The budget above closes for the filtered fluxes. What the filtered forces do on the true winds instead is
        # made up by heat, edge by edge.
        raw_A, raw_B = push_A, push_B
        push_A, push_B = polar(raw_A), polar(with_poles(raw_B))[:, 1:-1]
        lost = H_A / M_u * push_A - lam_t * raw_A
        heat = heat - .5 * (lost + west(lost))
        lost = with_poles(H_B / M_v * push_B - phi_t * raw_B)
        heat = heat - .5 * (lost[:, 1:] + lost[:, :-1])
    out.update(A=push_A / M_u, B=push_B / M_v, M=M_t, S=S_t + heat / T,
               heat=heat, W=W)
    out["MA"] = M_u * out["A"] + A * .5 * (M_t + east(M_t))        # tendency of the angular momentum of a u-cell
    return out


def vector_invariant_MA(A, B, M, S, z, g, p, out):
    """The same tendency from the energy-conserving vector-invariant form: vorticity flux and Bernoulli gradient."""
    _, H_B, H_M, H_S, _ = derivatives(A, B, M, S, z, None, g, p)
    G, W, s = with_poles(H_B / g.dphi), out["W"], S / M
    circulation = (east(B) - B) * g.dphi - (A[:, 1:] - A[:, :-1]) * g.dlam
    corner_mass = .25 * (M[:, 1:] + M[:, :-1] + east(M[:, 1:] + M[:, :-1]))
    vortex = with_poles(circulation / corner_mass * .5 * (G + east(G))[:, 1:-1])
    a_z = with_ends(.5 * (W + east(W))[1:-1] * (A[1:] - A[:-1]))
    M_u = .5 * (M + east(M))
    A_t = (.5 * (vortex[:, 1:] + vortex[:, :-1]) - (east(H_M) - H_M) - .5 * (s + east(s)) * (east(H_S) - H_S)) / g.dlam
    return M_u * A_t - .5 * (a_z[1:] + a_z[:-1]) + A * .5 * (out["M"] + east(out["M"]))


def vector_invariant(A, B, M, S, z, g, p, b):
    """Tendencies of the same hydrostatic model in the energy-conserving vector-invariant form."""
    H_A, H_B, H_M, H_S, _ = derivatives(A, B, M, S, z, None, g, p)
    out = tendencies(A, B, M, S, z, None, g, p, b, torque="energy")          # mass and entropy move in the same way
    F, W, s = H_A / g.dlam, out["W"], S / M
    A_t = vector_invariant_MA(A, B, M, S, z, g, p, out)
    M_u, M_v = .5 * (M + east(M)), .5 * ((g.south * M)[:, 1:] + (g.north * M)[:, :-1])
    circulation = (east(B) - B) * g.dphi - (A[:, 1:] - A[:, :-1]) * g.dlam
    corner_mass = .25 * (M[:, 1:] + M[:, :-1] + east(M[:, 1:] + M[:, :-1]))
    vortex = circulation / corner_mass * .5 * (F[:, 1:] + F[:, :-1])
    b_z = with_ends(.5 * (W[:, 1:] + W[:, :-1])[1:-1] * (B[1:] - B[:-1]))
    B_t = (-.5 * (vortex + west(vortex)) - (H_M[:, 1:] - H_M[:, :-1])
           - .5 * (s[:, 1:] + s[:, :-1]) * (H_S[:, 1:] - H_S[:, :-1])) / g.dphi - .5 * (b_z[1:] + b_z[:-1]) / M_v
    M_t = out["M"]
    return dict(A=(A_t - A * .5 * (M_t + east(M_t))) / M_u, B=B_t, M=M_t, S=out["S"], heat=out["heat"], W=W, MA=A_t)


# ------------------------------------------------------------------ states


def state(u, v, T, p_ground, z_ground, g, p, shares=None):
    """(A, B, M, S, z) and the layers' mass shares (equal by default), with z in balance."""
    b = np.full(g.shape[0], 1 / g.shape[0]) if shares is None else shares
    dp = b[:, None, None] * (p_ground - p.p_top)
    p_low = p.p_top + np.cumsum(dp, 0)
    s = p.cp * np.log(T / T0) - p.Rg * np.log((p_low - .5 * dp) / P0)
    M = dp / p.g0 * g.area
    dz = p.Rg * T / p.g0 * np.log(p_low / (p_low - dp))
    z = z_ground + np.concatenate([np.cumsum(dz[::-1], 0)[::-1], 0 * dz[:1]])
    A, B = p.a * g.cos * (u + p.Omega * p.a * g.cos), p.a * v
    A, B, M, S, z, b = [jnp.asarray(q) for q in (A, B, M, s * M, z, b)]
    return A, B, M, S, hydrostatic_heights(A, B, M, S, z, g, p, 8), b


def rough_state(g, p, seed=0):
    """Independent random numbers in every cell, over random terrain."""
    k, (nz, ny, nx) = np.random.default_rng(seed), g.shape
    z_ground = 500 * k.random((ny, nx))
    p_ground = 1e5 * np.exp(-z_ground * p.g0 / (p.Rg * p.T_ref)) * (1 + .02 * k.standard_normal((ny, nx)))
    return state(30 * k.standard_normal(g.shape), 30 * k.standard_normal((nz, ny - 1, nx)),
                 p.T_ref * (1 + .05 * k.standard_normal(g.shape)), p_ground, z_ground, g, p)


def smooth_state(g, p, seed):
    """A jet, a temperature gradient, and waves of zonal wavenumbers 1-7 (10 m/s, a few K) over flat ground."""
    nz, ny, nx = g.shape
    eta = ((np.arange(nz) + .5) / nz)[:, None, None]
    phi, lam = g.phi[None, :, None], g.lam[None, None, :]
    earth = p.a > 5e6

    def waves(phi, lam, field):
        k, total = np.random.default_rng(100 * seed + field), 0
        for m in range(1, 8):
            for n in range(3):
                amplitude, phase = k.standard_normal(), k.uniform(0, 2 * np.pi)
                tilt, depth = k.standard_normal(), k.uniform(.5, 1)
                total = total + (.62 * amplitude * np.cos(m * lam + phase + 2 * tilt * eta + (n + 1) * phi)
                                 * np.cos(phi)**max(m, 2) * np.cos((n + .5) * np.pi * depth * eta))
        return total

    u = (30 if earth else 60) * (1 - eta) * np.sin(2 * phi)**2 + 10 * waves(phi, lam + .5 * g.dlam, 1)
    v = 10 * waves(.5 * (g.phi[1:] + g.phi[:-1])[None, :, None], lam, 2)
    T = (p.T_ref + (30 if earth else 10) * (eta - .6) - (30 * eta if earth else 5) * np.sin(phi)**2
         + (5 if earth else 2) * waves(phi, lam, 3))
    return state(u, v, T, 1e5 + 800 * waves(phi, lam, 4)[-1], np.zeros((ny, nx)), g, p)
