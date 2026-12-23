"""Prototype of compressible convection in a doubly periodic box: dry, with a dilute, or with a non-dilute condensible.

Evidence for the Rayleigh-Benard hierarchy; not model code. It is the 3-D prototype of 2026-12-23-discrete-budgets on a
plane, with the condensible, molecular fluxes and a surface added. Total-mass coordinate, level 0 at the top, C grid
with u and v on western and southern faces, heights z (and w) on interfaces, constant pressure at the top.

    M   kg/m2 of a layer        S = M sigma, sigma = cp(q) ln(T/T0) - R(q) ln(p/p0)        Q = M q
    surface: energy Es (J/m2) and water Ws (kg/m2) of a slab, Es = cs Ts + Ws hc(Ts)

Every process other than motion states the mass, water, momentum and energy it brings to a cell; ``close`` turns them
into the change of S. That is the only place where heating enters."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
T0, P0 = 300., 1e5


class Model(NamedTuple):
    shape: tuple                    # nz, ny, nx
    size: tuple                     # m, in x and y
    hydrostatic: bool = False
    dilute: bool = False            # condensible without mass, heat capacity or gas constant of its own
    moist: bool = True
    scheme: str = "centred"         # or "upwind"
    remainder: bool = True          # return the work that the flux forms fail to do as heat
    surface: str = "plate"          # diffusion from a plate at Ts, or "bulk" formula; "slab": bulk, and Ts evolves
    lid: str = "plate"              # diffusion to a plate at T_top, or "insulated"
    convert: str = "stage"          # turn sources into S with each stage's state, or with that at the "start" of a step


class Params(NamedTuple):
    g: float = 9.81
    Rd: float = 287.
    cpd: float = 1004.
    Rv: float = 461.5
    cpv: float = 1860.
    cc: float = 4186.               # condensate
    L0: float = 2.5e6               # at T0
    e0: float = 3533.               # saturation pressure at T0
    p_top: float = 3.7e4
    mu: float = 40.                 # dynamic viscosity, kg/m/s
    Pr: float = 1.
    T_top: float = 220.
    T_ground: float = 320.
    exchange: float = .5            # transfer velocity of the bulk formula, m/s
    tau: float = 20.                # condensation time, s
    cs: float = 1e6                 # slab heat capacity, J/m2/K


class State(NamedTuple):
    u: jax.Array
    v: jax.Array
    M: jax.Array
    S: jax.Array
    Q: jax.Array
    z: jax.Array
    w: jax.Array
    Es: jax.Array
    Ws: jax.Array


def xm(q): return jnp.roll(q, 1, -1)
def xp(q): return jnp.roll(q, -1, -1)
def ym(q): return jnp.roll(q, 1, -2)
def yp(q): return jnp.roll(q, -1, -2)


def ends(q):
    return jnp.concatenate([0 * q[:1], q, 0 * q[:1]])


def mixture(q, m, p):
    if m.dilute:
        return p.Rd, p.cpd
    return p.Rd + (p.Rv - p.Rd) * q, p.cpd + (p.cpv - p.cpd) * q


def thermo(M, S, Q, z, m, p):
    alpha = (z[:-1] - z[1:]) / M
    R, cp = mixture(Q / M, m, p)
    pressure = P0 * jnp.exp((S / M + cp * jnp.log(R * T0 / (P0 * alpha))) / (cp - R))
    return pressure, pressure * alpha / R


def latent(T, p):
    return p.L0 + (p.cpv - p.cc) * (T - T0)


def vapour_pressure(T, m, p):
    """Clausius-Clapeyron with the latent heat of ``latent``; constant latent heat if dilute."""
    if m.dilute:
        return p.e0 * jnp.exp(p.L0 / p.Rv * (1 / T0 - 1 / T))
    a = p.L0 - (p.cpv - p.cc) * T0
    return p.e0 * jnp.exp(a / p.Rv * (1 / T0 - 1 / T) + (p.cpv - p.cc) / p.Rv * jnp.log(T / T0))


def saturation(pressure, T, m, p):
    """Mass fraction at saturation; 1 where the condensible boils."""
    ratio, e = p.Rd / p.Rv, vapour_pressure(T, m, p)
    if m.dilute:
        return ratio * e / pressure
    return jnp.where(e < pressure, ratio * e / (pressure - (1 - ratio) * jnp.minimum(e, pressure)), 1.)


def interface_mass(M):
    return jnp.concatenate([.5 * M[:1], .5 * (M[1:] + M[:-1])])


def winds(s, m):
    """Kinetic energy per unit mass of the layers."""
    K = .25 * (s.u**2 + xp(s.u)**2 + s.v**2 + yp(s.v)**2)
    if not m.hydrostatic:
        w = jnp.concatenate([s.w, 0 * s.w[:1]])
        K = K + .25 * (w[1:]**2 + w[:-1]**2)
    return K


def energy(M, S, Q, z, s, m, p):
    """Energy of the air plus the work against the lid, J/m2 averaged over the box."""
    R, cp = mixture(Q / M, m, p)
    T = thermo(M, S, Q, z, m, p)[1]
    e = winds(s, m) + .5 * p.g * (z[1:] + z[:-1]) + (cp - R) * T + (p.L0 * Q / M if m.dilute else 0.)
    return (jnp.sum(M * e) + p.p_top * jnp.sum(z[0])) / z[0].size


def total_energy(s, m, p):
    return energy(s.M, s.S, s.Q, s.z, s, m, p) + jnp.mean(s.Es)


def heights(M, S, Q, m, p):
    """Hydrostatic z."""
    interfaces = p.p_top + p.g * jnp.concatenate([0 * M[:1], jnp.cumsum(M, 0)])
    pressure = .5 * (interfaces[1:] + interfaces[:-1])
    R, cp = mixture(Q / M, m, p)
    T = T0 * jnp.exp((S / M + R * jnp.log(pressure / P0)) / cp)
    return jnp.concatenate([jnp.cumsum((R * T / pressure * M)[::-1], 0)[::-1], 0 * M[:1]])


def slab_temperature(s, m, p):
    if m.surface != "slab":
        return jnp.full(s.Es.shape, p.T_ground)
    if m.dilute:
        return s.Es / p.cs
    # hc(T) = cpv T - L(T)
    return (s.Es + s.Ws * (p.L0 - (p.cpv - p.cc) * T0)) / (p.cs + s.Ws * p.cc)


def spread(face, minus):
    """Half of a quantity on a face to each of the two cells beside it."""
    return .5 * (face + minus(face))


def sources(s, m, p):
    """Mass, water, energy per second and m2 brought to each layer by rain, molecular fluxes and the surface; the
    forces on u, v, w; and the same for the slab."""
    nz, ny, nx = m.shape
    dx, dy = m.size[0] / nx, m.size[1] / ny
    pressure, T = thermo(s.M, s.S, s.Q, s.z, m, p)
    dz, q = s.z[:-1] - s.z[1:], s.Q / s.M
    M_t, Q_t, E_t = jnp.zeros_like(s.M), jnp.zeros_like(s.M), jnp.zeros_like(s.M)
    Ts, bulk = slab_temperature(s, m, p), m.surface != "plate"
    k, D = p.mu * p.cpd / p.Pr, p.mu / p.Pr
    di = .5 * (dz[1:] + dz[:-1])

    def diffuse(c, flux_h, lower=None, upper=None):
        """Convergence of -coefficient * grad c, and the flux in z (downward) on the interfaces."""
        fx, fy = -flux_h * .5 * (dz + xm(dz)) * (c - xm(c)) / dx, -flux_h * .5 * (dz + ym(dz)) * (c - ym(c)) / dy
        fz = -flux_h * (c[1:] - c[:-1]) / di
        top = 0 * c[:1] if upper is None else -flux_h * 2 * (c[:1] - upper) / dz[:1]
        low = 0 * c[:1] if lower is None else -flux_h * 2 * (lower - c[-1:]) / dz[-1:]
        fz = jnp.concatenate([top, fz, low])
        return -(xp(fx) - fx) / dx - (yp(fy) - fy) / dy - (fz[1:] - fz[:-1]), (fx, fy, fz)

    conduct, (_, _, heat_z) = diffuse(T, k, None if bulk else Ts, p.T_top if m.lid == "plate" else None)
    E_t = E_t + conduct
    slab_E, slab_W = 0 * Ts, 0 * Ts
    evaporation = 0 * Ts
    if m.moist:
        wet, (fx, fy, fz) = diffuse(q, D)
        Q_t = Q_t + wet
        # Vapour moving one way and dry air the other carry the difference of their enthalpies.
        carried = p.L0 + 0 * T if m.dilute else (p.cpv - p.cpd) * T
        ex, ey = fx * .5 * (carried + xm(carried)), fy * .5 * (carried + ym(carried))
        ez = ends(fz[1:-1] * .5 * (carried[1:] + carried[:-1]))
        E_t = E_t - (xp(ex) - ex) / dx - (yp(ey) - ey) / dy - (ez[1:] - ez[:-1])
        qs = saturation(pressure, T, m, p)
        rain = s.M * jnp.maximum(q - qs, 0.) / p.tau
        # A dilute condensate leaves with nothing; its latent heat is already counted as that of the vapour.
        each = p.cpv * T - latent(T, p) + winds(s, m) + .5 * p.g * (s.z[1:] + s.z[:-1])
        out = 0 * rain if m.dilute else rain * each
        Q_t, E_t = Q_t - rain, E_t - out
        slab_E, slab_W = slab_E + jnp.sum(out, 0), slab_W + jnp.sum(rain, 0)
        if bulk:
            # Bulk formula on the vapour's partial pressure, which holds up to boiling (Pierrehumbert and Ding 2016).
            R = p.Rd if m.dilute else mixture(q[-1], m, p)[0]
            partial_pressure = q[-1] * p.Rv / R * pressure[-1]
            evaporation = p.exchange * (vapour_pressure(Ts, m, p) - partial_pressure) / (p.Rv * T[-1])
            into = evaporation * (p.L0 if m.dilute else p.cpv * Ts)
            Q_t, E_t = Q_t.at[-1].add(evaporation), E_t.at[-1].add(into)
            slab_E, slab_W = slab_E - into, slab_W - evaporation
        if not m.dilute:
            M_t = (M_t - rain).at[-1].add(evaporation)
    if bulk:
        rho = s.M[-1] / dz[-1]
        _, cp = mixture(q, m, p)
        sensible = rho * p.exchange * (cp[-1] if not m.dilute and m.moist else p.cpd) * (Ts - T[-1])
        E_t = E_t.at[-1].add(sensible)
        slab_E = slab_E - sensible
    else:
        slab_E = slab_E + heat_z[-1]
    # Forces: viscosity and drag; vapour leaves the surface at rest, so it takes up momentum.
    X = []
    for c, minus in ((s.u, xm), (s.v, ym)):
        def at(a): return .5 * (a + minus(a))
        h = at(dz)
        fx, fy = -p.mu * .5 * (h + xm(h)) * (c - xm(c)) / dx, -p.mu * .5 * (h + ym(h)) * (c - ym(c)) / dy
        fz = -p.mu * (c[1:] - c[:-1]) / at(di)
        drag = at(s.M[-1] / dz[-1]) * p.exchange * c[-1:] if bulk else p.mu * 2 * c[-1:] / h[-1:]
        fz = jnp.concatenate([-p.mu * 2 * c[:1] / h[:1], fz, drag])
        force = -(xp(fx) - fx) / dx - (yp(fy) - fy) / dy - (fz[1:] - fz[:-1])
        X.append(force.at[-1].add(-at(evaporation if not m.dilute else 0 * Ts) * c[-1]))
    w = s.w
    if m.hydrostatic:
        X.append(0 * w)
    else:
        h = interface_mass(dz)
        fx, fy = -p.mu * .5 * (h + xm(h)) * (w - xm(w)) / dx, -p.mu * .5 * (h + ym(h)) * (w - ym(w)) / dy
        fz = -p.mu * (jnp.concatenate([w[1:], 0 * w[:1]]) - w) / dz
        X.append(-(xp(fx) - fx) / dx - (yp(fy) - fy) / dy - (fz - jnp.concatenate([0 * fz[:1], fz[:-1]])))
    # The top plate takes heat; the ground's share is in the slab.
    return dict(M=M_t, Q=Q_t, E=E_t, X=X, Es=slab_E, Ws=slab_W, lid=-heat_z[0],
                rain=jnp.sum(rain, 0) if m.moist else 0 * Ts, evaporation=evaporation)


def close(src, s, slopes, m):
    """The change of S that makes the energy of each layer change by what the sources bring."""
    H_M, H_S, H_Q, _ = slopes
    X_u, X_v, X_w = src["X"]
    work = spread(s.u * X_u, xp) + spread(s.v * X_v, yp)
    if not m.hydrostatic:
        lost = s.w * X_w                                        # shared between the layers above and below
        lost = jnp.concatenate([lost, 0 * lost[:1]])
        share = jnp.ones(len(lost)).at[0].set(2.)[:, None, None]
        work = work + .5 * (share * lost)[:-1] + .5 * lost[1:]
    return (src["E"] - H_M * src["M"] - H_Q * src["Q"] - work) / H_S


def motion(s, slopes, M_src, m, p, b):
    """Adiabatic motion. ``M_src`` moves the coordinate surfaces with the mass that sources add."""
    nz, ny, nx = m.shape
    dx, dy = m.size[0] / nx, m.size[1] / ny
    H_M, H_S, H_Q, H_z = slopes
    pressure, T = thermo(s.M, s.S, s.Q, s.z, m, p)
    M_u, M_v = .5 * (s.M + xm(s.M)), .5 * (s.M + ym(s.M))
    F, G = M_u * s.u, M_v * s.v
    div = (xp(F) - F) / dx + (yp(G) - G) / dy - M_src
    W = ends(-jnp.cumsum(div - b * jnp.sum(div, 0), 0)[:-1])     # downward
    M_t = -div - (W[1:] - W[:-1])
    heat = jnp.zeros_like(s.M)

    def faces(c):
        if m.scheme == "centred":
            return .5 * (c + xm(c)), .5 * (c + ym(c)), .5 * (c[1:] + c[:-1])

        def third(a, b_, c_, d, U): return (7 * (b_ + c_) - a - d) / 12 + jnp.sign(U) * (d - 3 * c_ + 3 * b_ - a) / 12
        wide = jnp.concatenate([c[:1], c, c[-1:]])
        return (third(xm(xm(c)), xm(c), c, xp(c), F), third(ym(ym(c)), ym(c), c, yp(c), G),
                third(wide[:-3], wide[1:-2], wide[2:-1], wide[3:], W[1:-1]))

    B = H_M - winds(s, m)
    force_u, force_v, vertical = B - xm(B), B - ym(B), B[1:] - B[:-1]
    out = {}
    for name, total, slope in (("S", s.S, H_S), ("Q", s.Q, H_Q)):
        c = total / s.M
        c_x, c_y, c_z = faces(c)
        fx, fy, fz = F * c_x, G * c_y, W * ends(c_z)
        out[name] = -(xp(fx) - fx) / dx - (yp(fy) - fy) / dy - (fz[1:] - fz[:-1])
        force_u, force_v = force_u + c_x * (slope - xm(slope)), force_v + c_y * (slope - ym(slope))
        vertical = vertical + c_z * (slope[1:] - slope[:-1])

    push, bias = [], m.scheme == "upwind"
    for c, minus, plus in ((s.u, xm, xp), (s.v, ym, yp)):
        U, V, W_c = .5 * (F + minus(F)), .5 * (G + minus(G)), .5 * (W + minus(W))
        ax, ay, az = U * (c - xm(c)) / dx, V * (c - ym(c)) / dy, W_c[1:-1] * (c[1:] - c[:-1])
        t = -.5 * (ax + xp(ax) + ay + yp(ay)) - .5 * (ends(az)[1:] + ends(az)[:-1])
        if bias:
            d_x = jnp.abs(U) / 12 * (xp(c) - 3 * c + 3 * xm(c) - xm(xm(c))) / dx
            d_y = jnp.abs(V) / 12 * (yp(c) - 3 * c + 3 * ym(c) - ym(ym(c))) / dy
            wide = jnp.concatenate([c[:1], c, c[-1:]])
            d_z = ends(jnp.abs(W_c[1:-1]) / 12 * (wide[3:] - 3 * wide[2:-1] + 3 * wide[1:-2] - wide[:-3]))
            t = t - (xp(d_x) - d_x) - (yp(d_y) - d_y) - (d_z[1:] - d_z[:-1])
            loss = (-spread(d_x * (c - xm(c)), xp) - spread(d_y * (c - ym(c)), yp)
                    - spread(d_z * jnp.concatenate([0 * c[:1], c[1:] - c[:-1], 0 * c[:1]]),
                             lambda a: jnp.concatenate([a[1:], a[:1]]))[:-1])
            heat = heat + spread(loss, plus)
        push.append(t)

    dz = s.z[:-1] - s.z[1:]
    p_i = jnp.concatenate([jnp.full_like(s.z[:1], p.p_top), .5 * (pressure[1:] + pressure[:-1]), pressure[-1:]])
    if not m.hydrostatic:
        mass = interface_mass(s.M)
        lift = H_z[:-1] / mass
        F_w, G_w = (jnp.concatenate([.5 * a[:1], .5 * (a[1:] + a[:-1])]) for a in (F, G))
        W_l = .5 * (W[1:] + W[:-1])

        def material(c):
            """Advection of an interface quantity (0 or fixed at the ground)."""
            ax, ay = F_w * (c - xm(c)) / dx, G_w * (c - ym(c)) / dy
            below = jnp.concatenate([c[1:], 0 * c[:1]])
            az = W_l * (below - c)
            return .5 * (ax + xp(ax) + ay + yp(ay) + az + jnp.concatenate([0 * az[:1], az[:-1]])) / mass

        z = s.z[:-1]
        out["w"], out["z"] = -lift - material(s.w), s.w - material(z)
        pair = jnp.concatenate([lift, 0 * lift[:1]])            # the ground does not move
        l_x, l_y = .5 * (lift + xm(lift)) * (z - xm(z)), .5 * (lift + ym(lift)) * (z - ym(z))
        l_x, l_y = jnp.concatenate([l_x, 0 * l_x[:1]]), jnp.concatenate([l_y, 0 * l_y[:1]])
        force_u, force_v = force_u - .5 * (l_x[1:] + l_x[:-1]), force_v - .5 * (l_y[1:] + l_y[:-1])
        l_z = .5 * (pair[1:] + pair[:-1]) * -dz
        vertical = vertical - .5 * (l_z[1:] + l_z[:-1])

    for i, (force, flux, minus, plus, d) in enumerate(((force_u, F, xm, xp, dx), (force_v, G, ym, yp, dy))):
        slope = .5 * (p_i + minus(p_i)) * (s.z - minus(s.z))
        flux_form = pressure * dz - minus(pressure * dz) - slope[:-1] + slope[1:]
        push[i] = push[i] - flux_form / d
        lost = flux * (force - flux_form / (M_u if i == 0 else M_v)) / d
        heat = heat - spread(lost, plus)
    lost = ends(W[1:-1] * vertical)
    heat = heat - .5 * (lost[1:] + lost[:-1])
    out.update(M=M_t, X=push, heat=heat, S=out["S"] + (heat / T if m.remainder else 0.))
    return out


@partial(jax.jit, static_argnums=1)
def tendencies(s, m, p, b, held=None):
    """Rates of change of the state, the sources, and the heat returned by the scheme. ``held``: sources and their
    change of S from the start of the step."""
    if m.hydrostatic:
        s = s._replace(z=heights(s.M, s.S, s.Q, m, p))
    slopes = jax.grad(lambda *a: energy(*a, s, m, p) * s.M[0].size, argnums=(0, 1, 2, 3))(s.M, s.S, s.Q, s.z)
    if held is None:
        src = sources(s, m, p)
        S_src = close(src, s, slopes, m)
    else:
        src, S_src = held
        if m.convert == "stage":
            S_src = close(src, s, slopes, m)
    mot = motion(s, slopes, src["M"], m, p, b)
    M_u, M_v = .5 * (s.M + xm(s.M)), .5 * (s.M + ym(s.M))
    M_t = mot["M"]
    rate = State(u=(mot["X"][0] + src["X"][0]) / M_u, v=(mot["X"][1] + src["X"][1]) / M_v, M=M_t,
                 S=mot["S"] + S_src, Q=mot["Q"] + src["Q"],
                 z=jnp.concatenate([mot["z"], 0 * s.z[:1]]) if not m.hydrostatic else 0 * s.z,
                 w=mot["w"] + src["X"][2] / interface_mass(s.M) if not m.hydrostatic else 0 * s.w,
                 Es=src["Es"], Ws=src["Ws"])
    return rate, (src, S_src), mot["heat"], slopes


@partial(jax.jit, static_argnums=1)
def step(s, m, p, b, dt):
    """Wicker and Skamarock's third-order Runge-Kutta, sources held at their values at the start of the step."""
    x, held = s, None
    for share in (1 / 3, 1 / 2, 1.):
        rate, now, heat, _ = tendencies(x, m, p, b, held)
        held = now if held is None else held
        x = jax.tree.map(lambda a, r: a + share * dt * r, s, rate)
    if m.hydrostatic:
        x = x._replace(z=heights(x.M, x.S, x.Q, m, p))
    return x, (jnp.mean(held[0]["lid"]), jnp.mean(jnp.sum(heat, 0)), jnp.mean(held[0]["rain"]),
               jnp.mean(held[0]["evaporation"]))


@partial(jax.jit, static_argnums=(1, 5))
def run(s, m, p, b, dt, nsteps):
    """The last state, and the means over the steps of the heat through the lid, the heat returned by the scheme, rain
    and evaporation; and the total energy after each step."""
    def body(x, _):
        x, terms = step(x, m, p, b, dt)
        return x, (terms, total_energy(x, m, p))
    s, (terms, E) = jax.lax.scan(body, s, None, length=nsteps)
    return s, jax.tree.map(jnp.mean, terms), E


def start(m, p, depth=8e3, amplitude=.1, seed=0, humidity=.8, water=100., wind=0., mode=False):
    """Linear temperature between the plates, hydrostatic, noise in T; layers of equal depth at first."""
    nz = m.shape[0]
    height = np.linspace(depth, 0, nz + 1)
    T_i = p.T_ground + (p.T_top - p.T_ground) * height / depth
    lapse = (p.T_ground - p.T_top) / depth
    log_p = np.log(p.p_top) + p.g / (p.Rd * lapse) * np.log(T_i / T_i[0])
    pressure = np.exp(log_p)
    M = np.diff(pressure)[:, None, None] / p.g * np.ones(m.shape)
    b = np.diff(pressure) / (pressure[-1] - pressure[0])
    mid = jnp.asarray(.5 * (pressure[1:] + pressure[:-1]))[:, None, None]
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(m.shape)
    if mode:                        # one wave across the box
        x = (np.arange(m.shape[2]) + .5) / m.shape[2]
        noise = np.sin(np.pi * (np.arange(nz) + .5) / nz)[:, None, None] * np.cos(2 * np.pi * x) * np.ones(m.shape)
    T = .5 * (T_i[1:] + T_i[:-1])[:, None, None] + amplitude * noise
    q = humidity * saturation(mid, T, m, p) * np.ones(m.shape) if m.moist else np.zeros(m.shape)
    R, cp = mixture(q, m, p)
    S = M * (cp * jnp.log(T / T0) - R * jnp.log(mid / P0))
    M, Q = jnp.asarray(M), M * q
    z = heights(M, S, Q, m, p)
    u, v = (jnp.asarray(wind * rng.standard_normal(m.shape)) for _ in range(2))
    w = jnp.asarray(0 * wind * rng.standard_normal(m.shape))
    Ws = jnp.full(m.shape[1:], water)
    Es = p.cs * p.T_ground + (0. if m.dilute else Ws * (p.cpv * p.T_ground - latent(p.T_ground, p)))
    return State(u, v, M, S, Q, z, w, Es + 0 * Ws, Ws), jnp.asarray(b)[:, None, None]
