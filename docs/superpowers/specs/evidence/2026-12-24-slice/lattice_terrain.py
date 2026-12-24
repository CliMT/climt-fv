"""lattice.py of 2026-12-23-benard-hierarchy with ground of any height (changes marked TERRAIN); the rest is a copy.

The box of box.py on squares or on hexagons, with condensate that falls and evaporates, and its entropy budget.

Evidence for the Rayleigh-Benard hierarchy; not model code. A uniform grid of squares or hexagons is a lattice: a cell's
neighbours lie in 2 or 3 directions, and each direction is a shift of the array. Every operator is a sum over
directions, so both grids run the same code. ``u[a]`` is the wind along direction a, on the face between a cell and the one behind.

Condensate is part of the mass. It falls at ``fall`` relative to the air and carries its water, momentum and energy.
``budget`` splits the change of entropy into exchange with the outside and production, process by process."""

import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-23-benard-hierarchy"))
from box import P0, T0, Params, ends, interface_mass, latent, vapour_pressure  # noqa: E402


class Lattice(NamedTuple):
    shifts: tuple                   # of the array's last two axes, to the neighbour ahead
    normals: tuple
    per_area: float                 # length of a face over area of a cell
    distance: float                 # between centres
    area: float

    @property
    def weight(self):
        """Share of a face in the kinetic energy of the cells beside it: 1 for squares, 2/3 for hexagons."""
        return self.per_area * self.distance


def squares(d):
    return Lattice(((0, 1), (1, 0)), ((1., 0.), (0., 1.)), 1 / d, d, d * d)


def hexagons(d):
    """The periodic domain is a rhombus with an angle of 60 degrees."""
    h = 3**.5 / 2
    return Lattice(((0, 1), (1, 0), (1, -1)), ((1., 0.), (.5, h), (-.5, h)), 2 / (3 * d), d, h * d * d)


def slab(d):
    """Two dimensions, x and z."""
    return Lattice(((0, 1),), ((1., 0.),), 1 / d, d, d)


class Setup(NamedTuple):
    lattice: Lattice
    hydrostatic: bool = False
    scheme: str = "upwind"          # or "centred"
    moist: bool = True
    remainder: bool = True          # return the work that the flux forms fail to do as heat
    viscous: bool = False           # viscosity, conduction and diffusion of vapour
    drops: bool = False             # rain falls and evaporates as drops.py fits it; otherwise at Physics' two constants


class Physics(NamedTuple):
    fall: float = 5.                # m/s
    tau: float = 20.                # condensation, s
    evaporation: float = 1e-3       # of condensate in dry air, 1/s
    exchange: float = .01           # transfer velocity at the surface, m/s
    T_ground: float = 300.
    T_rad: float = 200.             # Newtonian cooling
    tau_rad: float = 40 * 86400.
    mu: float = 0.                  # viscosity, kg/m/s; conduction and diffusion of vapour with Prandtl number 1
    nudge: tuple = None             # T, q, 1/s by level: the horizontal means are pulled towards T and q


class State(NamedTuple):
    u: jax.Array                    # direction, level, y, x
    M: jax.Array
    S: jax.Array
    Q: jax.Array                    # vapour
    P: jax.Array                    # condensate
    z: jax.Array
    w: jax.Array


EXTRAPOLATE = False             # WALLS: what the third-order faces next to the lid and the ground see beyond them


EXCHANGE = True
BALANCED = False                # how the exchange of mass between layers moves z: -W/rho (lattice.py), or as in a balanced column
BULK = 0.                       # bulk viscosity over (speed of sound x smallest cell width), damps sound only
FORCE = "flux"                  # or "energy": the pressure force along x


def beyond(c):
    """c with a layer added above and below: a copy of the last one (lattice.py), or linear extrapolation."""
    if EXTRAPOLATE:
        return jnp.concatenate([2 * c[:1] - c[1:2], c, 2 * c[-1:] - c[-2:-1]])
    return jnp.concatenate([c[:1], c, c[-1:]])


def ahead(c, s): return jnp.roll(c, (-s[0], -s[1]), (-2, -1))
def behind(c, s): return jnp.roll(c, s, (-2, -1))


# ------------------------------------------------------------------ thermodynamics


def mixture(q, r, p):
    return (1 - q - r) * p.Rd + q * p.Rv, (1 - q - r) * p.cpd + q * p.cpv + r * p.cc


def thermo(M, S, Q, P, z, p):
    alpha = (z[:-1] - z[1:]) / M
    R, cp = mixture(Q / M, P / M, p)
    pressure = P0 * jnp.exp((S / M + cp * jnp.log(R * T0 / (P0 * alpha))) / (cp - R))
    return pressure, pressure * alpha / R


def kinetic(u, w, m):
    K = sum(.25 * m.lattice.weight * (c**2 + ahead(c, s)**2) for c, s in zip(u, m.lattice.shifts))
    if not m.hydrostatic:
        w = jnp.concatenate([w, 0 * w[:1]])
        K = K + .25 * (w[1:]**2 + w[:-1]**2)
    return K


def liquid_enthalpy(T, p):
    return p.cpv * T - latent(T, p)


def energy(M, S, Q, P, z, u, w, m, p):
    """Energy of the air and its condensate plus the work against the lid, per unit area, summed over cells."""
    R, cp = mixture(Q / M, P / M, p)
    T = thermo(M, S, Q, P, z, p)[1]
    bound = p.L0 - (p.cpv - p.cc) * T0                          # liquid_enthalpy = cc T - bound
    e = kinetic(u, w, m) + .5 * p.g * (z[1:] + z[:-1]) + (cp - R) * T - P / M * bound
    return jnp.sum(M * e) + p.p_top * jnp.sum(z[0])


def xlogx(a, b):
    """a ln b, 0 where a = 0."""
    return jnp.where(a > 0, a * jnp.log(jnp.where(a > 0, b, 1.)), 0.)


def entropy(M, S, Q, P, p):
    """Entropy of a cell: S and what S leaves out, the mixing of the gases and the constant of the vapour."""
    q, r = Q / M, P / M
    R = mixture(q, r, p)[0]
    dry = 1 - q - r
    vapour = p.L0 / T0 + p.Rv * jnp.log(p.e0 / P0)
    return S - M * (p.Rd * xlogx(dry, dry * p.Rd / R) + p.Rv * xlogx(q, q * p.Rv / R) - q * vapour)


def liquid_entropy(T, p): return p.cc * jnp.log(T / T0)


def humidity(M, Q, P, pressure, T, p):
    q = Q / M
    return q * p.Rv / mixture(q, P / M, p)[0] * pressure / vapour_pressure(T, NotDilute, p)


def rain_fall(content, rho):
    """Mass-weighted fall speed, m/s, of ``content`` kg/m3 of rain in air of density ``rho`` (drops.py, within 8 %)."""
    return 21.93 * jnp.maximum(content, 1e-9)**.1911 * rho**-.380


def rain_evaporation(content, rho, T, pressure, p):
    """Evaporation, kg/m3/s, per unit of 1 - H (drops.py, within 3 %): conduction of heat and diffusion of vapour."""
    L, e = 2.47e6, vapour_pressure(T, NotDilute, p)
    D = 1e-7 * T**1.75 * (1 / 18.015 + 1 / 28.97)**.5 / (pressure / 101325 * (13.1**(1 / 3) + 19.7**(1 / 3))**2)
    resistance = (L / (p.Rv * T) - 1) * L / (.025 * T) + p.Rv * T / (D * e)
    return 4.42e3 * jnp.maximum(content, 0.)**.6742 * rho**.194 / resistance


class NotDilute:
    dilute = False


def heights(M, S, Q, P, p, ground=0.):
    interfaces = p.p_top + p.g * jnp.concatenate([0 * M[:1], jnp.cumsum(M, 0)])
    pressure = .5 * (interfaces[1:] + interfaces[:-1])
    R, cp = mixture(Q / M, P / M, p)
    T = T0 * jnp.exp((S / M + R * jnp.log(pressure / P0)) / cp)
    return jnp.concatenate([jnp.cumsum((R * T / pressure * M)[::-1], 0)[::-1], 0 * M[:1]]) + ground     # TERRAIN


# ------------------------------------------------------------------ sources


class Source(NamedTuple):
    """What a process brings to each layer per second and m2: mass, vapour, condensate, energy, force on u and on w; and
    the entropy that comes in from outside the layer with it."""
    M: jax.Array
    Q: jax.Array
    P: jax.Array
    E: jax.Array
    u: jax.Array
    w: jax.Array
    entropy: jax.Array


def processes(s, m, p, c):
    """The processes other than motion, by name."""
    lat, zero = m.lattice, 0 * s.M
    none = Source(zero, zero, zero, zero, 0 * s.u, 0 * s.w, zero)
    pressure, T = thermo(s.M, s.S, s.Q, s.P, s.z, p)
    dz, q, r = s.z[:-1] - s.z[1:], s.Q / s.M, s.P / s.M
    cp = mixture(q, r, p)[1]
    out = {}

    cooling = -s.M * cp * (T - c.T_rad) / c.tau_rad
    out["radiation"] = none._replace(E=cooling, entropy=cooling / T)
    rho = s.M[-1] / dz[-1]
    heat = rho * cp[-1] * c.exchange * (c.T_ground - T[-1])
    out["sensible heat"] = none._replace(E=zero.at[-1].set(heat), entropy=zero.at[-1].set(heat / c.T_ground))
    drag = jnp.stack([-.5 * (rho + behind(rho, a)) * c.exchange * u[-1] for u, a in zip(s.u, lat.shifts)])
    out["friction"] = none._replace(u=(0 * s.u).at[:, -1].set(drag))

    if m.moist:
        H = humidity(s.M, s.Q, s.P, pressure, T, p)
        # not q/H: transport makes q slightly negative where air is very dry
        q_s = jnp.minimum(mixture(q, r, p)[0] * vapour_pressure(T, NotDilute, p) / (p.Rv * pressure), 1.)
        rate = s.M * jnp.maximum(q - q_s, 0.) / c.tau
        out["condensation"] = none._replace(Q=-rate, P=rate)
        rate = s.P * c.evaporation
        if m.drops:
            rate = dz * rain_evaporation(s.P / dz, s.M / dz, T, pressure, p)
            rate = jnp.minimum(rate, jnp.maximum(s.P, 0.) / c.tau)
        rate = rate * jnp.maximum(1 - H, 0.)
        out["re-evaporation"] = none._replace(Q=rate, P=-rate)

        fall = rain_fall(s.P / dz, s.M / dz) if m.drops else c.fall
        J = s.P * fall / dz                                     # out of the bottom of each layer
        K = kinetic(s.u, s.w, m)
        into = jnp.concatenate([0 * J[:1], J[:-1]])
        carried = J * (liquid_enthalpy(T, p) + K + p.g * s.z[1:])
        momentum = []
        for u, a in zip(s.u, lat.shifts):
            J_a = .5 * (into + behind(into, a))
            momentum.append(J_a * (jnp.concatenate([u[:1], u[:-1]]) - u))
        passed = J * liquid_entropy(T, p)
        down = lambda f: jnp.concatenate([0 * f[:1], f[:-1]]) - f                             # noqa: E731
        out["falling rain"] = none._replace(M=into - J, P=into - J, E=down(carried), u=jnp.stack(momentum),
                                            entropy=down(passed))

        e_g = vapour_pressure(c.T_ground, NotDilute, p)
        rate = c.exchange * (e_g - H[-1] * vapour_pressure(T[-1], NotDilute, p)) / (p.Rv * T[-1])
        at_rest = jnp.stack([-.5 * (rate + behind(rate, a)) * u[-1] for u, a in zip(s.u, lat.shifts)])
        brings = p.cpv * jnp.log(c.T_ground / T0) - p.Rv * jnp.log(e_g / p.e0) + p.L0 / T0
        layer = zero.at[-1].set(rate)
        out["evaporation"] = none._replace(M=layer, Q=layer, E=layer * p.cpv * c.T_ground,
                                           u=(0 * s.u).at[:, -1].set(at_rest), entropy=layer * brings)
    if c.nudge is not None:                                     # its entropy is not split into exchange and production
        T_n, q_n, rate = (f[:, None, None] for f in c.nudge)
        vapour = s.M * rate * (q_n - q.mean((1, 2), keepdims=True))
        height = .5 * p.g * (s.z[1:] + s.z[:-1])
        out["nudging"] = none._replace(M=vapour, Q=vapour, E=s.M * cp * rate * (T_n - T.mean((1, 2), keepdims=True))
                                       + vapour * (p.cpv * T + height + kinetic(s.u, s.w, m)))
    if m.viscous:
        di = .5 * (dz[1:] + dz[:-1])

        def diffuse(f, k, hand=None):
            """Convergence of -k grad f; ``hand``: what the flux carries, at cells."""
            total = zero
            for a in lat.shifts:
                fx = -k * .5 * (dz + behind(dz, a)) * (f - behind(f, a)) / lat.distance
                fx = fx if hand is None else fx * .5 * (hand + behind(hand, a))
                total = total - lat.per_area * (ahead(fx, a) - fx)
            fz = -k * (f[1:] - f[:-1]) / di
            fz = ends(fz if hand is None else fz * .5 * (hand[1:] + hand[:-1]))
            return total - (fz[1:] - fz[:-1])

        out["conduction"] = none._replace(E=diffuse(T, c.mu * p.cpd))
        if m.moist:
            out["vapour diffusion"] = none._replace(Q=diffuse(q, c.mu), E=diffuse(q, c.mu, (p.cpv - p.cpd) * T))
        out["friction"] = out["friction"]._replace(
            u=out["friction"].u + jnp.stack([diffuse(u, c.mu) for u in s.u]))
    return out


def work(f_u, f_w, s, m):
    """Work of forces on the winds, given to the layers that hold the kinetic energy."""
    total = sum(.5 * m.lattice.weight * (u * f + ahead(u * f, a)) for u, f, a in zip(s.u, f_u, m.lattice.shifts))
    if not m.hydrostatic:
        lost = jnp.concatenate([s.w * f_w, 0 * s.w[:1]])
        share = jnp.ones(len(lost)).at[0].set(2.)[:, None, None]
        total = total + .5 * (share * lost)[:-1] + .5 * lost[1:]
    return total


# ------------------------------------------------------------------ damping of sound


def expansion(u, w, z, lat):
    """Rate at which the air of each layer expands, m/s: volume carried in by the winds and by the motion of its interfaces relative to
    the wind along them. At the ground air moves along the surface."""
    dz = z[:-1] - z[1:]
    total = 0.
    inner = jnp.concatenate([w[1:], 0 * w[:1]])
    top, bottom = w, inner
    for c, a in zip(u, lat.shifts):
        depth = .5 * (dz + behind(dz, a))
        total = total + lat.per_area * (ahead(c * depth, a) - c * depth)
        c_i = jnp.concatenate([c[:1], .5 * (c[1:] + c[:-1])])                       # on interfaces 0 ... nz - 1
        climb = c_i * (z[:-1] - behind(z[:-1], a)) / lat.distance
        climb = .5 * lat.weight * (climb + ahead(climb, a))
        top = top - climb
        bottom = bottom - jnp.concatenate([climb[1:], 0 * climb[:1]])
    return total + top - bottom


def sound_damping(s, m, p):
    """Forces on u (per face) and on w (per interface), and the heat, of the pressure -K rho x expansion / depth. The forces are the transpose of
    ``expansion``, so the work they take from the winds is the heat, which is never negative."""
    pressure, T = thermo(s.M, s.S, s.Q, s.P, s.z, p)
    dz = s.z[:-1] - s.z[1:]
    K = BULK * jnp.sqrt(1.4 * p.Rd * T) * jnp.minimum(dz, m.lattice.distance)
    rate, transpose = jax.vjp(lambda u, w: expansion(u, w, s.z, m.lattice), s.u, s.w)
    q = -K * s.M / dz * rate / dz
    f_u, f_w = transpose(q)
    return f_u / m.lattice.weight, f_w, -q * rate


# ------------------------------------------------------------------ motion


def motion(s, slopes, M_src, m, p, b):
    lat = m.lattice
    H_M, H_S, H_Q, H_P, H_z = slopes
    pressure, T = thermo(s.M, s.S, s.Q, s.P, s.z, p)
    M_a = [.5 * (s.M + behind(s.M, a)) for a in lat.shifts]
    F = [f * u for f, u in zip(M_a, s.u)]
    div = sum(lat.per_area * (ahead(f, a) - f) for f, a in zip(F, lat.shifts)) - M_src
    W = ends(-jnp.cumsum(div - b * jnp.sum(div, 0), 0)[:-1])
    if not EXCHANGE:                                            # layers of fixed air: no mass crosses an interface
        W = 0 * W
    M_t = -div - (W[1:] - W[:-1])
    heat, bias = jnp.zeros_like(s.M), m.scheme == "upwind"

    def face(c, flux, a):
        mean = .5 * (c + behind(c, a))
        if not bias:
            return mean
        lo, hi = behind(behind(c, a), a), ahead(c, a)
        return (7 * 2 * mean - lo - hi) / 12 + jnp.sign(flux) * (hi - 3 * c + 3 * behind(c, a) - lo) / 12

    def level(c):
        if not bias:
            return .5 * (c[1:] + c[:-1])
        wide = beyond(c)
        lo, l1, l2, hi = wide[:-3], wide[1:-2], wide[2:-1], wide[3:]
        return (7 * (l1 + l2) - lo - hi) / 12 + jnp.sign(W[1:-1]) * (hi - 3 * l2 + 3 * l1 - lo) / 12

    B = H_M - kinetic(s.u, s.w, m)
    force = [B - behind(B, a) for a in lat.shifts]
    vertical, moved = B[1:] - B[:-1], {}
    for name, total, slope in (("S", s.S, H_S), ("Q", s.Q, H_Q), ("P", s.P, H_P)):
        c = total / s.M
        c_z = level(c)
        fz = W * ends(c_z)
        t = -(fz[1:] - fz[:-1])
        for i, a in enumerate(lat.shifts):
            c_a = face(c, F[i], a)
            t = t - lat.per_area * (ahead(F[i] * c_a, a) - F[i] * c_a)
            force[i] = force[i] + c_a * (slope - behind(slope, a))
        vertical = vertical + c_z * (slope[1:] - slope[:-1])
        moved[name] = t

    push = []
    for c, a in zip(s.u, lat.shifts):                           # each wind component moves like a tracer of its faces
        W_a, t, loss = .5 * (W + behind(W, a)), 0., 0.
        for f, e in zip(F, lat.shifts):
            U, dc = .5 * (f + behind(f, a)), c - behind(c, e)
            t = t - .5 * lat.per_area * (U * dc + ahead(U * dc, e))
            if bias:
                extra = jnp.abs(U) / 12 * (ahead(c, e) - 3 * c + 3 * behind(c, e) - behind(behind(c, e), e))
                t = t - lat.per_area * (ahead(extra, e) - extra)
                loss = loss - .5 * lat.per_area * (extra * dc + ahead(extra * dc, e))
        dc = c[1:] - c[:-1]
        az = ends(W_a[1:-1] * dc)
        t = t - .5 * (az[1:] + az[:-1])
        if bias:
            wide = beyond(c)
            extra = ends(jnp.abs(W_a[1:-1]) / 12 * (wide[3:] - 3 * wide[2:-1] + 3 * wide[1:-2] - wide[:-3]))
            t = t - (extra[1:] - extra[:-1])
            lost = extra * ends(dc)
            loss = loss - .5 * (lost[1:] + lost[:-1])
            heat = heat + .5 * lat.weight * (loss + ahead(loss, a))
        push.append(t)

    dz = s.z[:-1] - s.z[1:]
    p_i = jnp.concatenate([jnp.full_like(s.z[:1], p.p_top), .5 * (pressure[1:] + pressure[:-1]),
                           pressure[-1:] + .5 * p.g * s.M[-1:]])                    # TERRAIN: the ground carries half a layer more
    z_t, w_t = 0 * s.z, 0 * s.w
    if not m.hydrostatic:
        mass = interface_mass(s.M)
        lift = H_z[:-1] / mass
        W_l = .5 * (W[1:] + W[:-1])
        F_w = [jnp.concatenate([.5 * f[:1], .5 * (f[1:] + f[:-1])]) for f in F]

        def material(c, ground=0.):                             # TERRAIN
            az = W_l * (jnp.concatenate([c[1:], 0 * c[:1] + ground]) - c)
            t = .5 * (az + jnp.concatenate([0 * az[:1], az[:-1]]))
            for f, a in zip(F_w, lat.shifts):
                ax = lat.per_area * f * (c - behind(c, a))
                t = t + .5 * (ax + ahead(ax, a))
            return t / mass

        def upwind_part(c):
            """Third-order diffusion of w by the flow: the change of w, and the work it costs per interface."""
            t, loss = 0 * c, 0 * c
            for f, a in zip(F_w, lat.shifts):
                extra = jnp.abs(f) / 12 * (ahead(c, a) - 3 * c + 3 * behind(c, a) - behind(behind(c, a), a))
                t = t - lat.per_area * (ahead(extra, a) - extra)
                cost = lat.per_area * extra * (c - behind(c, a))
                loss = loss - .5 * (cost + ahead(cost, a))
            full = jnp.concatenate([c[:1], c, 0 * c[:1], 0 * c[:1]])            # 0 at the ground
            extra = jnp.abs(W_l) / 12 * (full[3:] - 3 * full[2:-1] + 3 * full[1:-2] - full[:-3])
            above = jnp.concatenate([0 * extra[:1], extra[:-1]])
            return (t - (extra - above)) / mass, loss, -extra * (full[2:-1] - full[1:-2])

        z = s.z[:-1]
        w_t, z_t = -lift - material(s.w), jnp.concatenate([s.w - material(z, s.z[-1:]), 0 * z[:1]])
        if BALANCED:
            # What the exchange does to M, S, Q, P and to the weight above each layer, and so to the depth M R T/p of a layer in balance.
            def carried(c):
                return -(c[1:] - c[:-1])
            flux = [W] + [W * ends(level(c / s.M)) for c in (s.S, s.Q, s.P)]
            weight = -.5 * p.g * (W[1:] + W[:-1])

            def depth(M, S, Q, P, pressure):
                R, cp = mixture(Q / M, P / M, p)
                return M * R * T0 / pressure * jnp.exp((S / M + R * jnp.log(pressure / P0)) / cp)
            thicker = jax.jvp(depth, (s.M, s.S, s.Q, s.P, pressure), tuple(carried(f) for f in flux) + (weight,))[1]
            new = jnp.cumsum(thicker[::-1], 0)[::-1]
            az = W_l * (jnp.concatenate([z[1:], s.z[-1:]]) - z)
            old = -.5 * (az + jnp.concatenate([0 * az[:1], az[:-1]])) / mass
            z_t = z_t + jnp.concatenate([new - old, 0 * z[:1]])
            paid = jnp.concatenate([H_z[:-1] * (new - old), 0 * z[:1]])          # energy that this change of z adds
            share = jnp.ones(len(paid)).at[0].set(2.)[:, None, None]
            heat = heat - .5 * (share * paid)[:-1] - .5 * paid[1:]
        if bias:
            smooth, loss, inside = upwind_part(s.w)
            w_t = w_t + smooth
            share = jnp.ones(len(loss) + 1).at[0].set(2.)[:, None, None]
            pair = share * jnp.concatenate([loss, 0 * loss[:1]])
            heat = heat + inside + .5 * pair[:-1] + .5 * (pair / share)[1:]
        for i, a in enumerate(lat.shifts):
            l_a = .5 * (lift + behind(lift, a)) * (z - behind(z, a))
            l_a = jnp.concatenate([l_a, 0 * l_a[:1]])
            force[i] = force[i] - .5 * (l_a[1:] + l_a[:-1])
        pair = jnp.concatenate([lift, 0 * lift[:1]])
        l_z = .5 * (pair[1:] + pair[:-1]) * -dz
        vertical = vertical - .5 * (l_z[1:] + l_z[:-1])

    for i, a in enumerate(lat.shifts):
        slope = .5 * (p_i + behind(p_i, a)) * (s.z - behind(s.z, a))
        flux_form = pressure * dz - behind(pressure * dz, a) - slope[:-1] + slope[1:]
        if FORCE == "energy":                                   # the energy's own force: no work is lost, momentum is not exact
            flux_form = M_a[i] * force[i]
        push[i] = push[i] - flux_form / lat.distance
        lost = lat.per_area * F[i] * (force[i] - flux_form / M_a[i])
        heat = heat - .5 * (lost + ahead(lost, a))
    lost = ends(W[1:-1] * vertical)
    heat = heat - .5 * (lost[1:] + lost[:-1])
    if BULK and not m.hydrostatic:
        f_u, f_w, warm = sound_damping(s, m, p)
        push = [f + g for f, g in zip(push, f_u)]
        w_t = w_t + f_w / interface_mass(s.M)
        heat = heat + warm
    moved["S"] = moved["S"] + (heat / T if m.remainder else 0.)
    return dict(moved, M=M_t, u=jnp.stack(push), w=w_t, z=z_t, heat=heat, adjusted=M_t - M_src)


@partial(jax.jit, static_argnums=1)
def tendencies(s, m, p, c, b):
    """Rates of change of the state, and of the entropy of the air by process: exchange and production."""
    if m.hydrostatic:
        s = s._replace(z=heights(s.M, s.S, s.Q, s.P, p, s.z[-1:]))
    slopes = jax.grad(energy, argnums=(0, 1, 2, 3, 4))(s.M, s.S, s.Q, s.P, s.z, s.u, s.w, m, p)
    H_M, H_S, H_Q, H_P, _ = slopes
    X_M, X_S, X_Q, X_P = jax.grad(lambda *a: jnp.sum(entropy(*a, p)), argnums=(0, 1, 2, 3))(s.M, s.S, s.Q, s.P)
    rate = State(*(0 * f for f in s))
    exchange, production, energy_in = {}, {}, {}
    M_src = 0 * s.M
    M_a = jnp.stack([.5 * (s.M + behind(s.M, a)) for a in m.lattice.shifts])
    for name, f in processes(s, m, p, c).items():
        S_t = (f.E - H_M * f.M - H_Q * f.Q - H_P * f.P - work(f.u, f.w, s, m)) / H_S
        rate = rate._replace(u=rate.u + f.u / M_a, S=rate.S + S_t, Q=rate.Q + f.Q, P=rate.P + f.P,
                             w=rate.w + f.w / interface_mass(s.M))
        M_src = M_src + f.M
        change = X_M * f.M + X_S * S_t + X_Q * f.Q + X_P * f.P
        exchange[name], production[name] = f.entropy, change - f.entropy
        energy_in[name] = f.E
    v = motion(s, slopes, M_src, m, p, b)
    rate = rate._replace(u=rate.u + v["u"] / M_a, M=v["M"], S=rate.S + v["S"], Q=rate.Q + v["Q"], P=rate.P + v["P"],
                         z=v["z"], w=rate.w + v["w"])
    production["scheme: returned heat"] = v["heat"] / H_S
    production["scheme: mixing"] = (X_M * v["adjusted"] + X_S * v["S"] + X_Q * v["Q"] + X_P * v["P"]
                                    - (v["heat"] / H_S if m.remainder else 0.))
    def mean(d): return {k: jnp.sum(f) / s.M[0].size for k, f in d.items()}                   # noqa: E704,E306
    return rate, mean(exchange), mean(production), mean(energy_in)


@partial(jax.jit, static_argnums=1)
def step(s, m, p, c, b, dt):
    x = s
    for share in (1 / 3, 1 / 2, 1.):
        rate, *terms = tendencies(x, m, p, c, b)
        x = jax.tree.map(lambda a, r: a + share * dt * r, s, rate)
    if m.hydrostatic:
        x = x._replace(z=heights(x.M, x.S, x.Q, x.P, p, x.z[-1:]))
    return x, terms


@partial(jax.jit, static_argnums=(1, 6))
def run(s, m, p, c, b, dt, n):
    s, terms = jax.lax.scan(lambda x, _: step(x, m, p, c, b, dt), s, None, length=n)
    return s, jax.tree.map(lambda f: jnp.mean(f, 0), terms)


# ------------------------------------------------------------------ states


def start(m, p, c, shape, depth=16e3, lapse=6.5e-3, humid=.7, seed=0, noise=.1, rain=0., wind=0.):
    """A resting column with a constant lapse rate down to 200 K, and noise."""
    nz, ny, nx = shape
    height = np.linspace(depth, 0, nz + 1)
    fine = np.linspace(0, depth, 2001)
    T_f = np.maximum(c.T_ground - 1. - lapse * fine, 200.)
    log_p = np.log(P0) - np.concatenate([[0], np.cumsum(p.g / (p.Rd * .5 * (T_f[1:] + T_f[:-1])) * np.diff(fine))])
    p_i = np.exp(np.interp(height, fine, log_p))
    p = p._replace(p_top=float(p_i[0]))
    mid, z_mid = .5 * (p_i[1:] + p_i[:-1]), .5 * (height[1:] + height[:-1])
    rng = np.random.default_rng(seed)
    T = np.interp(z_mid, fine, T_f)[:, None, None] + noise * rng.standard_normal(shape)
    M = np.diff(p_i)[:, None, None] / p.g * np.ones(shape)
    e = humid * np.asarray(vapour_pressure(T, NotDilute, p)) * (1 if m.moist else 0)
    pm = mid[:, None, None]
    q = p.Rd / p.Rv * e / (pm - (1 - p.Rd / p.Rv) * e)
    r = rain * rng.random(shape)
    R, cp = mixture(q, r, p)
    S = M * (cp * np.log(T / T0) - R * np.log(pm / P0))
    M, S, Q, P = (jnp.asarray(f) for f in (M, S, M * q, M * r))
    u = jnp.asarray(wind * rng.standard_normal((len(m.lattice.shifts),) + shape))
    w = jnp.asarray(.1 * wind * rng.standard_normal(shape))
    b = jnp.asarray(np.diff(p_i) / (p_i[-1] - p_i[0]))[:, None, None]
    z = heights(M, S, Q, P, p)
    if not m.hydrostatic and wind:
        z = z.at[:-1].add(jnp.asarray(20. * rng.standard_normal(shape)))
    return State(u, M, S, Q, P, z, w * (0 if m.hydrostatic else 1)), p, b
