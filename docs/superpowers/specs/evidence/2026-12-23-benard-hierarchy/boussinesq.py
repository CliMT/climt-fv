"""Prototype of Boussinesq convection between plates in a doubly periodic box, dry or with a dilute condensible.

Evidence for the Rayleigh-Benard hierarchy; not model code. C grid, u[k, j, i] and v on the western and southern faces,
w[k] on the interface below cell k (w[0] = 0 at the lower plate; the upper plate, also 0, is not stored). Units: depth,
free-fall time and the buoyancy difference between the plates, so nu = sqrt(Pr/Ra) and kappa = 1/sqrt(Ra Pr):

    Du/Dt = -grad p + b z + nu lap u,   Db/Dt = gamma C + kappa lap b,   Dq/Dt = -C + kappa lap q,   div u = 0
    C = (q - q_s)/tau where q > q_s,    q_s = exp(alpha (b - beta z))          (Vallis, Parker and Tobias 2019, 2.25)

Hydrostatic: w from continuity, dp/dz = b, and one pressure for the column's mean divergence."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


class Model(NamedTuple):
    shape: tuple                    # nz, ny, nx
    size: tuple = (1., 1.)          # length in x and y over the depth
    hydrostatic: bool = False
    scheme: str = "centred"         # or "upwind": third-order upwind-biased face values of everything
    same_face: bool = True          # the buoyancy force on w uses the face value of b that the flux of b uses
    moist: bool = False
    surface_flux: bool = False      # bulk formula at the lower plate for b and q, in place of diffusion
    slip: tuple = (False, False)    # free-slip lower, upper plate


class Params(NamedTuple):
    Ra: float
    Pr: float = 1.
    b_plates: tuple = (.5, -.5)
    q_plates: tuple = (0., 0.)
    gamma: float = 0.
    alpha: float = 0.
    beta: float = 0.
    tau: float = .05
    exchange: float = .02           # transfer velocity of the bulk formula


def spacing(m):
    nz, ny, nx = m.shape
    return 1 / nz, m.size[1] / ny, m.size[0] / nx


def up(q):                          # the next cell in z, y or x is roll(-1); z arrays are padded instead
    return jnp.concatenate([q[1:], 0 * q[:1]])


def face(q, U, axis, scheme):
    """Value of q on the lower face of each cell along a periodic axis, U the flux there."""
    q1, q2, q3 = jnp.roll(q, 1, axis), jnp.roll(q, 2, axis), jnp.roll(q, -1, axis)
    mean = .5 * (q + q1)
    if scheme == "centred":
        return mean
    third = (q3 - 3 * q + 3 * q1 - q2)
    return mean - (q3 - q - q1 + q2) / 12 + jnp.sign(U) * third / 12


def face_z(q, W, scheme):
    """The same on interfaces between cells in z; interface 0, the plate, gets 0. Centred next to the plates."""
    mean = .5 * (q[1:] + q[:-1])
    if scheme == "upwind":
        q0 = jnp.concatenate([q[:1], q, q[-1:]])
        a, b, c, d = q0[:-3], q0[1:-2], q0[2:-1], q0[3:]
        inside = np.ones(len(q) - 1)
        inside[[0, -1]] = 0
        inside = inside[:, None, None]
        mean = mean + inside * (-(d - c - b + a) / 12 + jnp.sign(W[1:]) * (d - 3 * c + 3 * b - a) / 12)
    return jnp.concatenate([0 * q[:1], mean])


def lap_h(q, d):
    return ((jnp.roll(q, 1, -1) - 2 * q + jnp.roll(q, -1, -1)) / d[2]**2
            + (jnp.roll(q, 1, -2) - 2 * q + jnp.roll(q, -1, -2)) / d[1]**2)


def flux_z(q, lower, upper, d):
    """-dq/dz on the nz + 1 interfaces, given the values on the plates."""
    return -jnp.concatenate([2 * (q[:1] - lower), q[1:] - q[:-1], 2 * (upper - q[-1:])]) / d[0]


@partial(jax.jit, static_argnums=1)
def project(fields, m):
    """Removes the divergence. Exact for the discrete operators, so no solver tolerance enters the budgets."""
    u, v, w = fields[:3]
    nz, ny, nx = m.shape
    d = spacing(m)
    kx = (2 - 2 * np.cos(2 * np.pi * np.arange(nx // 2 + 1) / nx)) / d[2]**2
    ky = (2 - 2 * np.cos(2 * np.pi * np.arange(ny) / ny)) / d[1]**2
    k2 = ky[:, None] + kx
    div = (jnp.roll(u, -1, -1) - u) / d[2] + (jnp.roll(v, -1, -2) - v) / d[1]
    if m.hydrostatic:
        phi = jnp.fft.irfft2(jnp.fft.rfft2(jnp.mean(div, 0)) / -np.where(k2 > 0, k2, np.inf), (ny, nx))[None]
    else:
        div = div + (up(w) - w) / d[0]
        # The cosine transform makes the second difference with no flux at the plates diagonal.
        c = np.cos(np.pi * np.outer(np.arange(nz), np.arange(nz) + .5) / nz) * np.sqrt(2 / nz)
        c[0] /= np.sqrt(2)
        kz = (2 - 2 * np.cos(np.pi * np.arange(nz) / nz)) / d[0]**2
        k3 = kz[:, None, None] + k2
        hat = jnp.fft.rfft2(jnp.tensordot(c, div, 1)) / -np.where(k3 > 0, k3, np.inf)
        phi = jnp.tensordot(c.T, jnp.fft.irfft2(hat, (ny, nx)), 1)
        w = w - jnp.concatenate([0 * phi[:1], phi[1:] - phi[:-1]]) / d[0]
    u = u - (phi - jnp.roll(phi, 1, -1)) / d[2]
    v = v - (phi - jnp.roll(phi, 1, -2)) / d[1]
    if m.hydrostatic:
        div = (jnp.roll(u, -1, -1) - u) / d[2] + (jnp.roll(v, -1, -2) - v) / d[1]
        w = -d[0] * jnp.concatenate([0 * div[:1], jnp.cumsum(div, 0)[:-1]])
    return (u, v, w) + tuple(fields[3:])


def saturation(b, m, p):
    z = (np.arange(m.shape[0]) + .5)[:, None, None] / m.shape[0]
    return jnp.exp(p.alpha * (b - p.beta * z))


def tendencies(fields, m, p):
    """Time derivatives before projection, and the terms of the budgets as volume means."""
    u, v, w, b, q = fields
    d, s = spacing(m), m.scheme
    nu, kappa = (p.Pr / p.Ra)**.5, (p.Ra * p.Pr)**-.5
    terms = {}

    def transport(c, U, V, W):
        """-div(flux) of c for its own fluxes, given on its lower faces, and the face value in z."""
        cz = face_z(c, W, s)
        fx, fy, fz = U * face(c, U, -1, s), V * face(c, V, -2, s), W * cz
        return -((jnp.roll(fx, -1, -1) - fx) / d[2] + (jnp.roll(fy, -1, -2) - fy) / d[1] + (up(fz) - fz) / d[0]), cz

    def mean(c, axis):              # to the lower face of the cell
        return .5 * (c + jnp.roll(c, 1, axis))

    def below(c):                   # from interfaces or cells to a w cell; interface 0 is the plate
        return jnp.concatenate([0 * c[:1], .5 * (c[1:] + c[:-1])])

    adv_u, _ = transport(u, mean(u, -1), mean(v, -1), mean(w, -1))
    adv_v, _ = transport(v, mean(u, -2), mean(v, -2), mean(w, -2))
    if not m.hydrostatic:
        # w cells are centred on interfaces 1 .. nz - 1; the flux in z is on cell centres.
        U, V, W = below(u), below(v), .5 * (w + up(w))
        we = up(w)
        wm = .5 * (w + we)
        if s == "upwind":
            wa, wb = jnp.concatenate([0 * w[:1], w[:-1]]), jnp.concatenate([we[1:], 0 * w[:1]])
            inside = np.ones(len(w))
            inside[[0, -1]] = 0
            wm = wm + inside[:, None, None] * (-(wb - we - w + wa) + jnp.sign(W) * (wb - 3 * we + 3 * w - wa)) / 12
        fx, fy, fz = U * face(w, U, -1, s), V * face(w, V, -2, s), W * wm
        adv_w = -((jnp.roll(fx, -1, -1) - fx) / d[2] + (jnp.roll(fy, -1, -2) - fy) / d[1]
                  + jnp.concatenate([0 * fz[:1], fz[1:] - fz[:-1]]) / d[0]).at[0].set(0.)
    adv_b, b_face = transport(b, u, v, w)
    if not m.same_face:
        b_face = face_z(b, w, "centred")

    def viscous(c):
        shear = flux_z(c, c[:1] if m.slip[0] else 0., c[-1:] if m.slip[1] else 0., d)
        return nu * (lap_h(c, d) - (shear[1:] - shear[:-1]) / d[0])

    visc_u, visc_v = viscous(u), viscous(v)
    u_t, v_t = adv_u + visc_u, adv_v + visc_v
    numerical = -jnp.mean(u * adv_u + v * adv_v)
    friction = -jnp.mean(u * visc_u + v * visc_v)
    if m.hydrostatic:
        # p at cells from dp/dz = b on interfaces.
        ph = d[0] * jnp.cumsum(b_face, 0)
        u_t = u_t - (ph - jnp.roll(ph, 1, -1)) / d[2]
        v_t = v_t - (ph - jnp.roll(ph, 1, -2)) / d[1]
        w_t = 0 * w
    else:
        lap_w = jnp.concatenate([0 * w[:1], (up(w)[1:] - 2 * w[1:] + w[:-1]) / d[0]**2])
        visc_w = nu * (lap_h(w, d) + lap_w)
        w_t = adv_w + visc_w + b_face
        numerical -= jnp.mean(w * adv_w)
        friction -= jnp.mean(w * visc_w)

    def boundary(c, plates, bulk):
        flux = kappa * flux_z(c, *plates, d)
        return flux.at[0].set(p.exchange * (plates[0] - c[0])) if bulk else flux

    heat = boundary(b, p.b_plates, m.surface_flux)
    b_t = adv_b + kappa * lap_h(b, d) - (heat[1:] - heat[:-1]) / d[0]
    q_t = 0 * q
    if m.moist:
        adv_q, _ = transport(q, u, v, w)
        vapour = boundary(q, p.q_plates, m.surface_flux)
        rain = jnp.maximum(q - saturation(b, m, p), 0.) / p.tau
        q_t = adv_q + kappa * lap_h(q, d) - (vapour[1:] - vapour[:-1]) / d[0] - rain
        b_t = b_t + p.gamma * rain
        terms.update(rain=jnp.mean(rain), vapour_in=jnp.mean(vapour[0]), vapour_out=jnp.mean(vapour[-1]))
    terms.update(work=jnp.mean(w * b_face), friction=friction, numerical=numerical,
                 heat_in=jnp.mean(heat[0]), heat_out=jnp.mean(heat[-1]),
                 # rate at which -b z changes by transport: minus the work, if energy is conserved
                 lifted=-jnp.mean(adv_b * ((np.arange(m.shape[0]) + .5) / m.shape[0])[:, None, None]),
                 variance_numerical=-jnp.mean(b * adv_b))
    return (u_t, v_t, w_t, b_t, q_t), terms


@partial(jax.jit, static_argnums=1)
def step(fields, m, p, dt):
    """Third-order Runge-Kutta of Wicker and Skamarock, as climt_fv.integrate.ws_rk3, with a projection per stage. The
    terms are those of the last stage, which advance b and q exactly."""
    x = fields
    for share in (1 / 3, 1 / 2, 1.):
        rates, terms = tendencies(x, m, p)
        x = project(tuple(a + share * dt * r for a, r in zip(fields, rates)), m)
    return x, terms


@partial(jax.jit, static_argnums=(1, 4))
def run(fields, m, p, dt, nsteps):
    """Final fields, the terms summed over the steps, and the mean kinetic energy after each step."""
    zero = jax.tree.map(lambda s: jnp.zeros(s.shape), jax.eval_shape(lambda x: step(x, m, p, dt)[1], fields))

    def body(carry, _):
        x, total = carry
        x, terms = step(x, m, p, dt)
        return (x, jax.tree.map(jnp.add, total, terms)), kinetic(x, m)

    (x, total), ke = jax.lax.scan(body, (fields, zero), None, length=nsteps)
    return x, jax.tree.map(lambda a: a / nsteps, total), ke


def kinetic(fields, m):
    u, v, w = fields[:3]
    return .5 * jnp.mean(u**2 + v**2 + (0. if m.hydrostatic else w**2))


def potential(fields, m):
    return -jnp.mean(fields[3] * ((np.arange(m.shape[0]) + .5) / m.shape[0])[:, None, None])


def start(m, p, amplitude=1e-3, seed=0, mode=None):
    """Conducting state with noise in b, or with one wave of the given number in x."""
    nz, ny, nx = m.shape
    z = ((np.arange(nz) + .5) / nz)[:, None, None]
    b = p.b_plates[0] + (p.b_plates[1] - p.b_plates[0]) * z + np.zeros(m.shape)
    q = np.minimum(p.q_plates[0] + (p.q_plates[1] - p.q_plates[0]) * z,
                   np.asarray(saturation(b, m, p)) if m.moist else np.inf) + np.zeros(m.shape)
    if mode is None:
        noise = np.random.default_rng(seed).standard_normal(m.shape)
    else:
        noise = np.cos(2 * np.pi * mode * (np.arange(nx) + .5) / nx) * np.ones(m.shape)
    b = b + amplitude * noise * np.sin(np.pi * z)
    return (jnp.zeros(m.shape),) * 3 + (jnp.asarray(b), jnp.asarray(q) * m.moist)
