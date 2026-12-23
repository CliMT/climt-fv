"""Can the box teach climt's convection scheme how much its core entrains? A test of what sets the box's entrainment.

Evidence for the Rayleigh-Benard hierarchy; not model code. After Derbyshire et al. (2004): above 800 hPa the horizontal
means of temperature and humidity are pulled, in an hour, towards one sounding with a prescribed relative humidity; the
air below is free, over a sea at 28 C. The sounding is the plume of Singh & O'Gorman (2013) that climt-research's
humidity_test.py uses. Two dimensions, 64 km, three independent members, non-hydrostatic, no viscosity.

The law to be learned is the entrainment rate c/z of the core. Here c is read off the box: with h the moist static energy
of the core (rising faster than 1 m/s, with condensate) and of the air around it, dh_core/dz = -(c/z)(h_core - h_around).

    python entrainment.py <relative humidity> <grid spacing, m> [hours] [out.npz]
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np

import lattice as L
from box import P0, T0, vapour_pressure

LV, CP, G, RD = 2.5e6, 1004.64, 9.81, 287.


def sounding(p, rh, T_s=300., c=.75, rh_plume=.7, base=940e2):
    """Temperature of a plume without buoyancy, d(h*)/dz = -(c/z) L (1 - rh_plume) q*, and q at humidity ``rh``."""
    q_s = lambda T, p: .622 * float(vapour_pressure(T, L.NotDilute, L.Params())) / p          # noqa: E731
    fine = np.arange(1050e2, 60e2, -100.)
    T, z = np.full_like(fine, T_s), np.zeros_like(fine)
    for k in range(1, len(fine)):
        dz = RD * T[k - 1] / G * (fine[k - 1] - fine[k]) / fine[k - 1]
        z[k] = z[k - 1] + dz
        if fine[k] > base:
            T[k] = T[k - 1] - G / CP * dz
            continue
        q = q_s(T[k - 1], fine[k - 1])
        t, aim = T[k - 1], CP * T[k - 1] + LV * q - G * dz - c / z[k] * LV * (1 - rh_plume) * q * dz
        for _ in range(4):
            q = q_s(t, fine[k])
            t -= (CP * t + LV * q - aim) / (CP + LV**2 * q / (461.5 * t * t))
        T[k] = max(t, 195.)
    T = np.interp(-p, -fine, T)
    humid = np.where(p < 150e2, .3, np.where(p < 800e2, rh, .8))
    return T, humid * np.array([q_s(t, q) for t, q in zip(T, p)])


def start(rh, dx, width=64e3, members=3, levels=40):
    m = L.Setup(L.slab(dx), False, "upwind", True, drops=True)
    c = L.Physics(T_ground=301.15, tau_rad=1e30)
    s, p, b = L.start(m, L.Params(), c, (levels, members, round(width / dx)), depth=18e3)
    edge = p.p_top + p.g * np.concatenate([[0], np.cumsum(np.asarray(s.M[:, 0, 0]))])
    mid = .5 * (edge[1:] + edge[:-1])
    T, q = sounding(mid, rh)
    noisy = T[:, None, None] + .2 * np.random.default_rng(0).standard_normal(s.M.shape)
    R, cp = L.mixture(q, 0., p)
    S = s.M * (cp[:, None, None] * np.log(noisy / T0) - (R * np.log(mid / P0))[:, None, None])
    Q = s.M * q[:, None, None]
    s = s._replace(S=S, Q=Q, z=L.heights(s.M, S, Q, s.P, p))
    rate = np.where(mid < 800e2, 1 / 3600., 0.)
    return m, c._replace(nudge=tuple(map(jnp.asarray, (T, q, rate)))), s, p, b, mid


@jax.jit
def sample(s, p):
    """By level and member: mass flux, moist static energy and area of the core, moist static energy around it."""
    T = L.thermo(s.M, s.S, s.Q, s.P, s.z, p)[1]
    h = CP * T + G * .5 * (s.z[1:] + s.z[:-1]) + LV * s.Q / s.M
    w = .5 * (s.w + jnp.concatenate([s.w[1:], 0 * s.w[:1]]))
    core = (w > 1.) & (s.P / s.M > 1e-5)
    flux = s.M / (s.z[:-1] - s.z[1:]) * w * core
    around = jnp.where(core, 0., 1.)
    return jnp.stack([flux.mean(-1), (flux * h).mean(-1), core.mean(-1), (h * around).mean(-1), around.mean(-1),
                      .5 * (s.z[1:] + s.z[:-1]).mean(-1)])


def coefficient(f, low=2e3, high=8e3):
    """c from the sums of ``sample`` over time: the fall of h_core from ``low`` to ``high`` over what c = 1 would give."""
    flux, h_core, _, h_around, around, z = f
    z = z - z[-1]
    keep = (z > low) & (z < high) & (flux > .02 * flux.max())
    h_c, h_e, x = (h_core / flux)[keep], (h_around / around)[keep], np.log(z[keep])
    gap = h_c - h_e
    return (h_c[1:] - h_c[:-1]).sum() / -(.5 * (gap[1:] + gap[:-1]) * (x[1:] - x[:-1])).sum()


if __name__ == "__main__":
    rh, dx = float(sys.argv[1]), float(sys.argv[2])
    hours = float(sys.argv[3]) if len(sys.argv) > 3 else 5.
    m, c, s, p, b, mid = start(rh, dx)
    dt, every = .8, 375                                                                      # a sample each 5 minutes
    kept = []
    for k in range(round(hours * 3600 / (dt * every))):
        s, _ = L.run(s, m, p, c, b, dt, every)
        kept.append(np.asarray(sample(s, p)))
        if not np.isfinite(kept[-1]).all():
            sys.exit(f"not finite after {(k + 1) * dt * every / 3600:.1f} hours")
    late = np.mean(kept[len(kept) * 3 // 10:], 0)                                             # quantity, level, member
    z = late[5].mean(-1)
    by_member = [coefficient(late[:, :, i]) for i in range(late.shape[-1])]
    whole = coefficient(late.mean(-1))
    flux = late[0].mean(-1)
    top = z[np.where(flux > .1 * flux.max())[0].min()]
    print(f"humidity {rh:.0%}  spacing {dx:5.0f} m  c = {whole:.3f}, members " + " ".join(f"{q:.3f}" for q in by_member) +
          f"  core flux at 2, 5, 8 km: " + " ".join(f"{1e3 * np.interp(h, z[::-1], flux[::-1]):.1f}" for h in (2e3, 5e3, 8e3)) +
          f" g/m2/s  top {top / 1e3:.1f} km  core area at 3 km {np.interp(3e3, z[::-1], late[2].mean(-1)[::-1]):.3f}", flush=True)
    if len(sys.argv) > 4:
        np.savez(sys.argv[4], late=late, kept=np.array(kept), p=mid)
