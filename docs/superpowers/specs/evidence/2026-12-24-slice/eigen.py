"""Is air at rest over flat ground stable in the discrete model? Eigenvalues of the semi-discrete equations, linearised by automatic differentiation.

A resting, stably stratified atmosphere has no growing mode. The table gives the fastest growth and where in the vertical that mode's wind is largest.

    python eigen.py            # by force, model, layers and stratification
    python eigen.py causes
    python eigen.py spacings
    python eigen.py damping
    python eigen.py modes
    python eigen.py balanced
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

import slice_runs as R

L = R.L
jax.config.update("jax_enable_x64", True)


CHOICES = 0., .01, .03, .1, .2


def growth(force, hydrostatic, nz, d, top, equal="mass", lapse=0., nx=8, remainder=True, exchange=True):
    L.FORCE, L.EXCHANGE = force, exchange
    p = L.Params(g=9.81, Rd=287., cpd=1004.)._replace(p_top=top)
    share = np.linspace(0, 1, nz + 1)
    p_i = top + share * (1e5 - top) if equal == "mass" else 1e5 * (top / 1e5)**(1 - share)
    mid = .5 * (p_i[1:] + p_i[:-1])
    T = 288. * (mid / 1e5)**(p.Rd * lapse / p.g)
    s = R.state(p_i[:, None, None], T[:, None, None] + np.zeros((nz, 1, nx)), p)
    b = jnp.asarray(np.diff(p_i) / (1e5 - top))[:, None, None]
    m = L.Setup(L.slab(d), hydrostatic, "centred", moist=False, remainder=remainder)
    size = nz * nx
    scale = [np.ones(size), np.asarray(s.M).ravel(), np.asarray(s.M).ravel() * 1e3, np.full(size, 1e3), np.ones(size)]

    def unpack(y):
        u, M, S, z, w = [c.reshape(nz, 1, nx) * a.reshape(nz, 1, nx) for c, a in zip(jnp.split(y, 5), scale)]
        return s._replace(u=u[None], M=M, S=S, z=jnp.concatenate([z, 0 * z[:1]]), w=w)

    def rate(y):
        r, _ = R.adiabatic(unpack(y), m, p, b)
        return jnp.concatenate([(c.ravel() / a) for c, a in zip((r.u, r.M, r.S, r.z[:-1], r.w), scale)])

    y = jnp.concatenate([c.ravel() / a for c, a in zip((s.u, s.M, s.S, s.z[:-1], s.w), scale)])
    A = np.asarray(jax.jacfwd(rate)(y))
    if hydrostatic:                                             # z and w do not evolve
        A = A[:3 * size, :3 * size]
    lam, V = np.linalg.eig(A)
    i = lam.real.argmax()
    wind = np.abs(V[:size, i]).reshape(nz, nx).max(1)
    return lam[i], int(wind.argmax())


def causes():
    """What the growth needs: the exchange of mass between layers, the returned heat."""
    for args in (("mass", 2e3, 2e4), ("depth", 1e3, 2.5e4)):
        for name, options in (("whole model", {}), ("no heat returned", dict(remainder=False)), ("no exchange between layers", dict(exchange=False))):
            lam, k = growth("flux", False, 10, args[1], args[2], args[0], **options)
            print(f"layers of equal {args[0]:6s}  {name:28s} growth per hour {lam.real * 3600:9.3g}   frequency {abs(lam.imag):.2f} per s", flush=True)


def damping():
    """The fastest growth with a bulk viscosity of 0 to 0.1 x speed of sound x smallest cell width, and the slowest-damped gravity wave's loss."""
    print("equal   layers  dx m    growth per hour at", *CHOICES)
    for equal, nz, d in (("mass", 10, 1e3), ("mass", 10, 2e3), ("mass", 20, 500.), ("depth", 10, 500.), ("depth", 10, 1e3), ("depth", 20, 500.),
                         ("depth", 20, 250.), ("mass", 20, 2e4)):
        row = []
        for L.BULK in CHOICES:
            row.append(growth("flux", False, nz, d, 2e4, equal)[0].real * 3600)
        print(f"{equal:8s}{nz:4d}{d:8.0f}  ", *(f"{r:10.2g}" for r in row), flush=True)


def modes():
    """The growing modes with bulk viscosity 0.1: with which force, with or without exchange, how fast they turn, and their wavelength."""
    L.BULK = .1
    for force in ("flux", "energy"):
        for exchange in (True, False):
            lam, k = growth(force, False, 10, 1e3, 2e4, "depth", exchange=exchange)
            print(f"force {force:7s} exchange {exchange!s:6s} growth per hour {lam.real * 3600:9.3g}   frequency {abs(lam.imag):.4f} per s   level {k}", flush=True)
    print("N of isothermal air", 9.81 / np.sqrt(1004 * 288))


def balanced():
    """The whole model with z moved by the exchange as in a balanced column, with bulk viscosity 0, 0.03 and 0.1."""
    L.BALANCED = True
    print("equal   layers  dx m  lapse    growth per hour at bulk viscosity 0, 0.03, 0.1")
    for equal, nz, d, lapse in (("mass", 10, 1e3, 0.), ("mass", 10, 2e3, 0.), ("mass", 20, 500., 0.), ("depth", 10, 500., 0.),
                                ("depth", 10, 1e3, 0.), ("depth", 20, 500., 6.5e-3), ("depth", 20, 250., 0.), ("mass", 20, 2e4, 0.)):
        row = []
        for L.BULK in (0., .03, .1):
            row.append(growth("flux", False, nz, d, 2e4, equal, lapse)[0].real * 3600)
        print(f"{equal:8s}{nz:4d}{d:8.0f}{lapse * 1e3:6.1f}  ", *(f"{r:10.2g}" for r in row), flush=True)


def spacings():
    """Growth of the full model over spacing, layers and the number of columns."""
    print("equal   layers  dx m   columns   growth per hour, frequency per s")
    for equal in ("mass", "depth"):
        for nz in (10, 20):
            for d in (500., 1e3, 2e3, 4e3, 8e3):
                lam, _ = growth("flux", False, nz, d, 2e4, equal, nx=8)
                print(f"{equal:8s}{nz:4d}{d:8.0f}   8  {lam.real * 3600:10.3g}{abs(lam.imag):8.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:]:
        globals()[sys.argv[1]]()
        sys.exit()
    print("force   model        layers  lid hPa  of equal  dx m   lapse     fastest growth per hour   its frequency per s   level of its wind (0 = top)")
    for nz, d, top, equal, lapse in ((10, 2e3, 2e4, "mass", 0.), (20, 1e3, 2e4, "mass", 0.), (10, 2e3, 2e4, "depth", 0.), (10, 2e4, 2e4, "mass", 0.),
                                     (10, 2e3, 2e4, "mass", 6.5e-3), (10, 1e3, 2.5e4, "depth", 0.)):
        for force in ("flux", "energy"):
            for hydrostatic in (True, False):
                lam, k = growth(force, hydrostatic, nz, d, top, equal, lapse)
                print(f"{force:8s}{'hydrostatic' if hydrostatic else 'full':13s}{nz:4d}{top / 100:9.0f}  {equal:8s}{d:7.0f}{lapse * 1e3:7.1f}"
                      f"{lam.real * 3600:16.3g}{abs(lam.imag):22.2e}{k:12d}", flush=True)
