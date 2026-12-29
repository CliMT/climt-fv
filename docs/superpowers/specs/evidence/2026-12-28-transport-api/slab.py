"""As the case "false" of rain.py, harder: every column reaches 99.5 % of saturation in the exact solution, and the moist air is
a slab (400, 800 or 1600 m) with dry air on both sides, or a layer from the ground ("deep"). Its relative humidity before the lift is
either flat in q ("q") or in relative humidity ("rh")."""
import numpy as np, rain as R, rk12
import climt_fv.dycore.config as CF
from climt_fv.integrate import ws_rk3
depth = np.array([400., 800., 1600., 9999.]); tops = np.linspace(2600., 3400., 17)
def prof(z, kind):
    z = z[..., None, None]; inside = (z < tops) & (z > tops-depth[:, None]); x = np.where(inside, 1., .2)
    return x*(R.qsat(tops) if kind == "q" else R.qsat(z))
zf = np.linspace(0, 6000, 6001)
def peak(kind): return np.max([prof(R.lifted(zf, s*R.T/np.pi), kind)/R.qsat(zf)[:, None, None] for s in np.linspace(0, 1, 21)], axis=(0, 1))
def run(nz, sch, lim, kind, pk, dt=600.):
    s = np.linspace(0, 1, nz+1); ze = R.H*(.35*s+.65*s**2.2); dz = np.diff(ze); f = 40
    zs = ze[:-1, None]+dz[:, None]*(np.arange(f)+.5)/f; w = R.rho(zs)/R.rho(zs).sum(1, keepdims=True)
    m = (R.rho(zs).mean(1)*dz)[:, None, None]; qs = (w*R.qsat(zs)).sum(1)[:, None, None]
    q0 = np.minimum((w[..., None, None]*prof(zs, kind)).sum(1)*.995/pk, qs)
    F0 = (R.rho(ze)*R.W(ze))[1:-1, None, None]*np.ones_like(q0[0]); end = lambda g: np.pad(g, ((1, 1), (0, 0), (0, 0)))
    def rates(a, t):
        c = a/m; F = F0*np.cos(np.pi*t/R.T)
        return c*np.diff(end(F), axis=0)-np.diff(end(F*CF.level_value(c, F, sch, lim, positive_ends=lim is not None)), axis=0)
    a = m*q0; rn = 0.
    for k in range(round(R.T/dt)):
        ts = iter((k*dt, k*dt+dt/3, k*dt+dt/2)); a, _ = ws_rk3(a, lambda x: (rates(x, next(ts)), 0.), dt)
        over = np.maximum(a-m*qs, 0); a = a-over; rn = rn+over.sum(0)
    return rn, (m*q0).sum(0)
for kind in ("q", "rh"):
    pk = peak(kind)
    for nz in (30, 60):
        print("\nmoist air uniform in %s, %d levels: false rain in 1/1000 mm, mean over tops (largest); slab 400, 800, 1600 m, deep" % (kind, nz))
        for sch, lim in (("upwind3","monotone"),("upwind5","colella_sekora"),("centred6","colella_sekora"),("centred6","lin"),("centred6",None)):
            r, s = run(nz, sch, lim, kind, pk); print("%-9s %-15s" % (sch, lim), "  ".join("%7.2f (%7.2f)" % (x.mean()*1e3, x.max()*1e3) for x in r), flush=True)
