"""DCMIP 1-2 as a latitude-height slice carried the way the models carry tracers: Runge-Kutta (ws_rk3), face values of
latlon_transport.face_y and dycore.config.level_value. "lin" is the constraint of Lin (2004), eqs. B5, B6, in the vertical.
rk12.py DEGREES LEVELS DT SETTING...   a setting: hscheme/hlimiter/vscheme/vlimiter,
with "/cut" no cell loses more in a step than it held (latlon_transport.no_more_than)."""
import sys, time, numpy as np

from cures2 import huynh
import climt_fv.dycore.config as CF, climt_fv.latlon_transport as LL
from climt_fv.integrate import ws_rk3
from climt_fv.limiters import apply_limiter
from validation.cases.dcmip2012 import A, TAU_12, Z_TOP, density, tracers_1_2, winds_1_2
from validation.diagnostics import normalised_norms
CF.apply_limiter = lambda q, L, R, lim, axis=-1: huynh(q, L, R, axis, lim == "lin+") if lim in ("lin", "lin+") else apply_limiter(q, L, R, lim, axis=axis)
name = lambda s: None if s == "none" else s
def run(deg, nz, dt, hs, hl, vs, vl, cut=None):
    ny = round(180/deg); dz = Z_TOP/nz; dy = np.pi/ny
    ze = np.linspace(0, Z_TOP, nz+1)[:, None, None]; z = .5*(ze[1:]+ze[:-1])
    le = np.linspace(-np.pi/2, np.pi/2, ny+1)[None, :, None]; la = .5*(le[:, 1:]+le[:, :-1]); two = np.ones(2)
    area = (np.sin(le[:, 1:])-np.sin(le[:, :-1]))/dy                         # in units of a dy
    vol = area*dz*np.ones((nz, 1, 1))*two; m0 = density(z)*vol
    q0 = tracers_1_2(0., la, z); q0 = (q0["q1"] if isinstance(q0, dict) else q0)*np.ones((nz, ny, 2))
    n = round(TAU_12/dt); room = [0.]
    def rates(state, t):
        m, a = state; c = a/m
        G = density(z)*winds_1_2(0., le, z, t)[1]*np.cos(le)*dz/(A*dy)*two; G[:, [0, -1]] = 0
        W = (density(ze)*winds_1_2(0., la, ze, t)[2]*area)[1:-1]*two
        Gc = G*LL.face_y(c, G, hs, name(hl)); Wc = W*CF.level_value(c, W, vs, name(vl), tapered_ends=vl == "monotone")
        if cut:
            _, fy, fz = LL.no_more_than(room[0]/dt, 0*Gc[:, 1:], Gc, Wc); Gc, Wc = Gc*fy, Wc*fz
        end = lambda f: np.pad(f, ((1, 1), (0, 0), (0, 0)))
        return tuple(-np.diff(g, axis=1)-np.diff(end(w), axis=0) for g, w in ((G, W), (Gc, Wc)))
    s = (m0, m0*q0); worst = 0.
    for k in range(n):
        room[0] = s[1]; times = iter((k*dt, k*dt+dt/3, k*dt+dt/2))
        s, _ = ws_rk3(s, lambda x: (rates(x, next(times)), 0.), dt)
    q = s[1]/s[0]; e = normalised_norms(q, q0, vol)
    return e, q.min(), q.max()
if __name__ == "__main__":
    deg, nz, dt = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    for s in sys.argv[4:]:
        t0 = time.time(); e, lo, hi = run(deg, nz, dt, *s.split("/"))
        print("%-44s %.4f %.4f %.4f  min %.4f max %.4f %3.0fs" % (s, e["l1"], e["l2"], e["linf"], lo, hi, time.time()-t0), flush=True)
