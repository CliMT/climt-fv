"""DCMIP 1-1 at 1 deg and 60 levels with q1 and q3 under four settings of the vertical sweep and the limiters.

full11.py FOLDER [DEGREES] [STEPS]: one process per tracer and pair of settings; goes on from the last whole day.
  now     colella_sekora everywhere, centred4 (the run of issue 38)
  lin     vertical: centred6 with the quasi-monotonic constraint of Lin (2004), eqs. B5 and B6, and parabolas above 0
  A       vertical: centred6 without a limiter, the flux cut only where a cell mean would go below 0
  A-free  as A, and no limiter in the horizontal
The horizontal sweeps are centred4 always."""
import json, os, sys, time
from multiprocessing import Process
from pathlib import Path
import numpy as np
import cures2                                                   # adds the limiter "huynh_pos"
from climt_fv import LatLonGrid
from climt_fv.reconstruct import HALO, edge_pairs
from climt_fv.stencil import open_cells_from_closed
from climt_fv.transport import ffsl_sweep, vertical_ffsl
from validation.cases.dcmip2012 import A, TAU_11, Z_TOP, density, levels, tracers_1_1, winds_1_1
from validation.diagnostics import normalised_norms
from validation.run import grid_L

CS = "colella_sekora"
HORIZONTAL = {"now": CS, "lin": CS, "A": CS, "A-free": None}
PIECES = [(t, p) for t in ("q1", "q3") for p in (("now", "lin"), ("A", "A-free"))]
NLEV = 60


def above_zero(m, q, F):
    """Vertical sweep of (levels, columns): centred6 without a limiter, the outflow of a cell cut where its mean would
    go below 0 against the first-order step (flux correction, Zalesak 1979, with the lower bound 0 only)."""
    closed = np.zeros(len(q)+1, bool); closed[[0, -1]] = True
    L, R = edge_pairs(np.pad(q, ((HALO, HALO), (0, 0)), mode="edge"), "centred6", axis=-2,
                      open_cells=open_cells_from_closed(closed, periodic=False))
    f = F[1:-1]; up = f > 0; c = np.abs(f)/np.where(up, m[:-1], m[1:])
    if c.max() > 1: raise ValueError(f"vertical Courant number {c.max():.2f}")
    d, s = R-L, 6*(q-.5*(L+R))
    high = f*np.where(up, R[:-1]-.5*c*(d[:-1]-(1-2/3*c)*s[:-1]), L[1:]+.5*c*(d[1:]+(1-2/3*c)*s[1:]))
    low = f*np.where(up, q[:-1], q[1:])
    ends = lambda a: np.pad(a, ((1, 1), (0, 0)))
    a = ends(high-low); m1 = m-np.diff(F, axis=0); first = (m*q-np.diff(ends(low), axis=0))/m1
    out = np.maximum(a[1:], 0)-np.minimum(a[:-1], 0); room = np.maximum(first, 0)*m1
    some = out > room
    share = np.where(some, room/np.where(some, out, 1.), 1.)
    a[1:-1] *= np.where(a[1:-1] > 0, share[:-1], share[1:])
    return m1, first-np.diff(a, axis=0)/m1


def piece(folder, tracer, names, degrees, steps):
    t0 = time.time(); label = f"{tracer}-{'-'.join(names)}"; state = folder/f"{label}-latest.npz"
    if (folder/f"{label}.done").exists(): return
    dt = 1800.; period = round(TAU_11/dt); last = steps or period
    g = LatLonGrid.from_sampling("gl", grid_L(degrees), radius=A, nlev=NLEV)
    z = levels(NLEV); zc = (.5*(z[1:]+z[:-1]))[:, None, None]; zf = z[:, None, None]
    lon, lat = g.lon[None, None, :], g.lat[None, :, None]; shape = (NLEV, g.nlat, g.nlon); one = np.ones(shape)
    q0 = tracers_1_1(lon, lat, zc)[tracer]*one; volume = g.cell_measure*(Z_TOP/NLEV)*np.ones((NLEV, 1, 1))
    m = density(zc)*volume*one; q = np.stack([q0]*len(names)); start = 0
    if state.exists():
        with np.load(state) as f: m, q, start = f["m"], f["q"], int(f["n"])
        print(label, "goes on from step", start, flush=True)
    limiter = tuple(HORIZONTAL[k] for k in names)

    def vertical(m, q, up):
        new = []
        for k, qk in zip(names, q):
            if k in ("now", "lin"):
                m1, x = vertical_ffsl(m, qk, g, up, scheme="centred4" if k == "now" else "centred6",
                                      limiter=CS if k == "now" else "huynh_pos", max_whole_cells=2)
            else:
                m1, x = (v.reshape(shape) for v in above_zero(m.reshape(NLEV, -1), qk.reshape(NLEV, -1),
                                                              up.reshape(NLEV+1, -1)))
            new.append(x)
        return m1, np.stack(new)

    def line(n):
        for k, x in zip(names, q):
            e = normalised_norms(x, q0, volume)
            with open(folder/f"{label}.jsonl", "a") as out:
                out.write(json.dumps(dict(tracer=tracer, setting=k, step=n, day=n*dt/86400, **e, min=float(x.min()),
                          max=float(x.max()), tracer_mass=float((m*x).sum()), wall=time.time()-t0))+"\n")

    for n in range(start, last):
        t = (n+.5)*dt
        u, v, _ = winds_1_1(lon, lat, zc, t)
        ux, vy = g.faces_from_centres(u*one, v*one, order=4)
        cx, cy = g.courant_x(ux, dt), g.courant_y(vy, dt)
        up = density(zf)*winds_1_1(lon, lat, zf, t)[2]*g.cell_measure*dt*np.ones((1, 1, g.nlon)); up[[0, -1]] = 0
        H = lambda m, q, axis, c: ffsl_sweep(m, q, g, axis, courant=c, scheme="centred4", limiter=limiter)[:2]
        if n % 2: m, q = H(*H(*vertical(m, q, up), -2, cy), -1, cx)
        else: m, q = vertical(*H(*H(m, q, -1, cx), -2, cy), up)
        if (n+1) % 48 == 0 or n+1 == last:
            line(n+1)
            tmp = folder/f"{label}-tmp.npz"; np.savez(tmp, m=m, q=q, n=n+1); os.replace(tmp, state)
            print(label, "step", n+1, "%.0f s" % (time.time()-t0), flush=True)
        if n+1 == period//2: np.savez(folder/f"{label}-day6.npz", q=q.astype("f4"))
    (folder/f"{label}.done").touch()


if __name__ == "__main__":
    folder = Path(sys.argv[1]); folder.mkdir(parents=True, exist_ok=True)
    degrees = float(sys.argv[2]) if len(sys.argv) > 2 else 1.; steps = int(sys.argv[3]) if len(sys.argv) > 3 else None
    jobs = [Process(target=piece, args=(folder, *p, degrees, steps)) for p in PIECES]
    for j in jobs: j.start()
    for j in jobs: j.join()
    for f in sorted(folder.glob("q*.jsonl")):
        for r in [json.loads(s) for s in f.read_text().splitlines()][-2:]:
            print("%(tracer)s %(setting)-7s day %(day)5.2f  l1 %(l1).4f l2 %(l2).4f linf %(linf).4f  min %(min).4f max %(max).4f" % r)
    sys.exit(any(j.exitcode for j in jobs))
