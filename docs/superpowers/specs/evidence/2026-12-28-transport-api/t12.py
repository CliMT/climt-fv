"""DCMIP 1-2 with 8 columns (the flow and tracer are uniform along longitude): which part of the scheme makes the error."""
import sys, time
import numpy as np
from climt_fv import LatLonGrid
from climt_fv.transport import ffsl_sweep, vertical_ffsl
from validation.cases.dcmip2012 import A, Z_TOP, density, levels, winds_1_2, tracers_1_2, TAU_12
from validation.diagnostics import normalised_norms
from validation.run import grid_L

NC = 1
def run(dl=1.0, nlev=60, dt=450., sy="centred4", ly="colella_sekora", sz="centred4", lz="colella_sekora", order="alt", flux="point", every=1):
    L = grid_L(dl); x, _ = np.polynomial.legendre.leggauss(L)
    g = LatLonGrid.from_latitudes(np.degrees(np.arcsin(x)), NC, A, edges="gaussian", nlev=nlev)
    z = levels(nlev); zc = .5*(z[1:]+z[:-1])[:, None, None]; zf = z[:, None, None]
    lon, lat = g.lon[None, None, :], g.lat[None, :, None]
    one = np.ones((nlev, g.nlat, NC))
    q0 = tracers_1_2(lon, lat, zc)["q1"]*one; q = q0
    vol = g.cell_measure*(Z_TOP/nlev)*np.ones((nlev, 1, 1)); m = density(zc)*vol*one
    N = round(TAU_12/dt); cy_max = cz_max = 0
    for n in range(N):
        t = (n+.5)*dt
        u, v, _ = winds_1_2(lon, lat, zc, t)
        cy = g.courant_y(g.faces_from_centres(0*one, v*one, order=4)[1], dt)
        if flux == "point":
            up = density(zf)*winds_1_2(lon, lat, zf, t)[2]*g.cell_measure*dt*np.ones((1, 1, NC))
        else:   # the exact stream function: rho*w*cos(lat) = d/dlat of S / a, so the mean over the row is a difference
            e = g.lat_edges[None, :, None]
            K, W0, R = 5, .15, density(0.)
            S = R*W0/K*np.sin(np.pi*zf/Z_TOP)*np.cos(np.pi*t/TAU_12)*np.sin(K*e)*np.cos(e)**2
            up = A*A*g.dlon*(S[:, 1:]-S[:, :-1])*dt*np.ones((1, 1, NC)) if hasattr(g, "dlon") else A*A*(2*np.pi/NC)*(S[:, 1:]-S[:, :-1])*dt*np.ones((1, 1, NC))
        up[[0, -1]] = 0
        def Y(m, q): return ffsl_sweep(m, q, g, -2, courant=cy, scheme=sy, limiter=ly)[:2]
        def Z(m, q, f=1.): return vertical_ffsl(m, q, g, up*f, scheme=sz, limiter=lz, max_whole_cells=3)
        if every > 1:       # `every` sweeps in latitude to one in the vertical, with the flux summed over them; order alternates
            k = n % every; total = up if k == 0 else total+up
            first = (n//every) % 2 == 1
            if first and k == 0:
                total = sum(density(zf)*winds_1_2(lon, lat, zf, (n+j+.5)*dt)[2]*g.cell_measure*dt*np.ones((1, 1, NC)) for j in range(every)); total[[0, -1]] = 0
                m, q = vertical_ffsl(m, q, g, total, scheme=sz, limiter=lz, max_whole_cells=5)
            m, q = Y(m, q)
            if not first and k == every-1: m, q = vertical_ffsl(m, q, g, total, scheme=sz, limiter=lz, max_whole_cells=5)
        elif order == "strang": m, q = Z(m, q, .5); m, q = Y(m, q); m, q = Z(m, q, .5)
        elif n % 2: m, q = Z(m, q); m, q = Y(m, q)
        else: m, q = Y(m, q); m, q = Z(m, q)
        cy_max = max(cy_max, abs(cy).max()); cz_max = max(cz_max, (abs(up[1:-1])/m[1:]).max())
    e = normalised_norms(q, q0, vol)
    return e, cy_max, cz_max, q.min(), q.max()

if __name__ == "__main__":
    print("CAM-FV 1 deg              0.0411 0.0536 0.1575")
    M, C, U = "monotone", "colella_sekora", None
    for kw in [dict(ly=M, lz=M), {}, dict(ly=U, lz=U), dict(ly=U), dict(lz=U), dict(sz="centred6"), dict(sy="centred6"),
               dict(sy="centred6", sz="centred6"), dict(dt=225.), dict(dt=900.*.5*.5*.5*1), dict(order="strang"), dict(flux="stream"),
               dict(nlev=120), dict(dl=.5, dt=225.), dict(dl=.5, dt=225., nlev=120), dict(sy="centred6", sz="centred6", ly=U, lz=U),
               dict(ly=M, lz=M, sy="centred6", sz="centred6"), dict(dt=225., ly=M, lz=M)]:
        t0 = time.time()
        try:
            e, a, b, lo, hi = run(**kw)
            print("%-75s %.4f %.4f %.4f  cy %.2f cz %.2f  min %.4f max %.4f %4.0fs" % (kw, e["l1"], e["l2"], e["linf"], a, b, lo, hi, time.time()-t0), flush=True)
        except ValueError as err: print(kw, "ValueError", str(err)[:100], flush=True)
