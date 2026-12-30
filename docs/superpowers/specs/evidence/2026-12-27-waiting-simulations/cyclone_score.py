"""Scores of the 0.5 degree cyclone run (climt-fv issue 24) beside Willson et al. (2024, GMD 17, 2493).

    PYTHONPATH=<climt-fv at 0a07477> python cyclone_score.py RUN_FOLDER OUT_FOLDER

Their measures: MSP, the lowest surface pressure in a cell; MWS, the largest azimuthal mean of the wind speed 1 km above
the sea; rings 0.25 degrees wide. The 3-D state is daily, so MWS is too. The centre is the centroid of the pressure
deficit, not the lowest cell. Writes scores.json, scores.txt and three figures.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from climt_fv.dycore import sphere as S
from climt_fv.dycore.cases.sphere import tropical_cyclone

run, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
_, planet, column, _ = tropical_cyclone(36)
a, g, om = float(planet.radius), float(planet.g0), float(planet.omega)
lat, lon = -89.75 + .5 * np.arange(360), .25 + .5 * np.arange(720)
KM = np.radians(1) * a / 1e3                            # km in a degree
track = [json.loads(line) for line in open(run / "360.jsonl")]
RING = .25 * KM
edges = np.arange(0, 1600, RING)
mid = .5 * (edges[1:] + edges[:-1])
heights = np.arange(.25, 20, .5)


def box(day_line, half=30):
    j0 = int(round((day_line["lat"] + 89.75) * 2)) - half
    i0 = int(round((day_line["lon"] - .25) * 2)) - half
    return j0, i0, 2 * half + 1


def place(p, y, x):
    """Distance (km), and the unit vectors, from the centroid of the deficit below 1010 hPa within 3 degrees."""
    k = np.unravel_index(p.argmin(), p.shape)
    cy, cx = y[k[0]], x[k[1]]
    for _ in range(4):
        X, Y = np.meshgrid((x - cx) * np.cos(np.radians(y.mean())), y - cy)
        r = np.hypot(X, Y)
        w = np.clip(1005 - p, 0, None) * (r < 2.5)
        if w.sum() == 0:
            break
        cy += (w * Y).sum() / w.sum()
        cx += (w * X).sum() / w.sum() / np.cos(np.radians(y.mean()))
    X, Y = np.meshgrid((x - cx), y - cy)
    X = X * np.cos(np.radians(y))[:, None] * KM
    Y = Y * KM
    return np.hypot(X, Y), X, Y, cy, cx


def ring_mean(field, r):
    which = np.digitize(r.ravel(), edges) - 1
    good = which < len(mid)
    count = np.bincount(which[good], minlength=len(mid))
    with np.errstate(invalid="ignore"):
        return np.bincount(which[good], field.ravel()[good], minlength=len(mid)) / count


def holland(p, r):
    """Surface pressure as a smooth round low: p = pc + dp exp(-(R/r)^B). Gives pc, dp, R, B and the rms misfit."""
    near = r < 500
    def f(q):
        return q[0] + q[1] * np.exp(-(q[2] / np.maximum(r[near], 1.)) ** q[3]) - p[near]
    fit = least_squares(f, [p.min(), 1014 - p.min(), 80., 1.2], bounds=([850, 5, 20, .4], [1015, 150, 400, 3]))
    return (*map(float, fit.x), float(np.sqrt((fit.fun ** 2).mean())))


surface = []
for k, line in enumerate(track, 1):
    s = np.load(run / f"360-surface-{k:03d}.npz")
    j0, i0, n = box(line)
    J = slice(j0, j0 + n)
    I = np.arange(i0, i0 + n) % 720
    p = s["p"][J][:, I].astype(float)
    r, X, Y, cy, cx = place(p, lat[J], lon[i0] + .5 * np.arange(n))
    pc, dp, rm, b, miss = holland(p, r)
    j, i = np.unravel_index(p.argmin(), p.shape)
    surface.append(dict(day=line["day"], cell=float(p.min()), fitted=pc, R=rm, B=b, misfit=miss, lat=float(cy), lon=float(cx),
                        offset_km=float(r[j, i]), wind=line["wind_lowest_layer"]))

days = []
for d in range(1, 11):
    line = track[4 * d - 1]
    f = np.load(run / f"360-day{d:02d}.npz")
    j0, i0, n = box(line)
    parts = []
    for name in f.files[:5]:
        z = f[name]
        J = slice(j0 - 1, j0 + n) if z.shape[1] == 359 else slice(j0, j0 + n)
        parts.append(np.take(z[:, J], np.arange(i0, i0 + n + 1) % 720, axis=2).astype(float))
    m, M, v, s, q = parts
    at = S.air(S.SphereState(m, M, v[:, 1:], s, (q,)), planet, column)
    y = lat[j0:j0 + n]
    x = lon[i0] + .5 * np.arange(n + 1)
    R = a * np.cos(np.radians(y))[None, :, None]
    faces = np.full(m.shape, np.nan)
    faces[:, :, 1:] = M[:, :, 1:] / (.5 * (m[:, :, 1:] + m[:, :, :-1]) * R) - om * R
    c = slice(1, n)                                      # columns with both faces
    u = .5 * (faces[:, :, 1:-1] + faces[:, :, 2:])
    vc = .5 * (v[:, :-1] + v[:, 1:])[:, :, c]
    p_s = (at.p_i[-1] / 100)[:, c]
    T, vap, z = at.T[:, :, c], (q / m)[:, :, c], .5 * (at.z[1:] + at.z[:-1])[:, :, c] / 1e3
    x = x[c]
    r, X, Y, cy, cx = place(p_s, y, x)

    def level(field):
        """To fixed heights; below the lowest layer's middle, that layer's value."""
        return np.stack([[np.interp(heights, z[::-1, b, e], field[::-1, b, e]) for e in range(field.shape[2])]
                         for b in range(field.shape[1])], 0).transpose(2, 0, 1)

    U, V, TT, Q, PP = map(level, (u, vc, T, vap, np.log(at.p[:, :, c])))
    one = [np.stack([[np.interp(1., z[::-1, b, e], w[::-1, b, e]) for e in range(w.shape[2])] for b in range(w.shape[1])])
           for w in (u, vc)]
    rr = np.maximum(r, 1.)
    speed = np.hypot(*one)
    tangential = (one[1] * X - one[0] * Y) / rr
    radial = (one[0] * X + one[1] * Y) / rr
    prof, prof_t, prof_p = ring_mean(speed, r), ring_mean(tangential, r), ring_mean(p_s, r)
    env = (r > 700) & (r < 1100)
    warm = TT - TT[:, env].mean(1)[:, None, None]
    wall = np.stack([ring_mean(h, r) for h in ((V * X - U * Y) / rr)])
    inout = np.stack([ring_mean(h, r) for h in ((U * X + V * Y) / rr)])
    warm_r = np.stack([ring_mean(h, r) for h in warm])
    # gradient-wind balance at 1 km, from the ring means: v^2/r + f v = (1/rho) dp/dr, along the height of 1 km
    p1 = np.exp(np.stack([[np.interp(1., z[::-1, b, e], np.log(at.p[::-1, b, e + 1])) for e in range(z.shape[2])]
                          for b in range(z.shape[1])]))
    T1 = np.stack([[np.interp(1., z[::-1, b, e], T[::-1, b, e]) for e in range(z.shape[2])] for b in range(z.shape[1])])
    rho = p1 / (287. * T1)
    fc = 2 * om * np.sin(np.radians(cy))
    X_, Y_ = X * 1e3, Y * 1e3
    dpdr = (np.gradient(p1, X_[len(X_) // 2], axis=1) * X_ + np.gradient(p1, Y_[:, 0], axis=0) * Y_) / (rr * 1e3)
    G = ring_mean(dpdr / rho, r)
    rm_ = mid * 1e3
    balance = -.5 * fc * rm_ + np.sqrt(np.maximum((.5 * fc * rm_) ** 2 + rm_ * G, 0))
    k = int(np.nanargmax(prof[:20]))
    big = np.where(prof > 8)[0]
    core = warm_r[:, 0] if np.isfinite(warm_r[:, 0]).all() else warm_r[:, 1]
    days.append(dict(day=d, MSP=float(p_s.min()), MWS=float(prof[k]), RMW=float(mid[k]), tangential=float(np.nanmax(prof_t[:20])),
                     cell_1km=float(speed.max()), inflow_1km=float(np.nanmin(ring_mean(radial, r)[:30])),
                     inflow_low=float(np.nanmin(inout[0, :30])), outflow=float(np.nanmax(inout[24:])),
                     warm=float(np.nanmax(warm_r[:30, :4])), warm_km=float(heights[:30][np.nanargmax(np.nanmax(warm_r[:30, :4], 1))]),
                     size_8=float(mid[big[-1]]), lat=float(cy), lon=float(cx),
                     balance_at_RMW=float(balance[k] / prof_t[k])))
    days[-1]["arrays"] = (prof, prof_t, prof_p, wall, inout, warm_r, balance)

steady = [d for d in days if d["day"] >= 4]
mean = lambda k: float(np.mean([d[k] for d in steady]))
spread = lambda k: (float(min(d[k] for d in steady)), float(max(d[k] for d in steady)))
cells = np.array([s["cell"] for s in surface]); fits = np.array([s["fitted"] for s in surface]); t = np.array([s["day"] for s in surface])
late = t >= 4
jump = lambda x: float(np.abs(np.diff(x[late])).mean())
c6 = lambda k: np.array([s[k] for s in surface])
north = (surface[-1]["lat"] - surface[3]["lat"]) * KM; west = (surface[3]["lon"] - surface[-1]["lon"]) * KM * np.cos(np.radians(20))
summary = dict(MSP_6h_days4to10=[float(cells[late].min()), float(cells[late].max()), float(cells[late].mean())],
               lowest=[float(cells.min()), float(t[cells.argmin()])], fitted_days4to10=[float(fits[late].min()), float(fits[late].max()), float(fits[late].mean())],
               jump_6h_cell=jump(cells), jump_6h_fitted=jump(fits),
               corr_cell_with_offset=float(np.corrcoef(cells[late], c6("offset_km")[late])[0, 1]),
               std_cell=float(cells[late].std()), std_fit=float(fits[late].std()),
               MWS=[mean("MWS"), *spread("MWS")], RMW=[mean("RMW"), *spread("RMW")], tangential=[mean("tangential"), *spread("tangential")],
               warm=[mean("warm"), *spread("warm")], size_8=[mean("size_8"), *spread("size_8")], balance=[mean("balance_at_RMW"), *spread("balance_at_RMW")],
               first_below_990=float(t[np.argmax(cells < 990)]), drift_north_km=north, drift_west_km=west,
               drift_speed=float(np.hypot(north, west) * 1e3 / ((t[-1] - t[3]) * 86400)), mass=track[-1]["mass"], vapour=track[-1]["vapour"],
               lowest_vapour=min(q["lowest_vapour"] for q in track),
               first_last_dt=[track[0]["dt"], track[-1]["dt"]], hours=sum(q["seconds"] for q in track) / 3600)
json.dump(dict(summary=summary, days=[{k: v for k, v in d.items() if k != "arrays"} for d in days], surface=surface), open(out / "scores.json", "w"), indent=1)
with open(out / "scores.txt", "w") as h:
    for k, v in summary.items():
        print(f"{k:28s}", v, file=h)
    print("\nday  MSP   MWS  RMW  v_t  cell1km  inflow  outflow  warm @km  size8  lat  lon  balance/v_t", file=h)
    for d in days:
        print("%3d %6.1f %5.1f %4.0f %5.1f %6.1f %7.1f %6.1f %6.1f %4.1f %6.0f %6.2f %7.2f %5.2f" % tuple(
            d[k] for k in ("day", "MSP", "MWS", "RMW", "tangential", "cell_1km", "inflow_low", "outflow", "warm", "warm_km", "size_8", "lat", "lon", "balance_at_RMW")), file=h)
    print("\nday  cell  fitted  R  B  misfit  offset", file=h)
    for s in surface:
        print("%5.2f %6.1f %6.1f %5.0f %5.2f %5.2f %5.0f" % tuple(s[k] for k in ("day", "cell", "fitted", "R", "B", "misfit", "offset_km")), file=h)
np.savez(out / "profiles.npz", r=mid, z=heights, **{f"{n}{d['day']:02d}": A for d in days for n, A in zip(("speed", "vt", "p", "vt_rz", "vr_rz", "warm_rz", "balance"), d["arrays"])})
print(open(out / "scores.txt").read())
