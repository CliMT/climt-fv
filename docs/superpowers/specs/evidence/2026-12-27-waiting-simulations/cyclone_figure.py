"""python cyclone_figure.py OUT_FOLDER  -> cyclone_scores.png, from scores.json and profiles.npz of cyclone_score.py."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1])
q = json.load(open(out / "scores.json")); p = np.load(out / "profiles.npz")
INK, SOFT, GRID, BLUE, ORANGE, BAND = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#efefef"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial"], "font.size": 11, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#c2c2c2", "axes.titlelocation": "left",
                     "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
g = lambda k, w="surface": np.array([s[k] for s in q[w]])
f, a = plt.subplots(2, 3, figsize=(16, 9.2), layout="constrained")
t, d = g("day"), g("day", "days")


def groups(ax, bands, x=(4, 10)):
    for lo, hi, text, shade in bands:
        ax.fill_between(x, lo, hi, color=shade, lw=0, zorder=0)
        low = hi <= 970 and lo >= 900                       # the curve runs along the top of this one
        ax.text(x[1] - .08, lo + 1 if low else hi - 1, text, ha="right", va="bottom" if low else "top", fontsize=9, color=SOFT)


ax = a[0, 0]; ax.grid(False)
groups(ax, [(950, 970, "ACME-A, CAM-SE, FV3", "#dcdcdc"), (970, 990, "CSU-CP, CSU-LZ, DYNAMICO, GEM, FVM, ICON", BAND)])
ax.plot(t, g("cell"), color=BLUE, lw=2); ax.set(title="Lowest surface pressure (hPa)", xlabel="day", xlim=(0, 10), ylim=(945, 1010))
ax = a[0, 1]; ax.grid(False)
groups(ax, [(25, 35, "CSU-CP, CSU-LZ, FVM, GEM, NICAM", BAND), (35, 55, "ACME-A, CAM-SE, FV3, DYNAMICO, ICON", "#dcdcdc")])
ax.plot(d, g("MWS", "days"), color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5); ax.set(title="Largest ring-mean wind at 1 km (m/s)", xlabel="day", xlim=(0, 10.2), ylim=(20, 60))
ax = a[0, 2]
r = p["r"]; S = np.array([p[f"speed{k:02d}"] for k in range(4, 11)]); ok = np.isfinite(S).sum(0) >= 4
lo, hi, m = np.nanmin(S[:, ok], 0), np.nanmax(S[:, ok], 0), np.nanmean(S[:, ok], 0)
ax.fill_between(r[ok], lo, hi, color="#cce3fd", lw=0); ax.plot(r[ok], m, color=BLUE, lw=2)
ax.text(330, 24, "mean and range,\ndays 4 to 10", color=SOFT, fontsize=9.5); ax.set(title="Ring-mean wind at 1 km (m/s)", xlabel="km from the centre", xlim=(0, 1000), ylim=(0, 50))
ax = a[1, 0]
lon, lat = g("lon"), g("lat"); ax.plot(lon, lat, color=BLUE, lw=2)
for k in (3, 11, 19, 27, 35, 39):
    ax.plot(lon[k], lat[k], "o", color=BLUE, ms=8, mec="white", mew=1.5); ax.text(lon[k] + .5, lat[k], f"day {t[k]:.0f}", va="center", fontsize=9.5, color=SOFT)
ax.set(title="Track", xlabel="°E", ylabel="°N", xlim=(164, 184), ylim=(9, 30)); ax.set_aspect(1 / np.cos(np.radians(20)))


def section(ax, name, levels, cmap, title, lines):
    F = np.nanmean([p[f"{name}{k:02d}"] for k in range(4, 11)], 0); use = np.isfinite(F).all(0)
    c = ax.contourf(r[use], p["z"], F[:, use], levels, cmap=cmap, extend="both"); f.colorbar(c, ax=ax, pad=.01)
    if lines is not None:
        n = ax.contour(r[use], p["z"], F[:, use], lines, colors=INK, linewidths=.8); ax.clabel(n, fontsize=8)
    ax.grid(False); ax.set(title=title, xlabel="km from the centre", ylabel="km above the sea", xlim=(20, 600), ylim=(0, 18))


from matplotlib.colors import LinearSegmentedColormap as LC
seq = LC.from_list("s", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"]); div = LC.from_list("d", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#a83212"])
section(a[1, 1], "vt_rz", np.arange(0, 48, 5), seq, "Wind around the centre, days 4 to 10 (m/s)", None)
section(a[1, 2], "warm_rz", np.arange(-10, 11, 2), div, "Warmth against 700–1100 km away, days 4 to 10 (K)", None)
f.suptitle("The 0.5° cyclone lies among the published 50 km models (grey ranges: Willson et al. 2024, days 4–10)", x=.01, ha="left", fontsize=15, fontweight="bold")
f.savefig(out / "cyclone_scores.png", dpi=110)
P = np.array([p[f"p{k:02d}"] for k in range(1, 11)])
print("mean profile max %.1f at %.0f km; pressure at first ring %.1f" % (m.max(), r[ok][m.argmax()], np.nanmean(P[3:], 0)[np.isfinite(P[3:]).any(0)][0]))
