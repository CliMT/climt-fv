"""Scores of saved runs (``results/*.npz``).

    python compare.py wave wave_64 gfs_wave_256 ...   rms differences of surface pressure from the first, day by day
    python compare.py climate climate_32 gfs_climate_96

The others are interpolated bilinearly to the grid of the first, as in Lauritzen et al. (2010), and beside them stand
the numbers read by eye from that paper's figures 21 and 23, left column: the spread of the published reference runs,
and CAM-FV's distance from them at 2 and 1 degree."""

import sys
from pathlib import Path

import numpy as np

import cases

RESULTS = Path(__file__).parent / "results"
#: Read off the figures to about 15 %, hPa, by day. A point on a logarithmic axis, not a published number.
SPREAD = {6: .055, 7: .12, 8: .24, 9: .41, 10: .7}
CAM_FV_2 = {6: .13, 7: .3, 8: .75, 9: 1.5, 10: 2.2}
CAM_FV_1 = {6: .05, 7: .11, 8: .27, 9: .53, 10: .9}


def on_grid(field, lat, lon, new_lat, new_lon):
    """Bilinear on the sphere's grid; beyond the last rows the value next to the pole."""
    order = np.argsort(lat)
    lat, field = lat[order], field[order]
    turn = 2 * np.pi
    wide = np.concatenate([lon[-1:] - turn, lon, lon[:1] + turn])
    field = np.concatenate([field[:, -1:], field, field[:, :1]], axis=1)
    rows = np.stack([np.interp(new_lon % turn, wide, row) for row in field])
    return np.stack([np.interp(new_lat, lat, column) for column in rows.T], axis=1)


def rms(difference, lat):
    return np.sqrt((np.cos(lat)[:, None] * difference**2).sum() / np.cos(lat).sum() / difference.shape[1])


def wave(first, *others):
    base = np.load(RESULTS / f"{first}.npz")
    print("day", *others, "| spread of the references, CAM-FV at 2 and 1 degree")
    for day in range(1, len(base["ps"]) + 1):
        line = []
        for name in others:
            other = np.load(RESULTS / f"{name}.npz")
            if day <= len(other["ps"]):
                there = on_grid(other["ps"][day - 1], other["lat"], other["lon"], base["lat"], base["lon"])
                line.append(f"{rms(base['ps'][day - 1] - there, base['lat']):.3f} (lowest {there.min():.1f})")
        print(day, f"lowest {base['ps'][day - 1].min():.1f} |", *line, "|",
              *(table.get(day, "") for table in (SPREAD, CAM_FV_2, CAM_FV_1)))


def climate(*names):
    for name in names:
        data = np.load(RESULTS / f"{name}.npz")
        order = np.argsort(data["lat"])
        lat, means = np.degrees(data["lat"][order]), data["means"][:, :, order]
        u, T, heat, momentum, _ = means
        k, j = np.unravel_index(np.argmax(u), u.shape)
        south, north = [u[:, half].max() for half in (lat < 0, lat > 0)]
        print(f"{name}: jets {south:.1f} and {north:.1f} m/s, the larger at {lat[j]:.0f} degrees, level {k}; "
              f"lowest-layer westerlies {u[-1].max():.1f} at {lat[np.argmax(u[-1])]:.0f}, easterlies {u[-1].min():.1f}; "
              f"at the equator, highest layer {np.interp(0, lat, u[0]):.1f}; largest eddy fluxes: heat "
              f"{abs(heat).max():.1f} K m/s, momentum {abs(momentum).max():.1f} m2/s2")
    if len(names) == 2:
        # the first on the latitudes and the levels (mean pressure over p0, flat ground) of the second
        a, b = [np.load(RESULTS / f"{name}.npz") for name in names]
        eta_a, eta_b = [.5 * (e[1:] + e[:-1]) for e in (sum(cases.coordinate(d["means"].shape[1])) for d in (a, b))]
        order = np.argsort(a["lat"])
        rows = np.stack([np.interp(b["lat"], a["lat"][order], row[order]) for row in a["means"][0]])
        there = np.stack([np.interp(np.log(eta_b), np.log(eta_a), column) for column in rows.T], axis=1)
        gap, weight = there - b["means"][0], np.cos(b["lat"])[None] * np.gradient(eta_b)[:, None]
        print(f"u of {names[0]} less {names[1]}: rms by mass {np.sqrt((weight * gap**2).sum() / weight.sum()):.2f} m/s, "
              f"largest below 100 hPa {abs(gap[eta_b > .1]).max():.1f} m/s")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
