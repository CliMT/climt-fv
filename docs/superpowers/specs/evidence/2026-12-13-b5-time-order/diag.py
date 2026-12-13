"""Where does the remaining rk2 error sit, and does Strang splitting change it?

Usage: python diag.py lat   -> error by latitude band, alpha = π/2, rk2
       python diag.py strang -> rk2 + Strang x(Δt/2) y(Δt) x(Δt/2), alpha = π/2
       python diag.py nsub N -> rk2 with N equal sub-steps of the trajectory
"""

import sys

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import departure as D  # noqa: E402

T = D.T

if __name__ == "__main__":
    mode = sys.argv[1]
    a = np.pi / 2
    if mode == "lat":
        for L in (32, 64, 128):
            grid = D.LatLonGrid.from_sampling("gl", L)
            u0 = 2 * np.pi * grid.radius / T.PERIOD
            nsteps = T._steps_for(grid, T.solid_body_winds(a, u0))
            lon, lat = T._coords(grid)
            q0 = T._gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
            for method in ("face", "rk2"):
                m, q = D.run(grid, q0, T.solid_body_winds(a, u0), nsteps, method, True)
                A = grid.cell_measure
                e2 = A * (q - q0) ** 2
                tot = np.sum(A * q0**2)
                band = np.abs(np.degrees(grid.lat))
                out = []
                for lo, hi in ((0, 45), (45, 70), (70, 80), (80, 85), (85, 90.1)):
                    sel = (band >= lo) & (band < hi)
                    out.append(np.sum(e2[sel]) / tot)
                print(f"L={L} {method}: l2={np.sqrt(np.sum(e2) / tot):.3e} "
                      f"err² share by |lat| band 0-45,45-70,70-80,80-85,85-90: "
                      f"{np.round(np.array(out) / (np.sum(e2) / tot), 3)}", flush=True)
    elif mode == "strang":
        for method in ("face", "rk2"):
            e = D.solid_body(a, method, splitting="strang")
            print(f"strang {method}: l2 {np.array2string(np.array(e), precision=3)} "
                  f"orders {np.round(D.orders(e), 2)}", flush=True)
