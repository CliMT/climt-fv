"""Writes tests/golden/sphere.npz: random states and the tendencies that the prototype
../2026-12-23-sphere-gate/sphere.py gives them, for tests/test_sphere_operators.py. Run it from this folder:

    PYTHONPATH=../../../../.. python golden.py
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-23-sphere-gate"))

import numpy as np  # noqa: E402
import sphere  # noqa: E402

RADIUS, OMEGA, G = 6.4e6, 7.3e-5, 9.8

if __name__ == "__main__":
    out = {"planet": np.array([RADIUS, OMEGA, G])}
    for rows, columns in ((10, 20), (9, 15)):
        random = np.random.default_rng(rows)
        h = 3000 * (1 + .1 * random.standard_normal((rows, columns)))
        ground = 500 * random.random((rows, columns))
        u = 30 * random.standard_normal((rows, columns))
        v = 30 * random.standard_normal((rows - 1, columns))
        name = f"{rows}x{columns}"
        out.update({f"{name}.h": h, f"{name}.ground": ground, f"{name}.u": u, f"{name}.v": v})
        for upwind in (0., 1.):
            model = sphere.Sphere(rows, RADIUS, OMEGA, G, "am", "twice", upwind=upwind, across="wind", b=ground,
                                  nlon=columns)
            rates = model.tendency(model.pack(h, u, v))
            for field, rate, per in zip(("h", "angular_momentum", "v"), rates, (model.area, model.area, 1.)):
                out[f"{name}.upwind{upwind:.0f}.{field}"] = np.asarray(rate / per)
    np.savez(HERE.parents[4] / "tests/golden/sphere.npz", **out)
