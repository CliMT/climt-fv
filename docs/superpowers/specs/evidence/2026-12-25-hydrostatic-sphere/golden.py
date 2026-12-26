"""Writes the numbers that the library's tests compare with. Run it from this folder; the second needs climt:

    PYTHONPATH=../../../../.. python golden.py model        tests/golden/dycore_sphere.npz, the prototype's tendencies
    PYTHONPATH=../../../../.. python golden.py physics      tests/golden/simple_physics.npz, climt's SimplePhysics kernel
    PYTHONPATH=../../../../.. python golden.py reference    tests/reference/gfs_sphere.npz, the spectral core's runs
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[4] / "tests"

#: name: (number of waters, options of the configuration), for 5 levels, 8 rows and 10 columns
STATES = {"dry": (0, {}), "moist": (2, {}), "centred": (1, dict(upwind=0., scalar_scheme="centred2", limiter=None)),
          "limited": (1, dict(limiter="monotone"))}


def model():
    import hydrostatic as h
    from test_hydrostatic import PLANET, random_state

    out = {}
    for name, (water, options) in STATES.items():
        config, state, column = random_state(5, 8, 10, water=water, **options)
        room = tuple(w / 2e4 for w in state.water)
        rates, report = h.tendency(state, config, PLANET, column, room=room)
        for kind, fields in (("state", state), ("rate", rates)):
            out.update({f"{name}.{kind}.{field}": getattr(fields, field) for field in state._fields[:4]})
            out.update({f"{name}.{kind}.water{n}": w for n, w in enumerate(fields.water)})
        out.update({f"{name}.shares": column.shares, f"{name}.ground": column.ground, f"{name}.heat": report.heat})
    np.savez(TESTS / "golden/dycore_sphere.npz", **out)


def physics():
    from climt._components.simple_physics import kernel
    from test_cases import RJ, moist_columns

    import cases
    import simple_physics as sp

    k, p, p_i, T, q = moist_columns()
    u, v = 20 * k.standard_normal(T.shape), 20 * k.standard_normal(T.shape)
    n, planet = T.shape[1], sp.planet_of(cases.TEST_PLANET)
    values = (planet.g0, planet.cp_dry, planet.r_dry, planet.r_vap, RJ.latent, planet.radius, planet.omega, 1000.,
              RJ.p_mixed, RJ.p_decay, RJ.c_heat, RJ.c_drag_0, RJ.c_drag_1, RJ.c_drag_max, 273.16, 610.78)
    params = kernel.SimplePhysicsParams(*(np.full(n, x) for x in values))
    flags = kernel.SimplePhysicsFlags(True, True, True, True, False, False, True)
    one = np.zeros(n)
    new = kernel.simple_physics_kernel(*(c[::-1].copy() for c in (u, v, T, q, p, p_i)), p_i[-1].copy(), one, one, one,
                                       600., params, flags)
    out = {f"new.{name}": c[::-1] for name, c in zip(("T", "u", "v", "q"), new)}
    np.savez(TESTS / "golden/simple_physics.npz", u=u, v=v, T=T, q=q, p=p, p_i=p_i, dt=600., rain=new[4], **out)


def reference():
    wave, climate = [np.load(HERE / "results" / f"gfs_{name}.npz") for name in ("wave_256", "climate_96")]
    np.savez_compressed(TESTS / "reference/gfs_sphere.npz", wave_lat=wave["lat"], wave_lon=wave["lon"],
                        wave_days=np.arange(5, 11), wave_ps=wave["ps"][4:10].astype(np.float32),
                        climate_lat=climate["lat"], climate_u=climate["means"][0].astype(np.float32))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
