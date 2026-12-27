"""The baroclinic wave, and Held and Suarez's climate, in climt's spectral GFS core, for comparison. Needs climt with
``gfs_dynamical_core`` on the path; same levels, constants and initial state as ``cases.py``.

    python gfs_reference.py wave 256 10 600       longitudes, days, step in s: surface pressure of every day
    python gfs_reference.py climate 96 400 1200   means over the second half
"""

import os
import sys
from datetime import timedelta
from pathlib import Path

import climt
import numpy as np
from climt._core.initialization import HybridSigmaPressureDiagnosticComponent
from gfs_dynamical_core import GFSDynamicalCore
from sympl import set_constant

import cases

RESULTS = Path(os.environ.get("HYDROSTATIC_RESULTS", Path(__file__).parent / "results"))
P = cases.TEST_PLANET
for name, value, units in (("gravitational_acceleration", P.g0, "m s^-2"), ("planetary_radius", P.radius, "m"),
                           ("planetary_rotation_rate", P.omega, "s^-1"), ("reference_air_pressure", 1e5, "Pa"),
                           ("gas_constant_of_dry_air", P.r_dry, "J/kg/degK"),
                           ("heat_capacity_of_dry_air_at_constant_pressure", P.cp_dry, "J/kg/degK")):
    set_constant(name, value, units)


def start(nlon, **options):
    """(core, state) at rest on CAM's 26 levels over flat ground."""
    grid = climt.get_grid(nx=nlon, ny=nlon // 2, nz=26)
    a, b = cases.coordinate(26)
    prefix = "atmosphere_hybrid_sigma_pressure_{}_coordinate_on_interface_levels"
    # climt: p = a + b (ps - p_top), a in Pa, level 0 at the ground
    for name, c in (("a", (a + b * a[0]) * 1e5), ("b", b)):
        grid[prefix.format(name)].values[:] = c[::-1].reshape((-1,) + (1,) * (grid[prefix.format(name)].ndim - 1))
    core = GFSDynamicalCore(moist=False, topography_filter_factor=None, **options)
    state = climt.get_default_state([core], grid_state=grid)
    state["surface_air_pressure"].values[:] = 1e5
    state.update(HybridSigmaPressureDiagnosticComponent()(state))      # the core's pressure in the layers
    return core, state


def wave(nlon, days, dt):
    core, state = start(int(nlon))
    lat, lon = np.radians(state["latitude"].values), np.radians(state["longitude"].values)
    eta = state["air_pressure"].values / 1e5
    state["eastward_wind"].values[:] = cases._jw_wind(lon[None], lat[None], eta, P, 1.)
    state["air_temperature"].values[:] = cases._jw_temperature(lat[None], eta, P)
    shape_wave, spin = cases._jw_shapes(lat)
    low = 35. * np.cos((1 - .252) * np.pi / 2)**1.5
    state["surface_geopotential"].values[:] = low * (shape_wave * low + spin * P.radius * P.omega)
    dt, kept = float(dt), []
    for day in range(1, int(days) + 1):
        for _ in range(int(round(86400 / dt))):
            _, new = core(state, timedelta(seconds=dt))
            state.update(new)
        p = state["surface_air_pressure"].values / 100
        kept.append(p.copy())
        print(f"GFS {nlon} day {day}: ps {p.min():.2f} to {p.max():.2f} hPa", flush=True)
        np.savez(RESULTS / f"gfs_wave_{nlon}.npz", lat=lat[:, 0], lon=lon[0], ps=np.array(kept))


def climate(nlon, days, dt):
    core, state = start(int(nlon), tendency_component_list=[climt.HeldSuarez()])
    noise = np.random.default_rng(0).standard_normal(state["air_temperature"].shape)
    state["air_temperature"].values[:] = 280. + .1 * noise
    dt, total, count = float(dt), 0., 0
    lat, days = np.radians(state["latitude"].values[:, 0]), int(days)
    for day in range(1, days + 1):
        for _ in range(int(round(86400 / dt))):
            _, new = core(state, timedelta(seconds=dt))
            state.update(new)
        u, v, T = [state[n].values[::-1] for n in ("eastward_wind", "northward_wind", "air_temperature")]
        if day > days // 2:
            def zonal(q):
                return q.mean(-1)
            total = total + np.stack([zonal(u), zonal(T), zonal(v * T) - zonal(v) * zonal(T),
                                      zonal(u * v) - zonal(u) * zonal(v), zonal(T * T) - zonal(T)**2])
            count += 1
        if day % 50 == 0:
            print(f"GFS {nlon} day {day}: u {u.min():.1f} to {u.max():.1f} m/s", flush=True)
    np.savez(RESULTS / f"gfs_climate_{nlon}.npz", lat=lat, means=total / count)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
