"""Does the grid do the mixing? A warm bubble that makes a cloud, at several spacings, with two schemes, in moist and drier surroundings.

A tracer is 1 in the air of the bubble at the start and 0 outside. Its share of mixed air is 1 - sum(m c^2)/sum(m c): 0 as long as no
cell holds both, and near 1 when the bubble is thinned out. If it changes more from one spacing to the next than from moist to drier air,
the data would teach the grid (design, "Before any training data").

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-26-cloud-water/mixing.py SPACING SCHEME HUMIDITY

in m, one of climt_fv's schemes, and the relative humidity around the bubble. Run from the root of the repository."""

import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from climt_fv.benard import box  # noqa: E402
from climt_fv.benard.cases import _balanced_air, _pressure  # noqa: E402
from climt_fv.benard.physics import BoxParams, saturation_pressure, slab_at  # noqa: E402
from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt  # noqa: E402
from tests.cloud_physics import WITHOUT_RAIN, CloudParams  # noqa: E402

spacing, scheme, around = float(sys.argv[1]), sys.argv[2], float(sys.argv[3])
planet, depth, width, minutes = Planet.earth(), 8e3, 8e3, 10
nz, nx = round(depth / spacing), round(width / spacing)
params = BoxParams(planet, e_ref=3533., exchange=0., tau=np.inf, t_rad=0., tau_rad=np.inf, slab_heat=1., t_ground=299.,
                   cloud=CloudParams(planet, 3533.))
grid = DycoreConfig((nz, 1, nx), spacing, scalar_scheme=scheme, momentum_scheme=scheme, limiter=(None, "monotone"),
                    tracer_limiter="monotone", n_acoustic=4)
config = box.BoxConfig(grid, kind="cloudy", surface="fixed", cloud=WITHOUT_RAIN)


def profile(z):
    return 299. - 7.5e-3 * z


z = np.linspace(depth, 0., nz + 1)
fine = np.linspace(0., depth, 4001)
p = np.interp(z, fine, _pressure(fine, profile(fine), around * saturation_pressure(profile(fine), "cloudy", params), planet))
middle = .5 * (z[1:] + z[:-1])
x = (np.arange(nx) + .5 - .5 * nx) * spacing
r = np.hypot(x[None], middle[:, None] - 2000.)[:, None] / 1500.
T = profile(middle)[:, None, None] + 2. * np.cos(.5 * np.pi * np.minimum(r, 1.))**2
humidity = np.where(r < 1, 1., around)
air, column = _balanced_air(p, T, humidity * saturation_pressure(T, "cloudy", params), config, planet)
air = air._replace(tracers=(air.mass * (r < 1))[None])
still = np.zeros((1, nx))
start = box.BoxState(air, slab_at(still + 299., still, "cloudy", params), box.zero_ledger(config))
dt = .6 * float(max_stable_dt(air, grid, planet, column=column))
steps = int(np.ceil(60 / dt))
state = jax.tree_util.tree_map(jax.numpy.asarray, start)
for minute in range(minutes + 1):
    if minute:
        state = box.run(state, config, params, column, 60. / steps, steps).state
    air = state.air
    c = air.tracers[0] / air.mass
    mixed = 1 - float((air.mass * c**2).sum() / (air.mass * c).sum())
    if minute % 2 == 0:
        cloud = air.water[1].sum(axis=0).mean()
        gap = 0. if not minute else box.budget(start, state, config, params, column, 60. * minute)["energy"]
        print(f"{spacing:.0f} m {scheme} humidity {around:.2f}, minute {minute:2}: mixed share {mixed:.3f}, cloud {cloud:.3f} kg/m2, "
              f"largest w {float(air.w.max()):5.1f} m/s, energy budget {gap:+.2f} W/m2", flush=True)
