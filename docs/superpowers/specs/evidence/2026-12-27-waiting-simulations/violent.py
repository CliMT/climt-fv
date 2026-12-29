"""Issue 42: is the energy error of the violent start, with nearly pure vapour, sound?

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/violent.py T_GROUND "DT N OFF [TAU]" ...

From the root of the repository. The start of tests/test_benard_box_gates.py, test_nearly_pure_vapour, for 600 s with steps of DT s and N acoustic
sub-steps (0: the explicit step) of off-centring OFF; TAU is
the condensation time (20 s). Prints the energy that the budget does not account for, W/m2."""
import sys
from dataclasses import replace
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from climt_fv.benard import box, cases

START = dict(cells=(12, 12, 12), width=8e3, lapse=9e-3, humidity=.9, exchange=.05, tau_rad=40 * 86400., slab_heat=1e6, slab_water=100.)
t_ground = float(sys.argv[1])
base, params, column, state = cases.compressible_box("full", entropy=False, e_ref=3e4, t_ground=t_ground, **START)
state = jax.tree.map(jnp.asarray, state)
for choice in sys.argv[2:]:
    dt, n, off, tau = ([float(x) for x in choice.split()] + [20.])[:4]
    params = params._replace(tau=tau)
    config = replace(base, dycore=replace(base.dycore, n_acoustic=int(n) or None, off_centring=off))
    try:
        after = box.run(state, config, params, column, dt, round(600 / dt)).state
    except (FloatingPointError, ValueError) as error:
        print(f"ground {t_ground:.0f} K, step {dt} s, {int(n)} sub-steps, off-centring {off}, condensation time {tau:g} s: {str(error)[:150]}", flush=True)
        continue
    gap = box.budget(state, after, config, params, column, 600.)
    print(f"ground {t_ground:.0f} K, step {dt} s, {int(n)} sub-steps, off-centring {off}, condensation time {tau:g} s: energy gap {float(gap['energy']):+.3f} W/m2, "
          f"largest vapour {float((after.air.water[0] / after.air.mass).max()):.2f}, w {float(jnp.abs(after.air.w).max()):.1f} m/s", flush=True)
