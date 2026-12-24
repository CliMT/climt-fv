"""Benchmark the JAX shallow-water run at the teaching configuration.

For the default SWParams() (linear and nonlinear) prints the compile time of
the first ``run`` call, steps per second after compilation, the steps for
spin-up from rest (one Rossby crossing L_x·f₀²/(β·g′·H) at max_stable_dt)
and the implied wall time.

    PYTHONPATH=$PWD python scripts/sw_benchmark.py [--full]

``--full`` also runs and times one full spin-up from rest per mode (after
compilation), so the h > 0 guard is exercised and the wall time is measured.
"""

import math
import os
import sys
import time

# CPU, as on Colab free tier (and jax-metal has no float64).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from climt_fv.shallow_water import SWParams, max_stable_dt, rest_state, run  # noqa: E402


def bench(p, nbench=2000, full=False):
    dt = max_stable_dt(p)
    t_cross = p.Lx * p.f0**2 / (p.beta * p.gprime * p.H)
    nspin = math.ceil(t_cross / dt)
    s0 = rest_state(p, jax.numpy)

    t0 = time.perf_counter()
    jax.block_until_ready(run(s0, p, dt, 200).state)  # compile + 200 steps
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    jax.block_until_ready(run(s0, p, dt, 200).state)
    warm200 = time.perf_counter() - t0
    t0 = time.perf_counter()
    jax.block_until_ready(run(s0, p, dt, nbench).state)
    rate = nbench / (time.perf_counter() - t0)
    measured = None
    if full:
        t0 = time.perf_counter()
        jax.block_until_ready(run(s0, p, dt, nspin).state)
        measured = time.perf_counter() - t0
    return dict(measured=measured, dt=dt, t_cross_days=t_cross / 86400, nspin=nspin,
                compile=first - warm200, rate=rate, spin_wall=nspin / rate)


def main():
    print(f"jax {jax.__version__}, backend {jax.default_backend()}")
    for nonlinear in (False, True):
        p = SWParams(nonlinear=nonlinear)
        r = bench(p, full="--full" in sys.argv)
        print(f"{'nonlinear' if nonlinear else 'linear':9s}: dt = {r['dt']:.1f} s, "
              f"compile ≈ {r['compile']:.2f} s, {r['rate']:.0f} steps/s "
              f"({1e3 / r['rate']:.3f} ms/step); spin-up = 1 Rossby crossing "
              f"= {r['t_cross_days']:.1f} d = {r['nspin']} steps → {r['spin_wall']:.1f} s wall (extrapolated)")
        if r["measured"] is not None:
            print(f"{'':9s}  measured full spin-up: {r['measured']:.1f} s wall, guard did not trip")


if __name__ == "__main__":
    main()
