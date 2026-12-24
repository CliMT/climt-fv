# Shallow-water JAX benchmark at the teaching configuration (Task 8)

Machine: Joy's MacBook Pro, Apple M3 Pro, 18 GB. jax 0.5.3, CPU backend
(the script sets `JAX_PLATFORMS=cpu`; jax-metal has no float64). Date 2026-12-14.
Command: `PYTHONPATH=$PWD conda run -n climt python scripts/sw_benchmark.py --full`
(default `SWParams()`: 100×100, 2000 km basin, H = 500 m, g′ = 0.02 m s⁻²).

Spin-up = one Rossby crossing L_x·f₀²/(β·g′·H) = 1157.4 days at
dt = max_stable_dt(p) = 3366.6 s, i.e. 29 704 steps. "compile" = first
`run` of 200 steps minus a second, warm one. Steps/s from a warm 2000-step
run (check_every = 200), and "extrapolated" = steps / (steps/s). "measured" =
one full 29 704-step `run` from rest after compilation, timed with the h > 0
guard checked every 200 steps.

Output, verbatim:

```
jax 0.5.3, backend cpu
linear   : dt = 3366.6 s, compile ≈ 0.53 s, 2019 steps/s (0.495 ms/step); spin-up = 1 Rossby crossing = 1157.4 d = 29704 steps → 14.7 s wall (extrapolated)
           measured full spin-up: 15.7 s wall, guard did not trip
nonlinear: dt = 3366.6 s, compile ≈ 0.45 s, 2684 steps/s (0.373 ms/step); spin-up = 1 Rossby crossing = 1157.4 d = 29704 steps → 11.1 s wall (extrapolated)
           measured full spin-up: 12.7 s wall, guard did not trip
```

Note: the linear step is again about 30% slower than the nonlinear one (as in
Task 3); not investigated. The parked run-loop items (snapshot/check alignment,
first-bad-step index, nsteps < check_every recompiles) cost nothing visible
here: one compile of about 0.5 s per (p, chunk length), and the measured runs
include the host checks.

## Decision (Step 5)

Measured spin-up from rest after compilation: 15.7 s (linear) and 12.7 s
(nonlinear), both under the 40 s bar. Neither run tripped the guard.
Compilation takes about 0.5 s (bar 30 s). **The notebook runs gyres from
rest; Task 9 (stored spun-up states) is not required.**
