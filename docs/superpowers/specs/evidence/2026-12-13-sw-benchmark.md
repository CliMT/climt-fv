# Shallow-water JAX benchmark at the teaching configuration (Task 8)

Machine: Joy's MacBook Pro, Apple M3 Pro, 18 GB. jax 0.5.3, CPU backend
(`JAX_PLATFORMS=cpu`; jax-metal has no float64). Date 2026-12-14.
Command: `PYTHONPATH=$PWD conda run -n climt python scripts/sw_benchmark.py`
(default `SWParams()`: 100×100, 2000 km basin, H = 500 m, g′ = 0.02 m s⁻²).

Spin-up = one Rossby crossing L_x·f₀²/(β·g′·H) = 1157.4 days at
dt = max_stable_dt(p) = 3366.6 s, i.e. 29 704 steps. "compile" = first
`run` of 200 steps minus a second, warm one. Steps/s from a warm 2000-step run
(check_every = 200).

Output (two consecutive runs):

```
linear   : dt = 3366.6 s, compile ≈ 0.46 s, 2175 steps/s (0.460 ms/step); spin-up = 29704 steps → 13.7 s wall
nonlinear: dt = 3366.6 s, compile ≈ 0.42 s, 2820 steps/s (0.355 ms/step); spin-up = 29704 steps → 10.5 s wall
linear   : dt = 3366.6 s, compile ≈ 0.45 s, 2177 steps/s (0.459 ms/step); spin-up = 29704 steps → 13.6 s wall
nonlinear: dt = 3366.6 s, compile ≈ 0.41 s, 2804 steps/s (0.357 ms/step); spin-up = 29704 steps → 10.6 s wall
```

Note: the linear step is again ~30% slower than the nonlinear one (seen in
Task 3 too); not investigated. The parked run-loop items (snapshot/check
alignment, first-bad-step index, nsteps < check_every recompiles) cost nothing
visible here: one compile of ~0.4 s per (p, chunk length), and the 200-step
host checks are included in the steps/s above.

## Decision (Step 5)

Spin-up from rest after compilation takes 13.7 s (linear) and 10.6 s
(nonlinear) locally, below the 40 s bar for both, with compile ≈ 0.5 s
(bar 30 s). **The notebook runs gyres from rest; Task 9 (stored spun-up
states) is not required.** Even at 3× slower on Colab's free CPU the
linear spin-up is ~41 s, inside the 60 s per-experiment budget.
