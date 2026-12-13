# B5 time order: departure-point Courant numbers and the polar cap (2026-12-13)

Run from the climt-fv checkout with NumPy (e.g. `conda run -n climt python -I <script>`).
The B5 set-up (grids, hills, winds, step counts with max |c_y| = 0.5, alternating
sweep order, no limiter) is imported from `tests/test_sphere_transport.py`.

## Scripts

- `departure.py` — B5 with three Courant-number variants: `face` (c = u_f·Δt·L/A, the
  library before this change), `rk2` (midpoint departure points), `exact` (RK4, 16
  sub-steps, on the same interpolated winds). Run `python departure.py sb def`.
- `diag.py strang` — the same with Strang splitting x(Δt/2) y(Δt) x(Δt/2) (steady winds).
- `track.py rk2|face 32 64 128` — solid body at α = π/2, normalised l2 error against the
  exact rotated hill every two steps.
- `l256.py def|sb L` — one run through the library's own Courant numbers.

`departure.py`'s `rk2` interpolates the meridional rate at σ_mid = σ_f − ½Δt·rate; the
library uses φ_mid = φ_f − ½Δt·v/a. Both are second order; the B5 orders differ in the
second decimal (2.21/1.26 against 2.24/1.24 at α = π/2 − 0.05).

## Results (normalised l2 orders, L = 32→64, 64→128)

| case | face | rk2 | exact | Strang + rk2 |
|---|---|---|---|---|
| solid body, α = 0 | 3.15, 2.29 | 3.15, 2.29 | 3.15, 2.29 | — |
| solid body, α = π/2 − 0.05 | 1.04, 0.97 | 2.21, 1.26 | 2.27, 1.22 | — |
| solid body, α = π/2 | 0.99, 0.99 | 1.63, 1.52 | 1.65, 1.51 | 1.64, 1.52 |
| deformational (non-divergent) | 1.01, 1.27 | 1.27, 2.32 | 1.27, 2.32 | — |

Strang with face-wind Courant numbers: 1.07, 1.01.

Library (midpoint) at L = 256: deformational l2 3.185e-3 (order 128→256: 3.22; 1633
steps); solid body α = π/2 l2 2.517e-3 (order 128→256: 1.50; 1673 steps).

## Error against time, solid body α = π/2 (`track.py`)

The hill starts on the equator and crosses the north pole at day 3 and the south
pole at day 9.

| day | rk2 L = 32 | 64 | 128 | order 64→128 |
|---|---|---|---|---|
| 1.0 | 2.18e-3 | 3.89e-4 | 9.36e-5 | 2.05 |
| 1.5 | 3.83e-3 | 1.06e-3 | 3.77e-4 | 1.49 |
| 3.0 | 3.51e-2 | 1.21e-2 | 4.29e-3 | 1.49 |
| 4.5 | 4.68e-2 | 1.65e-2 | 5.97e-3 | 1.47 |
| 8.0 | 4.92e-2 | 1.67e-2 | 6.02e-3 | 1.47 |
| 10.0 | 6.73e-2 | 2.20e-2 | 7.65e-3 | 1.52 |
| 12.0 | 6.70e-2 | 2.16e-2 | 7.54e-3 | 1.52 |

With face-wind Courant numbers the error grows at first order all the way
(order 64→128 between 0.97 and 1.15 at every day).

## Reading

1. Face-wind Courant numbers drop ½·u·(∂u/∂x)·Δt² from every departure point: first
   order in time wherever the wind varies along a sweep. This matches Santos, Mouallem
   & Peixoto (2025, J. Comput. Phys. 522, 113618, eq. 39) for FV3's 1-D scheme. FV3
   recovers second order for non-divergent winds through the Lin–Rood inner
   operators, which split sweeps do not have.
2. Midpoint departure points remove it: the deformational flow reaches 2.32, then 3.22.
3. Across the pole a second error remains. It is made during the polar crossings
   (days 1.5–4.5 and 8–10), converges at about 1.5 to L = 256, and is unchanged by exact
   trajectories or Strang splitting. Conjecture: in the j-th row from the pole,
   Δt·∂u/∂x ≈ c_y/j at every resolution (∂u/∂x ≈ u₀/(a cos φ)), so the x–y splitting
   error there does not shrink with refinement.
