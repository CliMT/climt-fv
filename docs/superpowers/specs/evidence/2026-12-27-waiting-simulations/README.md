# The waiting simulations of issue 133

Each script says at its top how to run it, from the root of the repository. "Before 0.4.0" is main at b4ca9d9, without tracers in shallow water and with acoustic sub-steps that push the winds once. Since then the shallow water scripts carry the tracers' field; `strong.py 36 2 1 .5 h` gives the same lines as before.

| results | script | issue | code |
|---|---|---|---|
| `36-*`, `72-*`, `144-*`: ROWS-SEED, `-u` the share of upwinding (1 if not named) | `strong.py ROWS SEED UPWIND DAYS none` | 33 | before 0.4.0 |
| `h-36-*` | `strong.py 36 SEED 1 DAYS h`, the depth filtered | 33 | before 0.4.0 |
| `pole-filters/FILTER-ROWS-SEED` | `strong.py ROWS SEED UPWIND 10 FILTER` (144 rows: 2 days), with a filter of `pole_filters.py` | 33 | 0.4.0 |
| `pole-filters/accuracy.txt` | `pole_accuracy.py FILTER ROWS` | 33 | 0.4.0 |
| `last-*` | `last_hours.py ROWS 2 1` | 33 | before 0.4.0 |
| `row.txt` | `pole_row.py` | 33 | before 0.4.0 |
| `mixing-SPACING-SCHEME-HUMIDITY` | `mixing.py` in `../2026-12-26-cloud-water/` | 128 | the cloud water branch, now in main |
| `drift-LAPSE-E_REF-TAU` | `drift.py` | 21 | before 0.4.0 |
| `violent-*` | `violent.py` | 42 | before 0.4.0 |
| `limit-winds`, `limit-schemes` | `step_limit.py` | 46 | before 0.4.0 |
| `limit-shear1` to `4` | `shear.py` | 46 | before 0.4.0 |
| `limit-res-*` | `resonance.py` | 46, 136 | before 0.4.0 |
| `upwinding-climates.txt` | `upwind_climate.py ROWS UPWIND DAYS OUT.npz TAU` | 34 | before 0.4.0 |
| `schemes-and-limiters.jsonl` | `scripts/experiments/dycore_schemes.py` | 39 | before 0.4.0, explicit steps |
| `heat-flux.jsonl` | `scripts/experiments/benard_stress_test.py --rung boussinesq-dry --cells CELLS --scheme SCHEME [--extrapolate b winds]` | 65 | 1a66d9c for 64 levels and the last on 48: 0.4.0 with snapshots one at a time, which changes no number |
| `wave-64.txt`, `wave-180.txt`, `wave-scores.txt` | `wave.py ROWS FOLDER`, then `wave_score.py FOLDER ROWS ...` | 23 | 0.4.0 with the limiter and the polar filter of 28 December (0a07477) |
| `pole-noise.txt` | `pole_noise.py STATE.npz ...`, on 12 states of days 130 to 240 of the climate of issue 25, which are not here | 25 | 4c9ecb0 |
| not here yet | `camfv.py PART FOLDER` | 37, 38 | 0a07477 |
| `cyclone-360.jsonl`, `cyclone-360-scores.txt`, `cyclone-360.png`, `cyclone-360-inflow.txt` | `cyclone.py 360 FOLDER`, then `cyclone_score.py FOLDER OUT` and `cyclone_figure.py OUT`; `cyclone_inflow.py` | 24 | 0a07477 |

The files of the same names in `results/symmetric/` are reruns with 0.4.0, whose sub-steps push the winds half before and half after. Sections 3 and 5 of `docs/acoustic_substeps.md` have their numbers.
