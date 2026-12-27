# The waiting simulations of issue 133

Each script says at its top how to run it, from the root of the repository. "Before 0.4.0" is main at b4ca9d9, without tracers in shallow water and with acoustic sub-steps that push the winds once. Since then the shallow water scripts carry the tracers' field; `strong.py 36 2 1 .5 h` gives the same lines as before.

| results | script | issue | code |
|---|---|---|---|
| `36-*`, `72-*`, `144-*`: ROWS-SEED, `-u` the share of upwinding (1 if not named) | `strong.py ROWS SEED UPWIND DAYS none` | 33 | before 0.4.0 |
| `h-36-*` | `strong.py 36 SEED 1 DAYS h`, the depth filtered | 33 | before 0.4.0 |
| `last-*` | `last_hours.py ROWS 2 1` | 33 | before 0.4.0 |
| `row.txt` | `pole_row.py` | 33 | before 0.4.0 |
| `mixing-SPACING-SCHEME-HUMIDITY` | `mixing.py` in `../2026-12-26-cloud-water/` | 128 | the cloud water branch, now in main |
| `drift-LAPSE-E_REF-TAU` | `drift.py` | 21 | before 0.4.0 |
| `violent-*` | `violent.py` | 42 | see the page |
| `limit-winds`, `limit-schemes` | `step_limit.py` | 46 | see the page |
| `limit-shear1` to `4` | `shear.py` | 46 | before 0.4.0 |
| `limit-res-*` | `resonance.py` | 46, 136 | see the page |
| `upwinding-climates.txt` | `upwind_climate.py ROWS UPWIND DAYS OUT.npz TAU` | 34 | before 0.4.0 |
| `schemes-and-limiters.jsonl` | `scripts/experiments/dycore_schemes.py` | 39 | before 0.4.0, explicit steps |

"The page" is `docs/acoustic_substeps.md`, sections 3 and 5.
