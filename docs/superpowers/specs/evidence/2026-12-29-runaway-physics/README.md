# Trials for the runaway physics

Throwaway code; the design [`../../2026-12-29-runaway-physics-design.md`](../../2026-12-29-runaway-physics-design.md) says what each trial showed. Run each file in this folder.

| File | What it does | Output |
|---|---|---|
| `emission.py` | OLR of a saturated column against the ground's temperature, NumPy | `results/emission.txt` |
| `threshold.py` | the threshold and its sensitivities from one gradient, JAX. `N=480 W=4` gave `threshold.txt`; `threshold_sharp_tropopause.txt` is an earlier version with a kink at the tropopause (240 levels) | `results/threshold.txt` |
| `gradients.py` | those gradients against changes of 1 and 10 %, with `N` and `W` as above | `results/gradients.txt` |
| `column.py`, `checks.py` | a column with changing mass, its budgets and steady states, with deep plumes from the lowest layer | `results/checks.txt` |
| `column_swaps.py` | the same column with swaps between any two layers: rejected, it does not settle | none kept |

`simple_column/` is the trial for the build plan of the simple column: `moist.py`, `grey.py` and `model.py` stood in a copy of the library as `climt_fv/dycore/moist.py`, `climt_fv/grey.py` and `climt_fv/column/model.py`, and the `try*.py` files gave the numbers that the plan quotes.

The runs with the other rejected forms of convection were not kept; the design quotes their results.
