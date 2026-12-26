# A limiter for each tracer, and one that spares smooth peaks: design

Status: approved by Joy on 25 December 2026, with the study of `upwind5` in the dycore as step 4.

## Why

Our `monotone` limiter sets the parabola of every cell at a maximum or minimum to a constant, so each step lowers a smooth
peak a little. That is the largest part of our error on smooth fields: at 1°, Courant number 1.2, the ℓ₂ error of the
Gaussian hills after one period is 0.0314 with the limiter and 0.0078 without. CAM-FV's published number is 0.0266.
Running without a limiter is no way out: values leave the initial range by about 15 % at sharp edges.

**Goal.** A new option that leaves smooth peaks alone and still limits at sharp edges, and a limiter chosen for each tracer,
because tracers need different things (Joy, 25 December 2026):

| tracer | what matters most | limiter |
| --- | --- | --- |
| families in chemistry | exact sums, no negatives | `monotone` |
| vapour and cloud water | no negatives or false extremes, exact sums | `monotone` |
| single long-lived tracers: ozone, dust, a passive tracer like PV | peaks and filaments | the new one |
| PV in the dynamics | sharp gradients | none acts on PV; see "Sharper gradients" |

One limiter cannot serve all. The mass of each tracer is exact with any of them; what differs is the sum at each point. A
rule that treats a tracer and any linear function of it alike cannot know where 0 is, so to exclude negatives it must
exclude every new minimum and maximum, and that flattens peaks.

**Not goals.** Replacing `monotone`; changing any default; a limiter that never leaves the initial range (that is
`monotone`); a guarantee that values stay at or above 0 (that is `positive`).

## Approaches

All were run in place of `monotone` in the validation suite, outside the library
(`evidence/2026-12-25-peak-limiter/`). "Sum" is the error of X + 2 X₂ in the chemistry test on day 12. It is 0 if a
limiter treats a tracer and any linear function of it alike.

| | `monotone` (now) | A. CAM-FV's monotone rule | B. Huynh's constraint | C. Colella and Sekora | CAM-FV |
| --- | --- | --- | --- | --- | --- |
| CAM-FV numbers passed, of 69 (7 runs) | 32 | 39 | 42 | 50 | |
| the same, of 92 (9 runs) | 48 | not run | 51 | 67 | |
| Gaussian hills, 1°, CN 1.2, ℓ₂ | 0.0314 | 0.0289 | 0.0078 | 0.0081 | 0.0266 |
| Slotted cylinders, 0.75°, CN 1.2, overshoot / undershoot | none | none | 7.6 / 7.9 % | 5.6 / 6.2 % | 8.1 / 5.6 % |
| the same, CN 0.2 | none | not run | 5.4 / 11.6 % | 3.9 / 4.4 % | none |
| Overturning test 1-2, 2°, ℓ₂ | 0.266 | 0.256 | 0.184 | 0.228 | 0.205 |
| Sum, ℓ₂ | 1.6e-13 | 1.2e-4 | 2.7e-13 | 8.0e-5 | 1.39e-3 |
| Edge values continuous in the data | yes | yes | yes | no | |

- **A** is CAM-FV's default (`tp_core.F90`, `iord = jord = 4`). It still flattens peaks, so it closes only part of the
  gap, and it loses the sum. I do not know why it loses it.
- **B** bounds each edge by a straight line and by a parabola continued from the upwind side, with minima and maxima
  only. It keeps the sum, but it is weak at sharp edges, above all with small steps, and passes hardly more numbers than
  `monotone`. The edge that faces away from a jump escapes it. Bounding that edge from the other side as well
  (`huynh_both`) ruins smooth peaks: the error of a cosine bell in one dimension goes from 0.0045 to 0.032.
- **C** compares second differences around each peak and cuts the parabola where they disagree. It has the best scores,
  and in one dimension neither a block nor a cosine bell leaves its range. The price: an edge can jump when the data
  change by a rounding error, so sums are kept to about 1e-4 and not to rounding, and derivatives with JAX are those on
  one side of a jump. The jumps may be why the sum is lost, but A loses it without any.

**Recommended: C for single tracers, `monotone` for the others.** C is the better limiter by a wide margin where the sum
does not matter. B is left out: its sums are exact, but it makes chemical species negative (−1.6 % of the total), so none
of the uses above needs it.

These totals leave out the 2-D runs not done: 2°, 0.25° and 0.125°; CN 0.2 and 0.8 at 0.5°; CN 0.8 at 1°; the full
period at CN 0.2 and 0.75°; and the divergent flow at CN 1.2.

## Design

### A limiter for each tracer

Every function of `transport` that takes `limiter` also takes a tuple with one name for each tracer, in the order of the
leading axis of `q`: `limiter=("monotone", "monotone", "colella_sekora")`. One name still serves all.

- The edges are limited in groups with the same name and put back in order. The flux of air is computed once.
- A tuple needs a `q` with exactly one axis more than the air mass, and as many names as tracers; otherwise `ValueError`.
  It is static under JAX.
- The docstring says that tracers whose sum matters must share `monotone` or `None`. The code cannot check this.
- The dycore's `limiter` acts on entropy and water. It also takes a pair, (entropy, water); one name serves both, as now.
  Entropy shapes PV and water must not become negative, so they need not be the same. Its default, no limiter for either,
  does not change.

### The new limiter

`limiter="colella_sekora"`, a fourth value beside `None`, `"monotone"` and `"positive"`, accepted wherever
`apply_limiter` is used. It follows arXiv:0903.4200, with D_i = q_{i−1} − 2 q_i + q_{i+1}:

1. **Faces.** A face value that lies between its two neighbours is kept. Otherwise its curvature, three times the
   neighbours' sum less twice the face value, is cut to the smallest of itself and 1.25 times the D of the two cells,
   or to 0 where their signs differ (eqs. 56 to 62).
2. **Cells at an extremum** (of the parabola or of the means). Both edges are drawn towards the mean by one factor: the
   smallest of the parabola's own second difference and 1.25 times D_{i−1}, D_i and D_{i+1}, over the first of them, or 0
   where their signs differ (eqs. 69 to 75).
3. **Other cells.** The overshoot rule that `monotone` has (eq. 27, not the paper's longer eqs. 76 to 88).

At a smooth peak the second differences agree, so nothing is cut. Beside a jump they differ in sign or one is near 0.

- **Code.** One function `colella_sekora(q, qL, qR, *, axis=-1)` in `climt_fv/limiters.py`, with 1.25 a named constant,
  and one branch in `apply_limiter`. It needs two cells on each side; `HALO` is 3. The air mass keeps `positive`.
- **Walls.** With the default `walls="lower_order"` the end cell loses an order, as with `monotone`. With
  `walls="extrapolate"`, and next to the lid and the ground of the dycore, a straight line between walls is exact, but
  the bounds are lost: a tracer from 0 to 1 that starts at 0 in the wall layer falls to −0.63 in the case tried, against
  −0.60 with `monotone` (`walls.py`).
- **Bénard.** `climt_fv/benard/config.py` has its own list of limiters and does not get the new one here. If it does
  later, the onset of convection must be checked (`tests/test_benard_walls.py`).

## What a user must know (goes in the docstring and HISTORY)

- Values can leave the initial range near sharp edges: up to 7 % of the range in the slotted cylinders.
- A tracer that starts at 0 or above can become slightly negative: −1.2 % of the total in the chemistry test. For a
  tracer that must not be negative, use `positive` or `monotone`.
- Sums of tracers are not exact. Use `monotone` where they must be.
- Not with `walls="extrapolate"` for a tracer that must stay in a range.

## Sharper gradients

A limiter does not set how sharp a front is; the edge values do. One dimension, 120 cells, once around at Courant number
0.2 (`orders.py`; values without a limiter / with the new one):

| | edges | steepest step of a front of height 1 | peak of a filament 8 cells wide | amplitude left of a wave of 8 cells |
| --- | --- | --- | --- | --- |
| sweeps, as in the CAM-FV comparison | `centred4` (now) | 0.25 / 0.24 | 0.78 / 0.74 | 0.64 / 0.39 |
| | `upwind5` | 0.25 / 0.27 | 0.80 / 0.75 | 0.57 / 0.44 |
| | `centred6` | 0.29 / 0.29 | 0.86 / 0.81 | 0.77 / 0.61 |
| method of lines, as in the dycore | `upwind3` (default) | 0.16 / 0.17 | 0.58 / 0.55 | 0.03 / 0.02 |
| | `upwind5` | 0.27 / 0.25 | 0.83 / 0.74 | 0.66 / 0.47 |

No new scheme is needed now. All of these are in the library, but neither the comparison nor the dycore's default uses
fifth order. In the sweeps a fifth-order edge gains little, because the parabola in the cell stays; `centred6` gains more.
In the dycore the step from `upwind3` to `upwind5` is large, and momentum is what carries PV there. That change of a
default is not part of this design. It needs its own runs, since `upwind5` damps less: in the hydrostatic rainy case of
`docs/benard_hierarchy.md` it put in 0.6 % of the energy, and the growth of noise in air at rest is not cured.

## Checks

1. In the library's tests, for the new limiter: equal to a plain loop written from the three steps above; a smooth peak
   returned unchanged; edges of a − b q equal a − b (edges of q) to rounding on random rows; a single jump gives no edge
   outside the data; third-order convergence of a sine at its peak; NumPy and JAX agree; gradients finite on constant
   rows and jumps. It joins the limiters in `tests/test_walls.py`.
2. For the choice by tracer: a tuple gives each tracer bit for bit what it gets alone with its own limiter, in one, two
   and three dimensions; one name repeated equals the single name; wrong lengths are refused; `jit` and `grad` work.
3. In the chemistry test, a third, single tracer with the new limiter leaves X and X₂ with `monotone` bit for bit as
   they were.
4. In the validation suite: a choice of limiter and edges for a run, recorded with each result; `monotone` and
   `centred4` unless given. The full comparison is run once with the new limiter, for all tests, and up to 0.75° once
   more with `centred6` edges. Each setting is reported whole: no picking of the best limiter for each test. Pass marks
   do not change, and failures stay red.
5. In the dycore: the cases of `docs/vertical_slice.md` with (`colella_sekora`, `monotone`) beside (`monotone`,
   `monotone`), reported to Joy.
6. The long 3-D runs that are waiting (test 1-1 at 1°, test 1-2 at 1° and ½°) are run with both limiters.

The long runs of 4 to 6 start only when Joy says that the machine is free. Joy then decides what is "ours" against CAM-FV
and what the examples use.

## Order of work

1. The new limiter and the choice by tracer in `climt_fv`, with checks 1 to 3. One pull request.
2. The dycore's pair, agreed with the session that works on the dycore. One pull request.
3. The runs of checks 4 to 6.
4. A study of `upwind5` as the dycore's default, which Joy decides from its numbers.

## Evidence and sources

- `evidence/2026-12-25-peak-limiter/`: the limiters tried, the scripts and what they printed.
- CAM's source, `src/dynamics/fv/tp_core.F90`, subroutines `lmppm` (A) and `huynh` (B), read on 25 December 2026.
- Sekora and Colella (2009), arXiv:0903.4200 (C). The journal version, Colella and Sekora (2008), and Huynh's own paper
  were not read.
