# A limiter that spares smooth peaks: design

Status: draft for Joy's approval. No library code is written.

## Why

Our `monotone` limiter sets the parabola of every cell at a maximum or minimum to a constant, so each step lowers a smooth
peak a little. That is the largest part of our error on smooth fields: at 1°, Courant number 1.2, the ℓ₂ error of the
Gaussian hills after one period is 0.0314 with the limiter and 0.0078 without. CAM-FV's published number is 0.0266.
Running without a limiter is no way out: values leave the initial range by about 15 % at sharp edges.

**Goal.** A new option that leaves smooth peaks alone and still limits at sharp edges.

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

**Recommended: C**, with `monotone` for tracers whose sum must be exact. It is the better limiter by a wide margin, and
its error in the sum is 17 times smaller than CAM-FV's. **B is the choice if exact sums or continuity matter more.**

These totals leave out the 2-D runs not done: 2°, 0.25° and 0.125°; CN 0.2 and 0.8 at 0.5°; CN 0.8 at 1°; the full
period at CN 0.2 and 0.75°; and the divergent flow at CN 1.2.

## Design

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
  `walls="extrapolate"` a straight line between walls is exact, but the bounds at the walls are lost: a tracer from 0 to
  1 that starts at 0 in the wall layer falls to −0.63 in the case tried, against −0.60 with `monotone` (`walls.py`).
- **Bénard.** `climt_fv/benard/config.py` has its own list of limiters and does not get the new one here. If it does
  later, the onset of convection must be checked (`tests/test_benard_walls.py`).

## What a user must know (goes in the docstring and HISTORY)

- Values can leave the initial range near sharp edges: up to 7 % of the range in the slotted cylinders.
- A tracer that starts at 0 or above can become slightly negative: −1.2 % of the total in the chemistry test. For a
  tracer that must not be negative, use `positive` or `monotone`.
- Sums of tracers are not exact. Use `monotone` where they must be.
- Not with `walls="extrapolate"` for a tracer that must stay in a range.

## Checks

1. In the library's tests: equal to a plain loop written from the three steps above; a smooth peak returned unchanged;
   edges of a − b q equal a − b (edges of q) to rounding on random rows; a single jump gives no edge outside the data;
   third-order convergence of a sine at its peak; NumPy and JAX agree; gradients finite on constant rows and jumps. It
   joins the limiters in `tests/test_walls.py`.
2. In the validation suite: a choice of limiter for a run, recorded with each result, `monotone` unless given. The full
   comparison is run once with the new limiter and reported beside the present one. Pass marks do not change, and
   failures stay red.
3. The long 3-D runs that are waiting (test 1-1 at 1°, test 1-2 at 1° and ½°) are run with both.

Joy then decides which of the two is "ours" against CAM-FV and what the examples use.

## Evidence and sources

- `evidence/2026-12-25-peak-limiter/`: the limiters tried, the scripts and what they printed.
- CAM's source, `src/dynamics/fv/tp_core.F90`, subroutines `lmppm` (A) and `huynh` (B), read on 25 December 2026.
- Sekora and Colella (2009), arXiv:0903.4200 (C). The journal version, Colella and Sekora (2008), and Huynh's own paper
  were not read.
