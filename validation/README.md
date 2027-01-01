# Comparison with CAM-FV

The transport scheme against CAM-FV's published numbers for the 2-D tests of Lauritzen et al. (2014,
[GMD 7, 105](https://doi.org/10.5194/gmd-7-105-2014)), the 3-D tests 1-1 and 1-2 of DCMIP 2012 (Kent et al. 2014, Q. J. R. Meteorol.
Soc. 140, 1279) and the terminator chemistry test of Lauritzen et al. (2015,
[GMD 8, 1299](https://doi.org/10.5194/gmd-8-1299-2015)). The design is in
[`docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md`](../docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md).

```bash
pip install -e ".[test,validation]"
pytest -m validation_quick     # each test at its coarsest grid, 54 numbers
pytest -m validation           # all 154 numbers; the fine and the 3-D runs take hours
python -m validation.report validation/results/<commit>.json
```

**Result, 1 January 2027, from commit `0a07477`.** Each number is ours against CAM-FV's; "–" was not run.

| test | `colella_sekora`, `centred4` | `colella_sekora`, `centred6` | `monotone`, `centred4` |
| --- | --- | --- | --- |
| 1a Gaussian hills, error on all grids | **30 of 30** | 16 of 16 | 11 of 30 |
| 1b resolution needed for an error of 0.033 | 2 of 2 | 1 of 1 | 2 of 2 |
| 1c filaments | 45 of 59 | 46 of 59 | 29 of 59 |
| 1d slotted cylinders, over- and undershoots | 4 of 8 | 6 of 8 | 6 of 8 |
| 1e mixing of correlated tracers | 6 of 12 | 10 of 12 | 9 of 12 |
| 1f divergent flow | 7 of 8 | 7 of 8 | 4 of 8 |
| 2a 3-D deformational flow | 5 of 18 | – | 7 of 18 |
| 2b 3-D overturning | 4 of 6 | – | 0 of 9 |
| 3 chemistry | 8 of 8 | 7 of 8 | 8 of 8 |
| **all that were run** | **111 of 151** | **93 of 112** | **76 of 154** |

Reports: [`colella_sekora`, `centred4`](results/0a07477-colella_sekora-centred4.md),
[`colella_sekora`, `centred6`](results/0a07477-colella_sekora-centred6.md) (not finer than 0.75°, no 3-D tests) and
[`monotone`](results/8a7a4d9.md) (2-D tests of 25 December 2026, from `8a7a4d9` and, at 0.25° and 0.125°, `c5db595`; its 3-D
numbers are in `results/0a07477.json` and, for 2b at 2°, `results/eb5d40f.json`). Only `monotone` has run 2b at 2°.

- **Smooth fields: the limiter decides.** `colella_sekora` leaves smooth peaks alone, `monotone` flattens them. With
  `centred4` the l₂ error of the Gaussian hills is 2 times smaller than CAM-FV's at 2°, 3 to 4 times at 1° and 39 times at
  0.125°, and falls with order 3.1 to 3.3 against CAM-FV's 1.6 to 2.0. With `monotone` it is about CAM-FV's, 0.8 to 1.2
  times as large.
- **The price is at sharp edges.** `colella_sekora` with `centred4` lets a slotted cylinder overshoot by 0.04 to 0.07, and
  at 0.75° undershoot by as much, where `monotone` makes neither. CAM-FV does so at the long step only. Where values beyond
  the initial range do harm, use `monotone`.
- **`centred6` keeps most of the gain at less of the price.** Its largest overshoot is 0.018 at 0.75° and
  0.030 at 1.5°, where `centred4` has 0.056 and 0.065, and it passes most of the mixing numbers. It misses one chemistry number
  that `centred4` reaches.
- **Filaments that fail, fail by little at 0.75°** (the area is off by at most 1.4 %), where both models keep the filament. At 1.5°
  we lose 6 to 7 % at the threshold 0.60 and CAM-FV gains 5 to 6 %.
- **2a is not a fair target.** The flow does not bring the tracer back to its start, so for the first tracer the exact solution
  itself has an l₂ error of 0.119 against the initial state, and CAM-FV's published 0.100 is below it. 2b does return: there we are behind in
  two numbers at 1°, because the limiter in the vertical flattens thin layers, and ahead in all three at ½°
  ([both findings](https://github.com/CliMT/climt-fv/issues/38)).
- The transport code has changed since `0a07477` without changing results: 102 numbers of tests 1a to 1f, on coarse grids, were
  run again on `2813d5e` and are the same to the last bit.

- A plain `pytest`, and any `-m` that does not name these markers, leaves the comparisons out.
- `--ours-limiter NAME` (`monotone`, `colella_sekora`, `positive` or `none`) and `--ours-scheme NAME` (one of
  `climt_fv.reconstruct.SCHEMES`) run the comparison with another setting, the same for every test. Each result names its
  setting, and the report shows one at a time: `python -m validation.report FILES --limiter NAME --scheme NAME`.
- A pass means at least as good as CAM-FV's number, to 1 part in 1000. **A failure is a result, not a broken test:** it is
  never marked as expected and never fixed by changing the bar.
- The filament score counts cells within 1e-12 below a threshold as reaching it. The lowest threshold, 0.10, is also the
  background value, so rounding would decide it otherwise.
- Results go to `validation/results/<commit>.json`, or `<commit>-dirty.json` if the tree has uncommitted changes. Several
  processes can write to one file.
- The numbers in `reference/camfv.csv` are built by `python -m validation.build_camfv`: from CAM-FV's files for the 2-D
  tests, except the error of 0.033 that defines test 1b, from the paper's tables for the 3-D tests, and from pixel positions on the published figure for the
  chemistry test, where no files exist. There a pass has to be better by a factor of 1.25.
- The chemistry test asks whether X + 2 X₂ stays constant while the two species react and move. The monotone limiter treats
  a tracer and any linear function of it alike, so it keeps the total to rounding; the positive limiter does not.
- The paper of the 3-D tests gives no time step. We take 1800 s at 1°, in proportion to the spacing, split into equal parts
  until the meridional Courant number is below 1, which is how CAM-FV splits its own tracer step. It needs four parts in
  test 1-2, where the wind reaches 190 m/s.
- Not here yet: DCMIP 2012 test 1-3, thin clouds over a mountain, which needs levels that follow the ground.
