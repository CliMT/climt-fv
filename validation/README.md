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

**Result so far, 25 December 2026: 69 of 130 numbers pass** ([report](results/8a7a4d9.md)). The runs at 0.25° and 0.125° are
from commit `c5db595` and the 3-D one from `eb5d40f`; the transport code is the same in all three. The other 24 numbers, all
3-D, have not been run.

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
