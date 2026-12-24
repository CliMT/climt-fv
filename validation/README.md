# Comparison with CAM-FV

The transport scheme against CAM-FV's published numbers for the 2-D tests of Lauritzen et al. (2014,
[GMD 7, 105](https://doi.org/10.5194/gmd-7-105-2014)). The design is in
[`docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md`](../docs/superpowers/specs/2026-12-13-climt-fv-validation-design.md).

```bash
pip install -e ".[test,validation]"
pytest -m validation_quick     # each test at its coarsest grid, 54 numbers
pytest -m validation           # all 119 numbers; the 0.25° and 0.125° runs take hours
python -m validation.report validation/results/<commit>.json
```

- A plain `pytest`, and any `-m` that does not name these markers, leaves the comparisons out.
- A pass means at least as good as CAM-FV's number, to 1 part in 1000. **A failure is a result, not a broken test:** it is
  never marked as expected and never fixed by changing the bar.
- The filament score counts cells within 1e-12 below a threshold as reaching it. The lowest threshold, 0.10, is also the
  background value, so rounding would decide it otherwise.
- Results go to `validation/results/<commit>.json`, or `<commit>-dirty.json` if the tree has uncommitted changes. Several
  processes can write to one file.
- The numbers in `reference/camfv.csv` are built from CAM-FV's files by `python -m validation.build_camfv`; none is typed.
- Not here yet: the 3-D tests of DCMIP 2012 and the terminator chemistry test (suites 2 and 3 of the design).
