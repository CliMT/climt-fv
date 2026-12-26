# Prototype: tracers in the box with acoustic sub-steps

Throwaway code for the design `../../2026-12-26-tracers-design.md`, not for the library. It wraps the functions of
`climt_fv.dycore` as they were at commit 0bc9b99 and moves passive tracers once per stage, by the mean mass flux of the
stage's sub-steps.

- `tracers.py exact slice|squares|hexagons`: whether that flux is the one that moved the mass, and 60 steps with and without
  the limiter and the cut.
- `tracers.py compile ...` and `compile_time.py ...`: compile times, tracers in a tuple or stacked.
- `output.txt`: what they printed on 26 December 2026. The laptop was busy, so its times are rough and its step times
  not usable.

The root of the repository and its `tests/` must be on `PYTHONPATH`; run `compile_time.py` from this folder.
