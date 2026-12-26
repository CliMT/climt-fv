# Prototype: tracers in the box with acoustic sub-steps

Throwaway code for the design `../../2026-12-26-tracers-design.md`, not for the library. It wraps the functions of
`climt_fv.dycore` as they were at commit 0bc9b99 and moves passive tracers once per stage, by the mean mass flux of the
stage's sub-steps.

- `tracers.py exact slice|squares|hexagons`: whether that flux is the one that moved the mass, and 60 steps with and without
  the limiter and the cut.
- `tracers.py compile ...` and `compile_time.py ...`: compile times, tracers in a tuple or stacked.
- `output.txt`: what they printed on 26 December 2026. The laptop was busy, so its times are rough and its step times
  not usable.

- `ends.py rough slice|squares|hexagons`, `ends.py sums`, `ends.py smooth`: three treatments of the layers beside the lid and
  the ground under the limiter "monotone". Printed on 26 December 2026: `ends.txt`. Run it from the root of the repository.
- `tapered_ends.py rough ...|smooth|sphere [levels]`: a fourth treatment, end layers whose slope is kept in smooth profiles only,
  beside the others. Printed on 26 December 2026: `tapered_ends.txt`. `sphere` needs `sphere_ends.py`, which comes with the
  tracers on the spheres. Run it from the root of the repository. The library has had "tapered 2" as `tracer_levels` since then;
  the script's "constant" was the `tracer_levels` of commit 461abb8, so run it there.
- `tapered_cut.py rough ...|sums`: the setups of `ends.py` with the box of the library and its tapered ends, with and without
  the cut. Printed on 26 December 2026: `tapered_cut.txt`. Run it from the root of the repository.
- `review.py where|twin|sum|jax`: checks from the review of the box: where the ratio passes 1, a tracer equal to the vapour,
  sums of tags, gradients and "no tracers" in JAX. Its output was not kept; the design quotes what it uses.

The root of the repository and its `tests/` must be on `PYTHONPATH`; run `compile_time.py` and `review.py` from this folder.
