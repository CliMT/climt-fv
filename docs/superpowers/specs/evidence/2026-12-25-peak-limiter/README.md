# Limiters tried for smooth peaks

Prototype behind `../../2026-12-25-peak-limiter-design.md`. The limiters live in `limiters_tried.py`, which puts one of
them in the place of the library's `monotone`; no library code is changed. Run from the repository top with
`PYTHONPATH=.`:

- `properties.py`: linear functions of a tracer, range after one step, order of accuracy at a smooth peak.
- `jumps.py`: whether an edge value jumps when the data change by a little.
- `blocks.py`: a block and a cosine bell carried around in one dimension.
- `orders.py`: what higher-order edges gain for a front, a filament and a short wave.
- `walls.py`: both choices of `walls` in `mol_step` (needs 38fe947 or later).
- `compare.py LIMITER RESOLUTION CN TIME`: the CAM-FV numbers of one 2-D run; `table.py FILES` makes the tables.
- `other_suites.py LIMITER {terminator|overturning}`: the chemistry test and DCMIP test 1-2.

`lin` is CAM-FV's default rule, `colella_sekora` the recommended one and `huynh_both` an attempt to repair `huynh` that
failed. `runs/` holds what the last two scripts printed. 17 of the 48 runs of `compare.py` were stopped or not started.
