# Prototypes: Lin's limiter in the vertical, and what test 1-1 measures

Throwaway code for `../../2026-12-28-transport-api-design.md` and for the comments on issue 38, not for the library. It ran against commit
0a07477 on 28 December 2026. Run it from this folder with the root of the repository on `PYTHONPATH`; output is in `results/`.

**With the models' Runge-Kutta steps**

- `rk12.py DEGREES LEVELS DT SETTING...`: DCMIP test 1-2 as a latitude-height slice. `rk12-vertical.txt`: 60 levels, 600 s, the vertical
  varied. `rk12-both.txt`: the horizontal too, then two lines with 300 s, then three with 30 levels. `rk12-cut.txt`: with the cut above 0.
- `rain.py`, `slab.py`: false and true rain in a column that is lifted and brought back. `slab.py` is the harder test.
- `sums.py`: which limiters keep the sum of tracers.

**With the split sweeps**

- `cures2.py`: Lin's constraint (`huynh`), as a patch of `apply_limiter`. `t12.py`, `one.py`: test 1-2 in one column of longitude.
- `full11.py FOLDER`: test 1-1 at 1° under four settings, 80 minutes on four cores; `full11.txt`.
- `where.py`, `exact.py`, `noud.py`: they read the output of `full11.py` in `out/` (`noud.py` needs none). They show that the flow of test 1-1 does
  not bring the tracers back, because of its divergent wind.
- `flat.py LIMITER SCHEME DT`: the two-dimensional version of test 1-1, which does.
