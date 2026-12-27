# Sound in wind with shear: which damping stops it (issue 136)

`damped.py KIND STRENGTH "KEY=VALUE ..."` replaces the last push of a sub-step of the package before `sound_damping`: `p` is what the package now does, `h` damps the horizontal divergence alone, `0 0` changes nothing. It runs `resonance.py` (growth of every Fourier wave over a whole step) or, with `MOD=shear`, `shear.py` (a run with noise). It needs `SCRIPTS`, this folder, and the repository at 0.4.1 on `PYTHONPATH`. In the package itself the strength is `DycoreConfig(sound_damping=...)`.

| results | what |
|---|---|
| `scan-KIND-STRENGTH`, `weak-*`, `wide-*` | growth per hour, by `damped.py` |
| `noise-*` | runs with noise |
| `budget-*` | energy gap of the strong box, by `budget.py KIND` with the package's `sound_damping` |
| `calm-*` | the same with a calmer box and over a longer time, by `budget2.py` through `damped.py`; it needs `D`, the folder of `damped.py` |
| `uneven.txt` | growth on extremely uneven layers and on those of climt, by `uneven.py`: damping, cells in m, wind |
| `beyond-LATTICE-DAMPING` | noise in uniform wind at 1 to 1.5 times the limit, over that at the start, every 50 steps, by `beyond.py` |
| `wavecost-DAMPING` | errors of T′, u, w of the waves by layers and step, by `wavecost.py` |
| `noise-over-a-hill-*` | `step_limit.py`, noise in 3D: with the damping, without it, and with the explicit step |

In the scans of 20 layers a long wave seems to grow by 0.75 per hour at 0.8 of the limit. In a run it does not (`noise-p-.05`); the scan finds such growth with the explicit step too.
