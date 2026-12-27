# Which grid for longer steps? The two tests of stage 0

The tests of [the design for hexagons](../../2026-12-26-hexagonal-sphere-design.md), section 6. Prototypes, not library code. Run on 27 December 2026.

**They need the library as it was at commit `a42edd0`,** from which this branch starts. Later versions moved the face values and the bound on water out of `dycore/sphere.py`, and `repair.py` stops there with an `AttributeError`. The library's own form of the repair is `SphereConfig(polar_filter="fluxes")` (pull request 138).

**Since then the library has a new force beside the poles** (`climt_fv/angular_momentum.py`, commit `796ad7f`). The fixture of the library's test is now made by `golden.py` on `a42edd0` with that one file replaced. The longest steps with "flux" stay at 710 and 344 s. Today's filter allows 117 s at 96 rows, not 115: `latlon.py fastest` asks for only 8 eigenvalues at a tolerance of 1e-3, and 60 at 1e-4 give the better number. With 8 it can also miss the wave that limits today's filter at 48 rows (383 s), which is about the 30th in size.

**Verdict.** The repaired latitude–longitude filter passes all of its marks: at 96 rows, with 60 m/s over the pole, its longest step is 344 s where today's filter allows 115 s. On hexagons, noise grows on air that should rest, and faster on the finer grid: about 1 per day at 10 242 cells without a filter and 0.4 to 0.5 with one of 6 h. So latitude–longitude is the cheaper way to 1.4°, and hexagons can wait.

| Command (`PYTHONPATH=<this repository> python …`) | Result |
|---|---|
| `latlon.py budgets` | `results/budgets.txt` |
| `latlon.py fastest 48 60`, `latlon.py fastest 96 60` | `results/fastest.txt` |
| `latlon.py across ROWS 60 FORM STEP DAYS EDDIES [NOISE]` | `results/across.txt` |
| `latlon.py wave 96 flux 300 10 moist`, the same with `wind`, and with `flux … dry` | `results/wave.txt` |
| `hexagons.py 4 40 0 16`, `4 40 6 16`, `5 40 0 9`, `5 40 6 9` | `results/hexagons.txt` |

`repair.py` holds the repaired tendencies. Its head says what is filtered, and `FORMS` has the variants with one part taken away.

## Latitude–longitude

**The picture.** What the wind carries over a pole crosses the narrow cells in a few minutes. Today's filter smooths the wind, but a wind over the pole is smooth already and passes it. So the narrow cells still set the step. The repair smooths the flux, mass times wind, in which the narrow cells' own lumps appear.

| Mark | Result |
|---|---|
| step above 300 s at 96 rows, 60 m/s over the pole, vapour | 344 s from the fastest eigenvalues; 6 h of the full model hold at 300 and at 330 s |
| energy and angular momentum at round-off | 3 × 10⁻¹⁸ and 8 × 10⁻¹⁹ of the terms on a rough state over mountains; without the returned heat energy misses by 3 × 10⁻³ |
| 10 days of the baroclinic wave at 96 rows, 300 s | done, with vapour and dry |

- **Every part is needed.** With the tracers left out of the filter the step falls back to 117 s. With the heat left beside the edges instead of spread along the row it is 296 s.
- **The wave does not notice the filter:** the least pressure on day 10 is 931.85 hPa with both filters.
- **The longer step costs little accuracy:** at 48 rows, over 5 days with eddies, the repair at 480 s stays within 2 % of today's filter at 240 s.

**The limiter had to change too.** It keeps water positive by letting no cell give more than it holds. In a narrow cell several cells' worth of air passes in one step, so it cut fluxes that were right, and a steady flow drifted by up to 18 m/s in 6 h at 96 rows and 300 s. In the filtered rows the rule now holds for the row as a whole, and a flux along the row mends any cell that would become negative. The drift is then 0.3 m/s.

**One fault of `repair.py`, kept because the results were made with it:** where the rule holds for the row, the flux along the row is still multiplied by the share that the cell to its east may give away. That share is below 1 only where the flows to the north, south and below ask for more water than the cell has. The library does not do this. Rates without the bound, among them those in the library's test, are not affected.

## Hexagons

Rigid rotation of stratified air is a steady state, so the exact growth is 0. 28 levels of climt, 40 m/s, centred faces. Growth per day of a small disturbance, at the end of the run:

| Cells | No filter | Filter of 6 h on the shortest wave |
|---|---|---|
| 2 562 | 0.42 (day 16) | 0.05 (day 16) |
| 10 242 | 0.96 (day 9) | 0.40 (day 9; 0.47 at most) |

- **It doubles when the spacing halves,** as the test with a single vertical mode said. 0.45 per day is a doubling in a day and a half.
- **It sits near the ground:** half of the disturbance's wind energy lies below 900 hPa at 10 242 cells.
- **Left out, though the design has them on by default:** potential vorticity taken upstream, third-order faces of entropy (`hexagons.py` has them, but no run here used them), and the heat of the filter. Whether upstream vorticity slows the growth is open.
- **Not tested either:** filters faster than 6 h at 10 242 cells, what they do to the baroclinic wave, and whether storms and a boundary layer hold the growth in check.
