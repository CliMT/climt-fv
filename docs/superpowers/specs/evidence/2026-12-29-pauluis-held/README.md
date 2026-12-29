# The runs of the Pauluis and Held case

Evidence for [the page](../../../../pauluis_held.md); not model code. `scripts/experiments/benard_equilibrium.py` wrote the lines, one per 6 hours of
model time, on 2026-12-28 and 2026-12-29. `tables.py` prints every mean, difference and standard error of the page from them, in a few seconds:

    python docs/superpowers/specs/evidence/2026-12-29-pauluis-held/tables.py

| file | run | commit |
|---|---|---|
| `full-hydrostatic.jsonl.gz` | moist, mean wind free, 60 days | 37d2adf |
| `full.jsonl.gz` | the same, not hydrostatic, 4 acoustic sub-steps | 37d2adf |
| `full-hydrostatic-imposed-wind.jsonl.gz` | moist, mean wind held, 60 days | 7da4b33 |
| `full-imposed-wind.jsonl.gz` | the same, not hydrostatic, 4 acoustic sub-steps | 7da4b33 |
| `dry-hydrostatic.jsonl.gz` | dry, 40 days | 37d2adf |
| `dry.jsonl.gz` | the same, not hydrostatic, 4 acoustic sub-steps | 37d2adf |

The moist runs have the monotone limiter on vapour and rain. The docstring of the script says what a line holds. The final states are not kept here.
The profile of the free mean wind on the page was read from one: the lines of the runs at 37d2adf do not hold the mean wind.
