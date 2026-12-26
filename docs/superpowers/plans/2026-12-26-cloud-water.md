# Cloud water in climt-fv: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** cloud that moves with the air and rain that falls and evaporates in the compressible Bénard box, with cloud physics handed in as
an argument.

**Architecture:** the dycore takes any number of condensates, all the same liquid. The box gets the kind "cloudy" with waters (vapour, cloud,
rain); it asks two functions for amounts and speeds, limits them, and does everything else itself. After each step it brings vapour and cloud
to saturation.

**Tech stack:** Python, NumPy, optional JAX in float64, pytest.

**Spec:** `docs/superpowers/specs/2026-12-26-cloud-water-design.md`. Prototypes: `docs/superpowers/specs/evidence/2026-12-26-cloud-water/`.

**Not in this plan:** the climt side (CliMT/climt#257, a plan of its own on climt's branch `post-v1`). Taking the rain of "full" out of the
box, one property per question instead of names of kinds, and waters found by name are built by the session of the Bénard box on
`feature/benard-cloud-physics-argument`; Task 3 starts by merging it.

## Global constraints

- climt-fv never imports climt. No condensation or rain formula in `climt_fv` beyond those of the published case "full".
- Every existing kind and model: bit for bit; "full" to a relative 1e-12 in one step, since its rain now gets contents per volume.
- NumPy and JAX agree to rtol 1e-12. JAX tests carry the marker `jax`. Lines of at most 120 characters.
- Public names go into `HISTORY.rst`. Arrays are (level, y, x), level 0 at the top. Cloud physics gets contents in kg/m3.
- Tests run on efficiency cores (`taskpolicy -b`), a file at a time.

## Review focus

- Three waters and a caller that does not say which condensate forms or falls: refused, never a guess (Task 1).
- Cloud slightly below zero after transport: neither evaporates nor makes vapour condense, and stays as it is (Task 2).
- Cloud physics that asks for more than there is, or for negative or NaN amounts: what exceeds is cut; NaN stops the run at the next
  check (Task 3).
- No water at all in a cloudy box, under `jax.grad`: finite gradient (Task 3).
- `cloud=` given to a kind that does not use it, or missing where it is needed: ValueError that says what to do (Task 3).

## Task 1: several condensates in the dycore

**Files:** modify `climt_fv/dycore/{thermo,energy,motion,acoustic,sources,model,sphere,state}.py`; tests in `tests/test_dycore_condensates.py`,
`tests/test_dycore_condensates_jax.py`; adjust the three tests that expect three waters to be refused.

**Produces:**
- `thermo.per_water(vapour, condensate, water) -> tuple`: one entry per water, `(vapour, condensate, condensate, ...)` cut to
  `len(water)`. Every loop over waters and slopes takes its values from it and zips with `strict=True`.
- `thermo.mixture`: the condensate of the mixture is the sum of all waters after the first.
- `sources.condensation(rate, state, into=None)`, `sources.falling(flux, state, config, planet, which=None)`: the index of the condensate.
  None means the only one there is; with more than one it is a ValueError that names the argument.
- `sources.conversion(rate, state, out_of, into)`: one water becomes another at `rate`; condensation is `conversion(rate, state, 0, into)`.

- [x] Strict pairings through `per_water`, checks for two waters still in place. `tests/test_dycore_*.py` and the golden files pass
  unchanged. Commit.
- [x] Tests, seen to fail: `per_water` for 0, 1, 2 and 4 waters; one step and `tendency` of a state with condensate (c) against the same
  state with (.3 c, .7 c) and with (c, 0): all fields to 1e-13 relative and the parts add up, for squares and hexagons, hydrostatic or not, 0
  and 4 sub-steps, and for the sphere, all without a limiter; `totals` alike; `condensation` and `falling` with two condensates and no index
  raise; `falling(which=2)` moves only the water 2; `conversion` between two condensates changes neither energy (1e-14) nor any
  field but the two; three waters under JAX as under NumPy to 1e-12.
- [x] Implement, remove the checks for two waters in `thermo`, `model` and `sphere`, see them pass; `HISTORY.rst`; commit.

## Task 2: the state after an amount has condensed

**Files:** modify `climt_fv/dycore/thermo.py`, `climt_fv/dycore/sources.py`; create `tests/cloud_physics.py` (from the prototype's `cloud.py`);
tests in `tests/test_dycore_condensed.py`, `tests/test_dycore_condensed_jax.py`.

**Produces:**
- `thermo.temperature_after(amount, mass, water, T, fixed_pressure, planet) -> T`: (C T + L0 amount)/(C + dC amount), C the heat capacity of
  the layer at fixed pressure or volume, `amount` the vapour that has become liquid (kg/m2).
- `sources.condensed(amount, state, config, planet, column, into=None) -> state`: after `amount` has condensed, the energy of every layer
  kept: its volume without hydrostatic balance; its pressure with it, and z balanced again. Entropy is untouched where `amount` is 0.
- in tests: `cloud_physics.condense(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params) -> kg/m2` with
  `params = SaturationParams(planet, e_ref)`; 7 Newton steps.

- [x] Tests, seen to fail, on random layers of 220 to 310 K, both `hydrostatic`, with and without rain: energy of the column with the work
  against the lid kept to 1e-12 relative for *any* amount between minus the cloud and the vapour; after `condense` the vapour pressure is
  the saturation pressure to 1e-12, or the cloud is 0; entropy change at least -1e-12 J/kg/K; amount 0 returns the same bits;
  cloud of -1e-9 in dry air: amount 0. Negative control: with a latent heat 3 % larger in the saturation curve entropy is
  destroyed somewhere. JAX as NumPy to 1e-12, and `jax.grad` of the vapour after it against a difference to 1e-6.
- [x] Implement from the prototype, see them pass, commit.

## Task 3: the kind "cloudy"

**Files:** merge `feature/benard-cloud-physics-argument`; modify `climt_fv/benard/{physics,box,entropy,cases}.py`; tests in
`tests/test_benard_cloudy.py`, `tests/test_benard_cloudy_jax.py`; `tests/cloud_physics.py` gains `rates` (the box's Earth fits, Kessler's merging of
cloud drops, the sweep) and `random_rates`.

**Consumes:** `Cloud(condense, rates)`, `BoxConfig.cloud`, `BoxParams.cloud`, the table of kinds; Tasks 1 and 2.

**Produces:**
- kind "cloudy", waters (vapour, cloud, rain). `BoxConfig(kind="cloudy")` without both functions raises ValueError.
- Processes "radiation", "cloud to rain", "rain evaporating", "falling rain", and those at the ground. The limits: cloud to rain in
  [0, cloud/dt]; evaporating and leaving together at most rain/dt, cut in one proportion. So `in_air` needs `dt`.
- `box.step` ends with `condensed(condense(...))`; `box.run` starts with it. No limit of the step by tau.
- the entropy ledger books "condensation" as the difference of `entropy.total` across it, exchange 0.
- `cases.compressible_box(kind="cloudy", cloud=..., cloud_params=...)`.

- [x] Merge; the whole Bénard suite passes; `entropy._slopes` through `per_water`. Commit.
- [x] Tests, seen to fail: after a step and at a run's start humidity in cloudy cells is 1 to 1e-12; budgets of mass, water, momentum of air and
  ground to round-off as for "full", and of energy with explicit sound at the bar of "full", with the helper's physics and with
  `random_rates`; entropy budget at the bar of "full" and "condensation" at least -1e-12; no fall speed and no rain at the ground with cloud
  alone; rain in dry air: less arrives below and what is missing is in the vapour; "cloud to rain" makes no entropy and no energy;
  rates 1e3 times too large leave cloud and rain at least -1e-15 kg/kg in still air; each line of the review focus; dry, dilute,
  full: the numbers of before. JAX as NumPy to 1e-12; gradient finite without water.
- [x] Implement, see them pass, `HISTORY.rst`, commit.

## Task 4: the gate of Bryan and Fritsch (2002)

**Files:** modify `climt_fv/benard/cases.py` (`moist_bubble(cloud, cloud_params, cells=(100, 1, 200))`); test in `tests/test_benard_cloudy_gates.py`.

**Published** (their conference paper, https://ams.confex.com/ams/pdfpapers/46889.pdf, figures 1 to 3; the state from the author's program
https://www2.mmm.ucar.edu/people/bryan/Code/mbm.F): 20 km × 10 km, cells of 100 m, total water 0.020 per dry air, saturated, equivalent potential
temperature 320 K (ground 289.8486 K at 1e5 Pa), at rest; within 2 km of 2 km height, at the same pressure, buoyancy as from
2 cos²(πr/2) K at 300 K. After 1000 s w lies between -9.92698 and 15.713 m/s, and the equivalent potential temperature less 320 K
between -0.305695 and 4.09521 K; the outer contour, 0.5 K, reaches 8.4 km. Models that leave out terms of the energy get at most 2.2 K
and 6.9 km, or a minimum below -1.36 K. The dry bubble has 14.5396 m/s.

**Bars, set before the first run:** largest w within 5 %, smallest within 10 %, largest excess of temperature within 10 %, its minimum above
-0.6 K, top at 8.4 ± 0.2 km, mass and water to round-off. Two differences are known: the lid here is a pressure and not a wall, and the
saturation curve is that of the constants, not Bolton's.

- [x] Write the case (a test of its state: saturated, water per dry air 0.020, uniform entropy per dry air to 1e-3 J/kg/K, pressure of
  the layers equal along rows) and the gate, marked `slow` and `gate`; run it once; record the numbers whatever they are. If a bar is
  missed, find out why before touching any bar. Commit.

**Result, first run, bars untouched:** w -9.991 to 15.731 m/s, excess -0.270 to 4.133 K, top 8357 m, energy budget -0.05 W/m2, mass and water
to round-off; steps of 0.496 s with 4 sub-steps, `upwind5`, 9 minutes.

## Task 5: page and what stays open

**Files:** modify `docs/benard_hierarchy.md`, `docs/dycore_box.md`, `AGENTS.md` (the table "One of each": cloud physics is an argument),
`README.md` if it lists the kinds; create `docs/superpowers/specs/evidence/2026-12-26-cloud-water/mixing.py`.

- [x] The page: who does what, the two functions and their units, a runnable example, the entry "condensation" of the entropy budget, what
  the data will not teach, the gate's numbers. The mixing experiment as a script, tried at 400 m only; the runs wait for Joy.
- [x] Every item set aside gets an issue. The whole fast suite in parts; commit. Review by another session; Joy decides on the push.
  Result on d8ccd26, with main and the symmetric sub-step merged in: 3200 passed, 2 expected failures; the benchmark of Bryan and Fritsch (2002) passes.
