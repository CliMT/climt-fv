# Sources on the Hydrostatic Sphere Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let evaporation, condensation and rain change the mass of the layers of the hydrostatic sphere, with mass, water, angular momentum and energy changing by exactly what crosses the ground.

**Architecture:** The box's `Sources` and its energy rule serve both models. A source of mass joins the convergence in `sphere._exchange`, so the exchange between layers takes it up; the heat of the sources is computed at every Runge–Kutta stage. The makers for the sphere live in a new module and share the column part with the box's.

**Use:** steady states approaching the runaway greenhouse (design, section 1). So every test of a budget runs for vapour-rich air too, and no formula may assume that vapour is a small share.

**Tech Stack:** NumPy, optional JAX, pytest.

**Spec:** [`docs/superpowers/specs/2026-12-28-sphere-sources-design.md`](../specs/2026-12-28-sphere-sources-design.md). A trial that passes the numbers below is in `docs/superpowers/specs/evidence/2026-12-28-sphere-sources/` (`sources.patch` for `sphere.py`; makers in `rates.py` and `more.py`). It shows the formulas; it is not the code to merge.

## Global Constraints

- Without sources every result of the sphere, and with them every result of the box, stays **bit for bit**: compare arrays with `==` before and after, on the states of the golden fixtures. No fixture is made anew.
- `AGENTS.md` holds: one rule for the energy, imports point down, no in-place writes, float64, NumPy only on import, one code for NumPy and JAX, no literals for physical constants.
- Sources are positive when they bring something to the air. Rates are per horizontal area and layer; level 0 is at the top.
- Lines up to 120 characters; public names in `HISTORY.rst`; commit messages name phases in words.
- Whole suites run on GitHub (`gh workflow run tests.yml --ref <branch>`). On this machine only the test files a task touches, with `taskpolicy -b` and `OMP_NUM_THREADS=1`.
- `climt_fv/angular_momentum.py` and `climt_fv/filters.py` are not touched; issue 160 will change them.

## Review Focus

- A flux at the ground, (rows, columns), given where layers are expected: `ValueError` with both shapes, not a rate in every layer. (Task 2)
- Sources with waters for a state without, or the box's wind momentum given to the sphere: `ValueError` that names the field. (Task 2)
- Sources of the first step that move more than a thin layer's mass per step: `run` refuses `dt` and names `max_stable_dt(..., sources=...)`. (Task 4)
- A process that takes more mass than a layer has, later in a run: `FloatingPointError` with the step, and a message that names the processes too. (Task 4)
- `processes` together with `forcing`: sources in the step, the forcing after it, both once per step. (Task 4)

---

## Corrections from the review of 28 December, before any code

They hold over the text of the tasks. Checks: `review.py` and `noise2.py` in the evidence folder.

1. **Momentum along v of mass that keeps or finds its layer's wind** (Task 3: `raining_out`, `falling`, `leaving`, `from_tendencies`). Momentum on a row edge is per mean area of the two rows, so it is `v_mass(S · area) / v_mass(area) · v`, as in the trial's `raining`, and not `v_mass(S) · v` or the design's short "S_v = S v". With the plain mean mass that leaves with its own wind pushes it: 7 % of |v| S/m in a random state. One helper makes it for all four.
2. **`add` on the sphere** cannot be the box's: that takes the first array's shape for all fields, and here the momentum along v has one row less. Take the layers' shape from the fields other than `momentum`.
3. **Scalars.** `Sources` allows a scalar in any field. Spread them to the layers before they meet `area`, whose shape is (rows, 1).
4. **`force_w`** is refused if it is known and not 0. Under JAX its value is not known, and it is ignored.
5. **Tracers that a source empties.** With `tracer_positive` and `polar_filter="winds"` rounding can leave them below 0 by 1e-16 of what was there, and `run` would then refuse to go on from that state. As in the box, `tracers.without_rounding` acts at the end of a step, only if there are sources.
6. **"Bit for bit"** is checked here, by comparing arrays saved from `main` with `==`. The suite cannot do it, since GitHub's machine rounds differently: there the golden fixtures hold to 1e-12 as before, and `sources=None` equals the call without the argument with `==`.
7. **The gate with 20 % vapour** (Task 5): 30 hPa of dry air and 12 hPa of vapour, about 283 K at the ground. The air weighs only 430 kg/m2, so the lid must lie far below the usual pressure, at 1 hPa or less.
8. **`run` with 0 steps** does not call `processes`.

9. **`from_tendencies`** counts dq/dt on a layer of fixed mass (design, section 5, corrected with Joy's yes on 28 December): `S_q = m dq/dt`, `S = Σ S_q`. Its test also asks that the water taken is `m dq/dt` and that the energy taken by condensation at the dycore's latent heat is that of the liquid. The docstring names the limit near pure vapour, and the gate of Task 5 solves for the mass that condenses and uses `raining_out`.

---

### Task 1: One energy rule and one column of rain for both models

**Files:** Modify `climt_fv/dycore/sources.py`; Test `tests/test_dycore_sources.py`

**Interfaces (produces), all in `sources.py`:**
- `heat_left(sources, slopes, work)`: W/m² per layer, `energy − slopes.mass·mass − work − Σ slopes.water·water`, summed in the order that `source_rates` has now. `slopes` needs only `.mass` and `.water`.
- `rain_column(out, carried, z, g0) -> (mass, energy, energy_to_ground)`: `out` is the flux of rain through the bottom of each layer, `carried` h_condensate + K of the layers, `z` the nz + 1 interfaces.
- `_check_fields(sources, layers, faces=None)`: `faces` holds one shape per direction of `momentum`; None means `layers` for each.

- [ ] Save the outputs of `source_rates`, `raining_out`, `falling`, `leaving`, `from_ground` and one `step` with sources for `rough_state` on both lattices, hydrostatic or not, in the scratchpad.
- [ ] Test `test_rain_column_loses_what_reaches_the_ground`: with random `out ≥ 0`, `mass.sum(0) == −out[-1]` and `energy.sum(0) == −energy_to_ground` to 1e-13 of the sum of sizes. Run it: it fails, the function is missing.
- [ ] Move the code: `source_rates` calls `heat_left`, `_rain` calls `rain_column`. Run `tests/test_dycore_sources.py`, `tests/test_dycore_sources_jax.py` and the golden test of the box; the saved outputs are equal with `==`. Commit.

### Task 2: Sources in the step of the sphere

**Files:** Modify `climt_fv/dycore/sphere.py`; Test `tests/test_dycore_sphere_sources.py` (new), `tests/dycore_sphere_helpers.py`

**Interfaces:**
- Consumes: `heat_left`, `_check_fields` of Task 1.
- Produces: `tendency(state, config, planet, column, sources=None, *, room=None, tracer_room=None, return_heat=True)`; `step(state, config, planet, column, dt, sources=None)`; `max_stable_dt(state, config, planet, column, *, safety=.8, sources=None)`; `kinetic(state, config, planet)`, J/kg per layer.
- `Sources` on the sphere: `momentum = (angular momentum per area on the west faces, kg/s², (levels, rows, columns); momentum per area on the row edges between the poles, N/m², (levels, rows − 1, columns))`, `force_w` 0.
- Test helper: `random_sources(state, seed=1) -> Sources`, sizes as in the trial's `rates.py`.

What the code must do, beyond the design's section 3:
1. `_exchange(F, G, area, column, source=0.)` subtracts `source` from `lost` before the shares are taken. The returned `lost` includes it.
2. `polar_filter="fluxes"`: `with_mass` takes the mass rate **less** `sources.mass`. The sources' push on the winds is added after the filter.
3. Momentum per area on a row edge means per mean area of the cells north and south: force in N = `momentum[1] · v_mass(area)`; mass that arrives brings `v_mass(sources.mass · area) · v`.
4. `step` holds `sources` over the step but calls the rule inside `tendency`, so at every stage. Room for each water and tracer is `amount/dt + min(source, 0)`.
5. Tracers get `sources.tracers` through the box's `_tracer_rate`.

- [ ] Tests, for `polar_filter` winds and fluxes:
  - `test_rates_change_by_what_the_sources_bring`: 0, 1 and 2 waters, vapour shares .02 and .98, tracers, random ground. `energy_rate` less Σ energy·area, angular momentum less the ground's torque less Σ momentum[0]·area, mass, waters and tracers: below 1e-13 of the sum of sizes.
  - `test_ten_equal_layers`: at rest, Ω = 0, 10 kg/m² leave layer 3 (counted from 0): `Report.down` at the bottoms of the layers is 1, 2, 3, −6, −5, −4, −3, −2, −1, 0 to 1e-13, and every layer loses 1.
  - `test_without_sources_nothing_moves`: `sources=None` gives the saved arrays of `main` with `==`; sources of 0 give them to 1e-13.
  - `test_mass_that_leaves_with_the_wind_of_its_layer_changes_no_wind`.
  - `test_sources_that_take_all_vapour_leave_none_below_zero`: limiter "monotone", ten steps, lowest ≥ −1e-13 of the largest amount.
  - `test_longest_step_counts_the_exchange_that_sources_drive`: 1/dt grows by `max(|down|/lighter mass)/safety` for air at rest.
  - The first two lines of the Review Focus.
- [ ] Run (fail), write, run (pass) with `tests/test_dycore_sphere.py` and `tests/test_sphere_tracers.py`, commit.

### Task 3: What evaporates, condenses and rains

**Files:** Create `climt_fv/dycore/sphere_sources.py`; Test `tests/test_dycore_sphere_sources.py`

**Interfaces (produces),** with the meanings and messages of the box's functions of the same name:
- `zero(state)`, `add(first, *others)`, `conversion(rate, state, out_of, into)`, `condensation(rate, state, into=None)`: `Sources`.
- `falling(flux, state, config, planet, column, which=None)`, `raining_out(rate, state, config, planet, column)`: `(Sources, Fallen)`; `Fallen.momentum` is (angular momentum, momentum along v) per area that reaches the ground.
- `leaving(rate, state, config, planet, column)`, `from_ground(rate, t_ground, state, config, planet, column)`: `Sources`. Vapour from the ground turns with the planet: its angular momentum is `u_mass(rate)·Ω R²` and along v it brings 0.
- `from_tendencies(dT_dt, dq_dt, state, config, planet, column)`: `Sources`; `dq_dt` is one array per water of the state. Formulas in the design, section 5; the mass takes the wind it finds.
- `brought(sources, config, planet) -> Brought(mass, water, angular_momentum, energy, tracers)`: sums over the globe per second, kg/s, kg/s, N m, W.

Rain leaves a layer with its h_condensate + K, its angular momentum per mass and its v, and with g z of the interface it crosses.

- [ ] Tests:
  - `test_rain_and_what_reaches_the_ground_close`: `brought` of `raining_out` and of `falling` plus `Fallen` summed over the globe is 0 to 1e-13, with rain that evaporates on its way (negative rates in lower layers).
  - `test_column_at_rest_is_the_boxes`: six layers, vapour share .3, 210 to 295 K, Ω = 0. Energy, `Fallen.energy` and the rate of entropy equal those of `sources.raining_out` and `sources.source_rates` of a hydrostatic box to 1e-12.
  - `test_evaporation_slows_the_lowest_wind`: `du/dt = −u·u_mass(rate)/u_mass(mass)` there and nothing elsewhere.
  - `test_physics_gets_its_warming`: random dT/dt and dq/dt, one and two waters, vapour shares .02 and .6: dT/dt at fixed pressure is met to 1e-8.
  - Waters that the state lacks are refused as in the box.
- [ ] Run (fail), write, run (pass), commit.

### Task 4: Runs

**Files:** Modify `climt_fv/dycore/sphere.py`; Test `tests/test_dycore_sphere_sources.py`, `tests/test_dycore_sphere_jax.py`

**Interfaces (produces):** `run(..., *, processes=None, forcing=None, ...)`; `processes(state, t, config, planet, column) -> Sources` is called once per step at its start and is static under JAX.

- [ ] Tests:
  - `test_an_hour_of_rain_closes`: the case of the trial's `hour.py`, 16 rows, 8 levels, both filters. Mass, water and angular momentum follow Σ dt·`brought` (and the torque) to 1e-13 relative. With a peak of 500 mm/day and a vapour share of .01, the energy gap less that of the run without rain falls by more than 3 from 600 to 300 s and is below 1e-3 W/m² at 600 s. Negative controls: with the energy of the sources set to 0 the gap exceeds 10 W/m²; with the heat of the first stage used for all (monkeypatch the rule in the test, no switch in the library) it exceeds .5 W/m².
  - The last three lines of the Review Focus. For processes and forcing together: `run` of one step equals `step(...)` with the sources and then the forcing, with `==`.
  - JAX: `tendency` and `step` with sources equal NumPy's to 1e-12; `run` jitted with `processes` equals the NumPy loop; the gradient with respect to a factor on the rain meets a central difference to 1e-5.
- [ ] Run (fail), write, run (pass), commit.

### Task 5: Page, history and a longer run

**Files:** Modify `docs/dycore_sphere.md`, `AGENTS.md`, `HISTORY.rst`, `climt_fv/dycore/cases/simple_physics.py` (docstring only: point to the sources); Test `tests/test_dycore_sphere_gates.py`

- [ ] `docs/dycore_sphere.md`: replace the sentence that `Sources` are not connected; add a section with one runnable example (evaporation and rain), what closes and what does not, and that heat is computed at every stage. Run the example.
- [ ] `AGENTS.md`, "One of each": the rule is `sources.source_rates` for the box and `sources.heat_left` for both; what rain and vapour bring to the sphere is in `climt_fv.dycore.sphere_sources`. Correct the docstring of `sources.py` in the same way.
- [ ] Gate, marked slow, for two states: vapour about 1 % and about 20 % of the mass (the latter with 30 hPa of dry air at the surface, their case P30). 32 rows, 10 levels, 2 days, a wet surface at a fixed temperature, vapour above saturation condensing within 1800 s, rain that falls at once. It runs; the dry air, mass, water and angular momentum close to 1e-12 relative; vapour never below −1e-13 of its largest; the energy gap is reported and bounded at twice what the first run shows, marked as a bar from this model.
- [ ] Lint, then the full suite with the slow tests on GitHub. Issues for what is set aside: the box's heat at every stage belongs to issue 48; the cyclone case with rain as sources is a new one. Commit.
- [ ] A review of the whole branch by a fresh reviewer; then a pull request that names issues 155 and 29. **Joy merges, or says who may.**
