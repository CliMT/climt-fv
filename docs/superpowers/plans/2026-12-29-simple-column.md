# Simple Column and Runaway Threshold Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Done, then moved, on 29 December:** built on `feature/simple-column` (not merged, kept as a record), then moved to climt-research, folder `runaway-greenhouse`. Do not carry out this plan in climt-fv.

**Goal:** Give the emission to space of a saturated column at any ground temperature, the runaway threshold, and the threshold's gradient with respect to every parameter.

**Architecture:** Moist thermodynamics joins `climt_fv.dycore`, where the Bénard box and the column both reach it. Grey emission is a small module below the apps. The column is a new app, `climt_fv.column`: it climbs the pseudoadiabat from the ground, sets a grey stratosphere, finds the dry pressure that holds the given mass of dry air, and adds up the emission.

**Tech Stack:** NumPy, optional JAX, pytest.

**Spec:** [`docs/superpowers/specs/2026-12-29-runaway-physics-design.md`](../specs/2026-12-29-runaway-physics-design.md), sections 2 to 4 and steps 1 to 3 of section 8. Tracked in CliMT/climt-fv#166. Trial code that gives every number below is in `docs/superpowers/specs/evidence/2026-12-29-runaway-physics/simple_column/`. It shows the formulas; it is not the code to merge.

**Corrected on 29 December, after the builder's review:** columns that cannot exist (Tasks 3 and 4), and the small points here, which hold over the text of the tasks:
- `tests/test_layers.py` also changes: `grey` in models, `column` in apps, and `climt_fv/column/model.py` as a user of `lax.scan`.
- The column writes `from climt_fv import dycore` and `dycore.moist`, not `from climt_fv.dycore import moist`.
- `test_columns_side_by_side` compares to a relative 1e-14, not with `==`: NumPy adds one column in another order than several.
- The gradient test for `humidity` starts from 0.9, so that changes of 1 and 10 % stay within (0, 1].

**Not in this plan:** the convective adjustment, the wet ground, the column that steps in time, fluxes up and down through layers, and the condensation solver. Each comes with the plan of its first user.

## Global Constraints

- `AGENTS.md` holds: imports point down, one code for NumPy and JAX through `climt_fv._xp.namespace`, float64, `import climt_fv` loads NumPy only (import `jax` inside functions), no physical constants as literals in kernels, no Earth defaults inside a kernel.
- Level 0 is at the top. Arrays are (level, ...): any number of ground temperatures at once, so that NumPy stays fast.
- Results of the Bénard box stay bit for bit.
- Lines up to 120 characters; public names in `HISTORY.rst`; commit messages name phases in words.
- Whole suites run on GitHub (`gh workflow run tests.yml --ref <branch>`). On this machine only the test files a task touches, one process, with `taskpolicy -b` and `OMP_NUM_THREADS=1`.

## Review Focus

- A column that cannot exist: at humidity h at least 1 − h of the molecules are dry air, so 62.1 kg/m² at 60 % humidity ends at 282 K. `olr` and `profile` give NaN there and never a number for other dry air than asked; `threshold` raises if the emission still rises where the column ends. (Tasks 3 and 4)
- `dry_mass` of 0 or below: `ValueError` that names it and suggests a small positive mass for steam. (Task 3)
- `humidity` with a length other than `levels`, or outside (0, 1]: `ValueError` with both lengths, or the range. (Task 3)
- Air so thin that the ground's pressure is not above `p_top`: `ValueError` with both pressures, not a column upside down. (Task 3)
- 32-bit JAX: `JaxPrecisionError`, as elsewhere. (Task 5)

---

### Task 1: Saturation and the pseudoadiabat

**Files:** Create `climt_fv/dycore/moist.py`; Modify `climt_fv/dycore/__init__.py` (import `moist`, add to `__all__`), `climt_fv/benard/physics.py:163-170`; Test `tests/test_dycore_moist.py`

**Interfaces (produces):**
- `saturation_pressure(T, e_ref, planet)`: Pa; `e_ref` is its value at `planet.t_ref`. The formula and order of operations of the box's function.
- `vapour_share(x, planet)`: mass share of vapour from its mole fraction x.
- `pseudoadiabat(T, p, e_ref, planet)`: d ln T / d ln p of saturated air whose condensate leaves at once. With x = min(e_s/p, 1 − 1e-9), y = 1 − x, r = (x/y) r_dry/r_vap, a = L(T)/T, b = a/r_vap:

      (r_dry + r a) / (y cp_dry + y r cp_vap + r_dry x b − y r r_vap b + r a b)

- [ ] Write the failing tests:
  - `test_box_keeps_its_saturation_pressure`: over `np.linspace(180., 420., 9001)`, `physics.saturation_pressure(T, "full", params)` equals `moist.saturation_pressure(T, e_ref, planet)` with `np.array_equal`; "dilute" equals it with `planet._replace(cp_cond=planet.cp_vap)`. Save the box's old values first and compare with those too.
  - `test_pseudoadiabat_limits`: T = 220, 280, 340 K. With `e_ref=1e-20` at 1e5 Pa it is r_dry/cp_dry within 1e-12; at p = e_s(T) it is r_vap T / L(T) within 1e-9.
  - `test_pseudoadiabat_keeps_entropy`: at (T, x) = (250, .001), (290, .02), (300, .5), (330, .99), central differences of 1e-4 in ln p along the slope. The sum cp_dry d ln T − r_dry d ln(p − e_s) + r d(cp_vap ln T − r_vap ln e_s) + (L/T) dr is below 1e-6 of its largest term (measured: 8e-8).
- [ ] Run them: `taskpolicy -b env OMP_NUM_THREADS=1 PYTHONPATH=$PWD conda run -n climt-dev python -m pytest -q tests/test_dycore_moist.py`. Expected: they fail on the import of `moist`.
- [ ] Write `moist.py`; let the box's `saturation_pressure` call it, with cp_cond replaced by cp_vap if dilute.
- [ ] Run them with `tests/test_benard_physics.py` and `tests/test_benard_moist.py`. Expected: all pass.
- [ ] Commit: `feat(dycore): saturation and the pseudoadiabat for any share of vapour`

### Task 2: Grey emission to space

**Files:** Create `climt_fv/grey.py`; Test `tests/test_grey.py`

**Interfaces (produces):**
- `Grey(kappa_vap, tau_background, stefan_boltzmann)`: NamedTuple, m²/kg, 1, W/m²/K⁴.
- `optical_depth(q, p, grey, g0)`: at each level, from the top of the air. Trapezoids of `kappa_vap q dp / g0`, plus `tau_background p / p[-1]`; above level 0 the vapour keeps q[0].
- `outgoing(T, q, p, grey, g0)`: W/m². Layer sums of the mean σT⁴ times the change of exp(−τ), the part above level 0 at T[0], and the ground at T[-1].

- [ ] Write the failing tests, with g0 = 9.8 and `Grey(.1, 1.2, 5.67e-8)`:
  - `test_isothermal_air_emits_as_a_black_body`: 270 K, 61 levels from 1 to 1e5 Pa, q from 0 to .02: σT⁴ within 1e-14.
  - `test_linear_source_and_second_order`: q = 0, p from 0 to 1e5 Pa evenly, σT⁴ = 100 + 150 τ; exact 100 + 150 (1 − exp(−1.2)). Error below .01 with 41 levels, and each halving of the spacing divides it by 3.9 to 4.1.
  - `test_columns_side_by_side`: arrays (level, 3) give the three single results with `==`.
- [ ] Run `tests/test_grey.py`, expect failure on the import; write the module; run again, expect a pass.
- [ ] Commit: `feat: grey emission to space`

### Task 3: The profile and its emission

**Files:** Create `climt_fv/column/__init__.py`, `climt_fv/column/model.py`; Test `tests/test_column.py`

**Interfaces (consumes):** `dycore.moist`, `grey`, `dycore.Planet`. **Produces:**
- `Config(levels=480)`, a frozen dataclass.
- `Params(planet, grey, e_ref, dry_mass, humidity, p_top, rounding)`: NamedTuple. `dry_mass` kg/m²; `humidity` a number or one value per level, in (0, 1]; `p_top` Pa; `rounding` K.
- `Profile(p, T, q)`.
- `profile(t_ground, params, config=Config())` and `olr(t_ground, params, config=Config())`; `t_ground` a number or an array.

**The calculation**, for one dry pressure p_d at the ground:
1. p_s = p_d + e_s(t_ground); levels evenly spaced in ln p from p_s to `p_top`.
2. ln T by the midpoint rule along `pseudoadiabat` from the ground up: a Python loop in NumPy, `lax.scan` in JAX (as in `climt_fv/tridiagonal.py`).
3. Stratosphere, three times over: skin = (OLR / 2σ)^¼, T = skin + rounding · log(1 + exp((T_adiabat − skin) / rounding)), by `logaddexp`.
4. x = humidity · min(e_s/p, 1); q its mass share, then the smallest q from the ground up to each level (`minimum.accumulate`), so that the cold trap sets the vapour above it.
5. Dry air: ∫(1 − q) dp/g0, plus (1 − q[0]) p[0]/g0 above the top.

p_d solves step 5 = `dry_mass` by Newton's method in ln p_d: 6 steps from `dry_mass · g0`, each at most 1 long, slope by central differences of 1e-4 with the three values computed side by side. **Where the dry air then misses `dry_mass` by more than 1e-6 of it, or is not finite, the results are NaN.** Newton's method otherwise returns another column without a word.

- [ ] Write the failing tests. `params(dry)` is `Params(Planet.earth()._replace(g0=9.8), Grey(.1, 1.2, 5.670374e-8), 3533., dry, 1., 1., 4.)`:
  - `test_holds_the_dry_air`: dry = 1e4, 1e3, 62.1, 1, 1e-3; t_ground = 260 to 430 K by 10: the integral over `profile` meets `dry_mass` within 1e-6.
  - `test_nan_where_no_column_exists`: 62.1 kg/m² at 60 % humidity: finite and holding its dry air at 280 K, NaN at 285, 300 and 360 K, from `olr` and from every field of `profile`. Without this rule the 360 K column holds 52 times the dry air.
  - `test_grid_converges`: at 300 and 320 K, dry 1e4: 240 levels are within .01 W/m² of 960 (measured .008); at 120 levels within .06.
  - `test_steam_reaches_its_limit`: dry = .1, 330 to 430 K: rises, and changes by less than .5 W/m².
  - `test_cold_trap_and_stratosphere`: q never falls downwards; T at the top is within 1 K of (OLR / 2σ)^¼.
  - `test_many_ground_temperatures_at_once`: equals one at a time within 1e-12.
  - `test_refuses`: the three `ValueError`s of Review Focus.
- [ ] Run, expect failure on the import; write `model.py`; run again, expect a pass. An `olr` call takes about .2 s with 480 levels.
- [ ] Commit: `feat(column): emission of a saturated column that holds its dry air`

### Task 4: The threshold and the published cases

**Files:** Modify `climt_fv/column/model.py`; Create `climt_fv/column/cases.py`; Test `tests/test_column.py`, `tests/test_column_gates.py`

**Interfaces (produces):**
- `Threshold(t_ground, olr)`; `threshold(params, config=Config(), between=(260., 360.))`: 21 temperatures in the bracket, then again between the neighbours of the highest, five rounds in all. It looks only at temperatures where the column exists (`olr` is not NaN). `ValueError`, with the temperature and the emission there, if the highest is the last one at which the column exists (the message says that no such column exists above it), if it is at an end of `between`, or if no column in the bracket exists (the message suggests 1e-3 kg/m² for steam). Runs on known values, not under `jit`.
- `cases.ding_pierrehumbert(dry_mass=1e4, humidity=1., levels=480) -> (config, params)`: κ .1 m²/kg, background 1.2, g0 9.8, `p_top` 1 Pa, `rounding` 4 K; water with `t_ref` 273.16 K, `latent_ref` 2.5e6 J/kg, `e_ref` 611.66 Pa. The docstring names the paper, and says that the water constants and the rounding are ours.

- [ ] Write the failing tests:
  - `test_threshold_is_the_highest`: `olr` 3 K to either side is lower than `threshold(...).olr`.
  - `test_peak_below_the_end_of_the_column`: `ding_pierrehumbert(62.1, humidity=.9)` gives 213.15 W/m² within .3 at 282 ± 2 K, though the column ends at 302 K.
  - `test_no_peak_before_the_end_is_an_error`: `ding_pierrehumbert(62.1, humidity=.6)` raises; the message contains "exists".
  - `test_threshold_grows_with_dry_air_and_dryness`: 62.1, 1e3, 3e3, 1e4 kg/m² give 209.4, 228.6, 241.5, 256.5 W/m² within .3; 1e4 at 60 % humidity gives 275.8 within .3.
  - Gate (markers `slow`, `gate`), with the paper's values as bars: peak 258 ± 3 W/m² at 320 ± 3 K; 210 ± 3 W/m² at 420 K; the steady state at 279.89 K with 62.1 kg/m² emits 208.5 ± 1.5 W/m² (measured 256.5 at 318.2; 211.5; 209.4).
- [ ] Run, expect failures; write the code; run again, expect a pass.
- [ ] Commit: `feat(column): the runaway threshold and the published cases`

### Task 5: The threshold's gradient in JAX

**Files:** Modify `climt_fv/column/model.py`; Test `tests/test_column_jax.py`

**Interfaces (produces):** `threshold_gradient(params, config=Config(), between=(260., 360.)) -> (Threshold, Params)`: the threshold, and its derivative with respect to each parameter in its own unit. `humidity` comes back with one value per level.

- At the peak ∂OLR/∂t_ground = 0, so this is the gradient of `olr` at the fixed peak temperature: one `jax.value_and_grad` over `params`.
- In `olr` the Newton result x and the slope are held (`lax.stop_gradient`), and `x − excess(x, params) / slope` follows. This gives the exact first derivative of the solution, without one through the iterations.

- [ ] Write the failing tests, with 240 levels and one compiled function shared by all of them, as a compilation takes about 20 s:
  - `test_olr_is_numpys`: relative difference below 1e-12.
  - `test_gradient_against_real_changes`: at 320 K, 1e4 kg/m², for `dry_mass`, `kappa_vap`, `tau_background`, `g0`, `e_ref` and all of `humidity`: within 1e-4 of changes of 1e-4 (humidity: 1 % only), and **within 10 % of changes of 1 and 10 %** (measured: at most 6.5 %). The docstring says why the large changes are there: with a sharp tropopause the gradient passed the first test and was wrong by a factor of 3 for real changes.
  - `test_threshold_gradient`: its value equals `threshold`'s; the change of the threshold itself from 0.95 to 1.05 of the dry mass agrees within 10 %.
  - `test_needs_64_bits`: as in `tests/test_dycore_sphere_jax.py`.
- [ ] Run, expect failures; write the code; run again, expect a pass.
- [ ] Commit: `feat(column): the gradient of the runaway threshold`

### Task 6: Page, history and the full test run

**Files:** Create `docs/runaway_column.md`; Modify `HISTORY.rst`, `README.md`, `AGENTS.md`

- [ ] Write the page, at most 100 lines. In this order: the idea (S = OLR(T), and its peak); a runnable example that prints the threshold for 1e4 kg/m² (NumPy, 240 levels, a few seconds, as `tests/test_docs.py` runs it); the table of thresholds of Task 4; the gradient and its trap; what the column leaves out (grey gas, clouds, ice, sunlight in the air, prescribed structure).
- [ ] `AGENTS.md`: `column` in the line of apps, `grey` in the line of models, and rows in "One of each" for `climt_fv.dycore.moist` and `climt_fv.grey`. `HISTORY.rst`: every public name above. `README.md`: one sentence with a link to the page.
- [ ] Run `tests/test_docs.py -k runaway`, `tests/test_import_hygiene.py` and flake8. Expected: pass, no output from flake8.
- [ ] Commit: `docs: the simple column and the runaway threshold`. Push, start the full run on GitHub and read its result, slow tests included.
- [ ] Ask Joy before the pull request and before the merge. Tick the step in issue 166 after the merge.
