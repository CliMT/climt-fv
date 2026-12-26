# Hydrostatic Model on the Sphere Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the prototype of the hydrostatic model on the sphere into `climt_fv.dycore`, with its cases, physics, tests and page, without moving a result.

**Architecture:** `climt_fv/dycore/sphere.py` puts the sphere's operators (`climt_fv.angular_momentum`, one call for all levels) and the box's column (`thermo`, `config`, two helpers of `motion`) together. `cases/sphere.py` and `cases/simple_physics.py` hold initial states and forcings. Nothing in the box or in the operators changes.

**Tech Stack:** NumPy, optional JAX, pytest.

**Spec:** [`docs/superpowers/specs/2026-12-25-hydrostatic-sphere-design.md`](../specs/2026-12-25-hydrostatic-sphere-design.md). Every task starts from a file of `docs/superpowers/specs/evidence/2026-12-25-hydrostatic-sphere/`, which stays as it is.

## Global Constraints

- The library's tendencies equal the prototype's to 10⁻¹² of each field's largest value.
- `import climt_fv.dycore.sphere` and its cases load NumPy only. One code for NumPy and JAX, no in-place writes, float64.
- No existing file under `climt_fv/` changes before Task 6. `sphere` is imported by module, not from `climt_fv.dycore`.
- `Planet` and the column are traced; `SphereConfig` and the forcing are static.
- Cases return `(config, planet, column, state)`, as the box's do (`AGENTS.md`).
- Lines up to 120 characters; public names in `HISTORY.rst`; tests and runs with `taskpolicy -b`.
- Tests never import climt: its numbers come as a fixture.

## Decisions the spec leaves open

- **Names.** `SphereColumn(p_top, shares, ground)`, because the box's `Column` has no ground. `winds` returns `(u, v)`. The case is `held_suarez`, its forcing `held_suarez_forcing`.
- **`force_v` goes,** as the spec says; "flux" is what remains. `return_heat` leaves the configuration and becomes a keyword of `tendency`, as in the box's `motion`: it is for negative controls only.
- **`columns=None` is 2 × rows,** as in shallow water.
- **`run` refuses a step beyond `max_stable_dt(..., safety=1)` of its first state,** like the other two models. The estimate is cautious here (spec, 4.7), so restarting a climate run from a windy state can need a shorter step than the one it ran with.
- **The climate gate takes hours,** more than the nightly job has. It runs only with `CLIMT_FV_LONG_RUNS=1`.
- **The mean of the spectral core** and its surface pressures of days 5 to 10 go to `tests/reference/gfs_sphere.npz` in single precision.

## Review Focus

- A step beyond the limit, or a run that blows up: `ValueError` before the first step, `FloatingPointError` with the step. (Task 1)
- State, water, shares or ground of another shape than the configuration's: `ValueError` with both shapes. (Task 1)
- Vapour that starts at −10⁻²⁰ from rounding: the step stays finite and no flow turns around. (Task 1)
- Air at rest, where the sum around the pole is 0/0: gradients by the state, the planet and the ground are finite. (Task 2)
- The simple physics on air without vapour: `ValueError` that says so; with a condensate too, it passes through unchanged. (Task 3)

---

### Task 1: The model

**Files:** Create `climt_fv/dycore/sphere.py` (from `hydrostatic.py`), `evidence/2026-12-25-hydrostatic-sphere/golden.py`, `tests/golden/dycore_sphere.npz`, `tests/dycore_sphere_helpers.py`; Modify `tests/test_import_hygiene.py`; Test `tests/test_dycore_sphere.py` (from `test_hydrostatic.py`)

**Interfaces (produces):**
- `SphereConfig(levels, rows, columns=None, upwind=1., scalar_scheme="upwind3", limiter=(None, "monotone"), lat_cut=π/4)`, frozen; `.limiters`, `.grid`, `.latitudes`, `.latitude_edges`, `.longitudes`, `.shape`.
- `SphereState(mass, angular_momentum, v, entropy, water=())`, `SphereColumn(p_top, shares, ground)`, `Air(p, p_i, T, z)`, `Report(F, G, down, heat, removed, torque)`, `Totals(mass, water, wind, rotation, kinetic, rest)`.
- `from_winds(mass, u, v, T, water, config, planet, column) -> SphereState`; `winds(state, config, planet) -> (u, v)`; `air(state, planet, column) -> Air`; `rows_of(config, planet) -> angular_momentum.Rows`.
- `tendency(state, config, planet, column, *, room=None, return_heat=True) -> (SphereState, Report)`; `step(state, config, planet, column, dt) -> (SphereState, Report)`.
- `max_stable_dt(state, config, planet, column, *, safety=.8)`; `run(state, config, planet, column, dt, nsteps, *, forcing=None, save_every=None, check_every=200, snapshot=None) -> driver.RunResult`, with `forcing(state, dt, config, planet, column) -> SphereState`.
- `totals(state, config, planet, column) -> Totals`.
- Tests' helper: `random_state(levels=6, rows=10, columns=12, *, water=0, seed=0, wind=30., **options) -> (config, state, column)`, `PLANET`, `energy_rate(state, rates, config, column) -> (whole, size)`.

- [x] `golden.py`: four random states (dry; two waters; centred without limiter; both limited) with `room`, and the prototype's rates and heat. Run it once, before the first line of the library.
- [x] Tests: rates and heat against the fixture; the prototype's tests of budgets (with and without returned heat), shares, uniform mixture, flat ground, flow over the poles, settings, water with and without limiter, the cap on smooth water; winds and temperature round trip; the first three lines of the Review Focus.
- [x] Run (fail), move the model, run (pass), commit.

### Task 2: The model under JAX

**Files:** Test `tests/test_dycore_sphere_jax.py`

**Interfaces:** consumes Task 1 and `baroclinic_wave` of Task 3.

- [x] Tests: `tendency`, `max_stable_dt` and a `run` with snapshots equal NumPy's (10⁻¹²; 10⁻¹¹ for the run); restart after three of six steps bit for bit; gradient of the kinetic energy against a central difference (10⁻⁵); gradients at rest finite; single precision refused.
- [x] Run (pass), commit.

### Task 3: Cases and simple physics

**Files:** Create `climt_fv/dycore/cases/sphere.py` (from `cases.py` and the mountain in `runs.py`), `climt_fv/dycore/cases/simple_physics.py`, `tests/golden/simple_physics.npz` (climt's kernel on 40 random columns, written by `golden.py`); Test `tests/test_dycore_sphere_cases.py` (from `test_cases.py`)

**Interfaces (produces):**
- `DAY`, `PLANET` (the constants of the test cases), `CYCLONE_PLANET` (the same, water with dry air's heat capacity), `coordinate(levels) -> (A, B)`.
- `baroclinic_wave(rows, levels=26, *, bump=1., moist=False, planet=PLANET, **options)`, `held_suarez(rows, levels=26, *, seed=0, planet=PLANET, **options)`, `mountain(rows, levels=26, *, planet=PLANET, **options)`, `tropical_cyclone(rows, levels=26, *, planet=CYCLONE_PLANET, **options)`, each `-> (config, planet, column, state)`; `options` go to `SphereConfig`.
- `held_suarez_forcing(state, dt, config, planet, column) -> SphereState`.
- `simple_physics`: `SimplePhysics` (parameters), `Mixing(exchange, drag)`, `columns(speed, T, q, p, p_i, dt, planet, physics) -> (T, q, Mixing, rain)`, `mix_wind(mass, mixing, wind)`, `forcing(physics=SimplePhysics())`.

- [x] Tests: the prototype's (climt's numbers, now from the fixture; angular momentum under mixing; levels; second order of the balanced jets; the vortex); Held and Suarez's forcing leaves its own equilibrium at rest unchanged and slows only the layers below 0.7 of the surface pressure; the mountain's largest acceleration is small beside the pressure force on it; the last line of the Review Focus.
- [x] Run (fail), move, run (pass), commit.

### Task 4: Slow gates

**Files:** Create `tests/reference/gfs_sphere.npz` (written by `golden.py`), `tests/test_dycore_sphere_gates.py` (`jax`, `slow`, `gate`; from `runs.py` and `compare.py`)

- [x] One test per row of the spec's table "Slow", with its bar: jets for 5 days (0.5 hPa), rest over the mountain for 2 days (0.6 m/s), the wave for 10 days at 32, 48 and 64 rows against the spectral core (0.55 hPa on day 7, 2.2 on day 9, falls with rows on days 5 to 10; energy drift below 0.01 W/m²), Held and Suarez for 240 days (3° of latitude, 3 m/s; only with `CLIMT_FV_LONG_RUNS=1`), the cyclone for 2 days (lowest vapour ≥ 0; mass 10⁻¹³).
- [x] Run the short ones. Long ones wait until Joy says that the machine is free; until then the golden test carries the prototype's results over.
- [x] Commit.

### Task 5: Page and records

**Files:** Create `docs/dycore_sphere.md`; Modify `HISTORY.rst`, `AGENTS.md`, `README.md`, the spec's status

- [x] The page: the idea, equations in brief, one runnable example, what is conserved and what is not (checked in code), the scores, limits.
- [x] Whole fast suite, flake8, the short gates; report what fails. Commit. Result on 2026-12-26: 2459 passed, 1 failed, in `tests/test_dycore_schemes_script.py`, which compares round-off and fails on this Mac on `main` too ([issue 107](https://github.com/CliMT/climt-fv/issues/107)).

### Task 6: After the branch with the acoustic sub-steps is merged

**Files:** Modify `climt_fv/dycore/motion.py`, `climt_fv/dycore/acoustic.py`, `climt_fv/dycore/sphere.py`, `climt_fv/dycore/cases/simple_physics.py`, `tests/test_dycore_motion.py`, `tests/test_dycore_stability.py`, `HISTORY.rst`

- [x] `_by_height` → `by_height`, `_by_mass` → `by_mass`, in every place that names them, the two stored prototypes included; no other change.
- [x] `simple_physics._solve` calls `climt_fv.tridiagonal.solve` (`AGENTS.md`: one tridiagonal solve), checked by the climt fixture.
- [x] Fast suite; commit. Run here: the tests of the dycore, the pages, the layers and the solver (1102 passed); all others in CI.
- [x] Review of the whole branch; its findings are cured (spec, section 9, and `docs/dycore_sphere.md`), and the one about shallow water is issue 111.

### Runs still to do, each on Joy's word and with its own issue

- The wave at 180 rows: no further from the references than CAM-FV at 1° (spec, 6.1). Issue 23.
- The cyclone at 360 rows for 10 days: deeper than 990 hPa and within the published range (spec, 6.3). Issue 24.
- Held and Suarez at 64 rows through the library (the climate gate). Issue 25.
