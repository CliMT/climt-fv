# Shallow Water on the Sphere Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the prototype of shallow water on the sphere into library code: horizontal operators that the 3-D model can call unchanged, and a shallow-water model built on them.

**Architecture:** `climt_fv/angular_momentum.py` (models layer) holds operators on the mass of a cell, which may be water or air, for arrays (…, ny, nx). `climt_fv/shallow_water/sphere.py` adds the pressure force, the state per unit area, the time step and the run. `climt_fv/shallow_water/cases.py` holds the initial states.

**Tech Stack:** NumPy, optional JAX, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-shallow-water-sphere-design.md`. Every piece starts from `angular_momentum_form` in `docs/superpowers/specs/evidence/2026-12-23-sphere-gate/sphere.py` (`form="am", filtered="wind", third="ring", across="wind"`) and from the cases in `evidence/2026-12-25-shallow-water-sphere/cases.py`.

## Global Constraints

- The tendencies equal the prototype's to 10⁻¹² of the largest.
- `import climt_fv` and `import climt_fv.shallow_water.sphere` load NumPy only. No in-place writes; one code for NumPy and JAX; float64.
- The planet's radius, rotation and gravity come from `Planet` and are traced, as is the ground. The configuration is static. The grid has radius 1.
- The flat model, `cgrid` and `climt_fv/dycore` don't change.
- Lines up to 120 characters; public names in `HISTORY.rst`; runs with `taskpolicy -b`.

## Review Focus

- Rows that run north first, or are unevenly spaced: `ValueError`, because the operators assume equal rows from the south.
- A state at rest, where the sum around the pole is 0/0: finite tendencies and finite gradients.
- An odd number of columns, or one that is not twice the rows: budgets still close.
- A state whose shapes don't fit the configuration: `ValueError` naming both.
- A time step beyond the limit, or a layer that runs dry in a run: `ValueError` before the first step, `FloatingPointError` with the step.

---

### Task 1: Operators

**Files:** Create `climt_fv/angular_momentum.py`, `docs/superpowers/specs/evidence/2026-12-25-shallow-water-sphere/golden.py`, `tests/golden/sphere.npz`; Test `tests/test_sphere_operators.py`

**Interfaces (produces):**
- `Rows`, made by `Rows.of(grid, radius, lat_cut)`: `grid, lat_cut, dphi, dlam` (static), `R, dx, dy, area`; `Rows.smooth(q)` is the polar filter for ny rows of cells or ny − 1 inner edges. Build it inside a jitted function, as `CGridMetrics`.
- `u_mass(mass)`, `v_mass(mass)`: mass of the u-cells (…, ny, nx) and v-cells (…, ny − 1, nx).
- `mass_fluxes(mass, u, v, rows) -> (F, G)`: mass per second through the west faces, and through all ny + 1 row edges, 0 at the poles.
- `outflow(F, G)`: net outflow of each cell.
- `advect(mass, u, v, F, G, omega, rows, upwind) -> Advection(angular_momentum, v_momentum, turning, removed)`: rates of mass × angular momentum and of mass × v; the acceleration of v by curvature, rotation and the poles, which the caller filters with the pressure force; the power removed by the upwind part, per cell.
- `push(mass, p, rows) -> (torque, force)`: from a potential p, −M_u ∂p/∂λ and −M_v ∂p/∂φ/r, unfiltered.

- [x] `golden.py`: random states on 10 × 20 and 9 × 15 cells with ground, upwind 0 and 1, the prototype's tendencies; run it once.
- [x] Tests: library tendencies against the fixture (through Task 2's `tendency`); on random mass, winds and radius per level: Σ of the angular-momentum rate = 0; work of all terms + removed = 0 with and without filter and upwind (10⁻¹³ of the sum of sizes); removed > 0 in total for grid-scale winds; levels at once = levels one by one; rejects north-first, uneven rows and fewer than 4.
- [x] Run (fail), implement, run (pass).

### Task 2: Model

**Files:** Create `climt_fv/shallow_water/sphere.py`; Modify `tests/test_import_hygiene.py`; Test `tests/test_sphere_model.py`, `tests/test_sphere_model_jax.py`

**Interfaces (produces):**
- `SphereConfig(rows, columns=None, upwind=1., lat_cut=π/4)`, frozen; `columns=None` is 2 × rows; `.latitudes`, `.latitude_edges`, `.longitudes` (centres), `.grid`.
- `SphereState(h, angular_momentum, v)`: depth; depth of a u-cell × a (m³/s); v on the rows − 1 inner edges. `StepFlux(x, y, removed)`: m³/s through the faces, and m⁵/s³ per cell.
- `from_winds(h, u, v, config, planet)`, `winds(state, config, planet) -> (u, v)`.
- `tendency(state, config, planet, ground=0.) -> (SphereState, StepFlux)`; `step(state, config, planet, dt, ground=0.) -> (state, StepFlux)`.
- `max_stable_dt(state, config, planet, *, safety=0.8)`: √3 / max[(|S u|/dx + |v|/dy) + 2c√(1/dx² + 1/dy²)], dx of the second term at `lat_cut`.
- `run(state, config, planet, dt, nsteps, *, ground=0., save_every=None, check_every=200, snapshot=None)`.
- `energy(...) -> (kinetic, potential)`, `total_angular_momentum(...) -> (of the winds, of the rotation)`, `vorticity(...)` at corners, `potential_enstrophy(...)`.

- [x] Tests: winds round trip; budgets of the tendency on random states (energy + removed = 0; torque = the ground's); depth from the step's flux; rest over a mountain stays at rest and its gradient is finite; steady flow over the poles 16 → 32 → 64 rows, ratio ≥ 1.8, upwind 0 and 1, and 64 → 128; errors of the Review Focus; NumPy = JAX for tendency and run; restart bit for bit; `jax.grad` against a central difference; gradients by radius, rotation, gravity and ground finite.
- [x] Run (fail), implement, run (pass).

### Task 3: Cases and gates

**Files:** Create `climt_fv/shallow_water/cases.py`; Test `tests/test_sphere_gates.py` (`slow`, `gate`)

**Interfaces (produces):** `steady_flow(rows, *, over_the_poles=False, **options)`, `mountain`, `rossby_haurwitz`, `jet(rows, *, bump=True, ...)`, `noise(rows, *, seed=1, ...)`, each `-> Case(config, planet, ground, state)`; `short_waves(u)`; `height_error(h, exact, config) -> (l1, l2, largest)`.

- [x] Tests: the rows of the design's section 6, with its bars; test 5 at 32 and 64 rows for its budgets only, its convergence skipped with the reason "needs 128 rows".
- [x] Run each on its own, one or two at a time.

### Task 4: Page and records

**Files:** Create `docs/shallow_water_sphere.md`; Modify `HISTORY.rst`, `AGENTS.md`, `README.md`

- [x] The page: equations in brief, one runnable example, the table of measured numbers, what does not conserve, limits.
- [x] Full fast suite, flake8, the slow sphere tests; report what fails.
