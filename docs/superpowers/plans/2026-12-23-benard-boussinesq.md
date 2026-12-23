# Rayleigh–Bénard hierarchy, Boussinesq rungs — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Boussinesq convection model in a doubly periodic box, dry and with a dilute condensible, whose energy, heat
and water budgets close exactly for every reconstruction scheme in climt-fv, tested against linear theory, spectral
Nusselt numbers and a published moist onset.

**Architecture:** A new app `climt_fv.benard`. `pressure` removes the divergence exactly; `boussinesq` has one tendency
with switches and carries a ledger of every budget term in its state; `cases` holds initial states and reference values.
Transport comes from the existing `reconstruct`, `limiters` and `flux`; the run loop from `driver`.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8.

**Spec:** `docs/superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md` (§5, §7). **Start from the prototypes** and clean
up, test and improve them: `boussinesq.py` (model; JAX only, two schemes) and `boussinesq_runs.py` (runs), `onset.py` and
`steady.py` (reference values), in `docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/`. The prototypes themselves
stay as they are.

## Global Constraints

- `import climt_fv` loads NumPy only; the wheel stays pure Python; no scipy at runtime (tests may use it).
- One implementation over `xp` (`climt_fv._xp.namespace`), no in-place writes in kernels, float64 on the JAX path
  (`require_x64`).
- Imports point down only: core → models → apps. `benard` is an app. `tests/test_layers.py` must pass.
- `lax.scan` appears only in `climt_fv/driver.py`.
- `tests/test_golden.py` passes after every task. Never regenerate a fixture.
- Configuration is a frozen dataclass (static under jit); parameters and state are NamedTuples of float64 (traced).
- Grid: arrays end in (z, y, x); u and v on western and southern faces, shape (nz, ny, nx); **w has nz + 1 levels, both
  plates included, and is 0 on them; level 0 is at the bottom.**
- Units: depth, free-fall time, temperature difference. ν = √(Pr/Ra), κ = 1/√(Ra Pr).
- flake8 with `max-line-length = 120`, `extend-ignore = E203`. Every public name gets a line in `HISTORY.rst` in the
  same commit.
- Commit messages say what changed in words, never a rung or task number. Work on a branch; never push to `main`.
- Tests: `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …` from the repository root. A test over 5 s is marked
  `slow`; one that needs JAX, `jax`.

## Review Focus

- **Two-dimensional and odd grids** (`ny = 1`, odd `nx`): the FFT must return `nx` columns, and halos wider than the
  axis must wrap correctly. Tests in Tasks 2 and 3.
- **Fluid exactly at rest:** the face value at zero flux must be the mean of the two sides, not one of them, or a
  resting state is pushed upward. Test in Task 1.
- **Hydrostatic runs that outgrow the time step** (w is unbounded there) must stop with an error that names the step and
  says to reduce `dt`, not return NaN. Test in Task 4.
- **Condensation time shorter than the step allows** must raise `ValueError` before stepping. Test in Task 5.
- **A start above saturation everywhere** must rain down to saturation with the water budget closed. Test in Task 5.

---

### Task 1: Face values that match the fluxes

**Files:**
- Modify: `climt_fv/flux.py`, `climt_fv/transport.py`, `climt_fv/__init__.py`, `HISTORY.rst`
- Test: `tests/test_face_values.py`

**Interfaces:**
- Produces: `climt_fv.flux.upwind_value(qL, qR, mass_flux, *, axis=-1, periodic) -> array` on the faces: qR[k−1] where
  the flux is positive, qL[k] where it is negative, their mean where it is 0; exactly 0 on the outer faces of a bounded
  axis.
- Produces: `climt_fv.transport.face_value(q, mass_flux, grid, *, axis, scheme, limiter=None, eps=None, p=2) -> array`:
  pad, `edge_pairs`, `apply_limiter`, `upwind_value`.

- [ ] **Step 1: Write the failing tests**

```python
SCHEMES = ("centred2", "centred4", "upwind1", "upwind3", "upwind5", "weno5z")
GRID = CartesianGrid((8, 6, 10), (.1, .2, .3), (False, True, True))

@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("axis", (-1, -2, -3))
def test_flux_is_mass_flux_times_face_value(scheme, axis):
    rng = np.random.default_rng(0)
    q, U = rng.standard_normal(GRID.shape), rng.standard_normal(GRID.face_shape(axis))
    value = face_value(q, U, GRID, axis=axis, scheme=scheme)
    _, (flux,) = mol_tendency(q, 1.0, (U,), GRID, axes=(axis,), scheme=scheme)
    np.testing.assert_allclose(value * U, flux, rtol=1e-13, atol=1e-15)

def test_no_flux_takes_the_mean():
    q = np.random.default_rng(1).standard_normal(GRID.shape)
    value = face_value(q, np.zeros(GRID.face_shape(-1)), GRID, axis=-1, scheme="upwind1")
    np.testing.assert_allclose(value, .5 * (q + np.roll(q, 1, -1)), rtol=1e-15)

def test_walls_have_no_face_value():
    value = face_value(np.ones(GRID.shape), np.ones(GRID.face_shape(-3)), GRID, axis=-3, scheme="upwind3")
    assert np.all(value[[0, -1]] == 0) and np.allclose(value[1:-1], 1)
```

- [ ] **Step 2: Run** `pytest tests/test_face_values.py -v`. Expected: FAIL, `cannot import name 'face_value'`.
- [ ] **Step 3: Implement.** Leave `upwind_flux` untouched. Move the pad–reconstruct–limit lines of `mol_tendency` into
  `transport._limited_edges(q, grid, axis, scheme, limiter, eps, p) -> (qL, qR)` and call it from both, so that there is
  one copy. Export both new names from `climt_fv`.
- [ ] **Step 4: Run** `pytest tests/test_face_values.py tests/test_mol.py tests/test_golden.py tests/test_layers.py -q`.
  Expected: all pass.
- [ ] **Step 5: Commit** `feat(transport): face values that match the upwind fluxes`

### Task 2: Removing the divergence

**Files:**
- Create: `climt_fv/benard/__init__.py`, `climt_fv/benard/config.py`, `climt_fv/benard/pressure.py`
- Modify: `tests/test_layers.py` (add `"benard"` to the apps in `LAYERS`)
- Test: `tests/test_benard_pressure.py`

**Interfaces:**
- Produces: `BoussinesqConfig(shape, size=(1.0, 1.0), hydrostatic=False, scalar_scheme="upwind3",
  momentum_scheme="upwind3", limiter=None, moist=False, lower="plate", slip=(False, False))`, frozen. `shape` = (nz, ny,
  nx); `size` = lengths in x and y over the depth; `lower` ∈ {"plate", "bulk"}; `slip` = free-slip lower, upper plate.
  Property `spacing` = (dz, dy, dx). `__post_init__` raises `ValueError` naming the field for unknown schemes or values.
- Produces: `pressure.divergence(u, v, w, config)`; `pressure.project(u, v, w, config) -> (u, v, w)`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("shape", ((8, 6, 10), (8, 1, 9), (5, 7, 1)))
@pytest.mark.parametrize("hydrostatic", (False, True))
def test_projection_leaves_no_divergence(shape, hydrostatic):
    config = BoussinesqConfig(shape, size=(2., 1.5), hydrostatic=hydrostatic)
    u, v, w = random_wind(shape)                       # standard normal; w is 0 on the plates
    out = project(u, v, w, config)
    assert np.max(abs(divergence(*out, config))) < 1e-12
    assert np.all(out[2][[0, -1]] == 0) or hydrostatic and np.max(abs(out[2][-1])) < 1e-13
    for a, b in zip(project(*out, config), out):       # nothing left to remove
        np.testing.assert_allclose(a, b, atol=1e-12)

def test_pressure_does_no_work():
    config = BoussinesqConfig((8, 6, 10))
    wind, target = random_wind(config.shape), project(*random_wind(config.shape, seed=1), config)
    removed = [a - b for a, b in zip(wind, project(*wind, config))]
    work = sum(np.sum(r * t) for r, t in zip(removed, target))
    assert abs(work) < 1e-12 * sum(np.sum(abs(r * t)) for r, t in zip(removed, target))
```

- [ ] **Step 2: Run** `pytest tests/test_benard_pressure.py -v`. Expected: FAIL, no module `climt_fv.benard`.
- [ ] **Step 3: Implement.** Solve ∇²φ = ∇·(u, v, w) for the *discrete* second differences, then subtract ∇φ. In x, y:
  `rfft2`/`irfft2` with `s=(ny, nx)` and eigenvalues (2 − 2cos(2πj/n))/d². In z: multiply by the orthonormal cosine
  matrix c_mk = √(2/nz) cos(πm(k + ½)/nz) (row 0 divided by √2), eigenvalues (2 − 2cos(πm/nz))/dz². Set the mean mode to
  0. Hydrostatic: one 2-D solve for the column-mean divergence, then w from continuity upward from the lower plate.
  Build the eigenvalues with NumPy from the static config.
- [ ] **Step 4: Run** `pytest tests/test_benard_pressure.py tests/test_layers.py tests/test_import_hygiene.py -q`.
  Expected: pass.
- [ ] **Step 5: Commit** `feat(benard): exact pressure projection in a doubly periodic box`

### Task 3: The dry tendency and its budgets

**Files:**
- Create: `climt_fv/benard/boussinesq.py`
- Test: `tests/test_benard_dry.py`, `tests/test_benard_jax.py`

**Interfaces:**
- Consumes: `transport.face_value`, `flux.flux_divergence`, `pressure.project`.
- Produces: `BoussinesqParams(ra, pr=1., b_lower=.5, b_upper=-.5, q_lower=0., q_upper=0., gamma=0., alpha=0., beta=0.,
  tau=.05, exchange=0.)`.
- Produces: `BoussinesqLedger(heat_lower, heat_upper, vapour_lower, vapour_upper, rain, work, friction, scheme_loss,
  potential_source)`: time integrals of box means; fluxes are per unit plate area, positive upward. `potential_source` =
  −mean(z · every tendency of b except advection): what diffusion, the plates and rain do to the potential energy.
- Produces: `BoussinesqState(u, v, w, b, q, ledger)`.
- Produces: `tendency(state, config, params) -> BoussinesqState` (divergence already removed; its `ledger` holds the
  present values of the terms); `kinetic_energy(state, config)`, `potential_energy(state, config)` (−mean of b z), box
  means.

- [ ] **Step 1: Write the failing tests** (`random_state` = projected noise in the wind, noise in b, zero q and ledger)

```python
@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("scheme", SCHEMES)            # as in tests/test_face_values.py
def test_energy_closes(scheme, hydrostatic):
    config = BoussinesqConfig((8, 6, 10), hydrostatic=hydrostatic, scalar_scheme=scheme, momentum_scheme=scheme)
    state, params = random_state(config), BoussinesqParams(ra=1e4)
    rate = tendency(state, config, params)
    kinetic = sum(np.mean(a * da) for a, da in ((state.u, rate.u), (state.v, rate.v)))
    if not hydrostatic:
        kinetic += np.sum(state.w * rate.w) / state.b.size
    terms = rate.ledger
    assert abs(kinetic - (terms.work - terms.friction - terms.scheme_loss)) < 1e-13 * abs(terms.work) + 1e-14

def test_buoyancy_work_is_the_potential_energy_lost():          # for every scheme, as above; kappa made negligible
    params = BoussinesqParams(ra=1e30)
    ...
    assert abs(potential_energy_rate + rate.ledger.work) < 1e-12 * abs(rate.ledger.work)

def test_second_order_centred_faces_lose_nothing():
    assert abs(rate.ledger.scheme_loss) < 1e-14                  # scheme "centred2", both models

def test_upwind_faces_dissipate():
    assert rate.ledger.scheme_loss > 0                           # upwind1, 3, 5 and weno5z; noise only: in smooth flow either sign

def test_heat_changes_only_through_the_plates():
    assert abs(np.mean(rate.b) - (rate.ledger.heat_lower - rate.ledger.heat_upper)) < 1e-13

def test_plane_of_symmetry():
    """Swapping x and y swaps u and v: no direction is preferred."""
```

  `potential_energy_rate` = −mean(rate.b · z) with z the heights of the centres. The symmetry test transposes a (8, 6,
  6) state on a square box and compares to 1e-13. In `tests/test_benard_jax.py` (marker `jax`): NumPy and JAX tendencies
  agree to rtol 1e-12, for `(8, 6, 10)` and `(8, 1, 9)` with "upwind5".

- [ ] **Step 2: Run** `pytest tests/test_benard_dry.py -v`. Expected: FAIL, `cannot import name 'tendency'`.
- [ ] **Step 3: Implement `tendency`.** Points the tests do not settle:
  - Momentum in flux form on each component's own cells, fluxes averaged from (u, v, w) to their faces. For w use
    `CartesianGrid((nz + 1, ny, nx), …)` for x and y, and in z treat its nz + 1 levels as cells, with the flux ½(w_k +
    w_(k+1)) at centres and 0 outside; then set its tendency to 0 on the plates.
  - **The force on w (or dp/dz, if hydrostatic) is `face_value` of b with the flux w, the same array that multiplies w
    in b's flux.**
  - `scheme_loss` = −Σ(velocity · advective tendency), kept with its sign (spec §8); `friction` = −Σ(velocity · viscous
    tendency); `work` = Σ w ·
    b_face; all over nz·ny·nx.
  - Viscosity and diffusion second order; at a plate the value sits half a cell away; free-slip means no flux.
  - Hydrostatic pressure from dp/dz = b_face, upward; w's tendency from the tendencies of u and v through `project`.
- [ ] **Step 4: Run** `pytest tests/test_benard_dry.py tests/test_benard_jax.py -q`. Expected: pass.
- [ ] **Step 5: Commit** `feat(benard): dry Boussinesq tendency with closed energy and heat budgets`

### Task 4: Time stepping, the run and the dry references

**Files:**
- Modify: `climt_fv/benard/boussinesq.py`, `climt_fv/benard/__init__.py`
- Create: `climt_fv/benard/cases.py`
- Test: `tests/test_benard_runs.py`, `tests/test_benard_gates.py`

**Interfaces:**
- Produces: `step(state, config, params, dt) -> state`: `ws_rk3` on the whole state, ledger included. `run(state,
  config, params, dt, nsteps, *, save_every=None, check_every=200) -> RunResult`.
- Produces: `max_stable_dt(config, params, speed=1.0, safety=0.8)` = safety × min(1.4/(speed·(1/dx + 1/dy + 1/dz)),
  2.5/(4·max(ν, κ)·(1/dx² + 1/dy² + 1/dz²)), 2.5τ if moist); an axis with one cell drops out.
- Produces: `budget(before, after, config, params, time) -> dict` with `unexplained_energy` = Δ(kinetic + potential) +
  ∫(friction + scheme_loss − potential_source), `unexplained_heat`, `nusselt_lower`, `nusselt_upper`, `nusselt_work` = 1
  + ⟨work⟩/κ, `nusselt_friction` = 1 + ⟨friction⟩/κ (means from ledger differences over `time`).
- Produces: `cases.rolls(ra, pr=1., wavenumber=2 * pi, levels=32, hydrostatic=False, scheme="centred2") -> (config,
  params, state)`: two-dimensional, one wave across the box, nx = the cell count nearest to square cells, start
  amplitude 0.1; `cases.box(ra, pr=1., cells=24, aspect=2, hydrostatic=False, scheme="upwind3", seed=0)`, `aspect` × `cells` columns each way: noise of 0.05
  in b. `cases.REFERENCES`: the table below, each with its source.

| Key | Value |
|---|---|
| `growth_full`, `growth_hydrostatic` (Ra 1e4, Pr 1, k 2π, no-slip) | 0.33756, 1.18668 |
| `nusselt_air` (Pr 0.71, k 3.117; Ra 5e3, 1e4, 5e4) | 2.110260, 2.652502, 4.1577 |
| `nusselt_full` (Ra 1e4, Pr 1, k 2π), `nusselt_hydrostatic` (Ra 2e3) | 2.265632, 1.612376 |
| `critical_cube_full`, `critical_cube_hydrostatic` (no-slip, k 2π) | 3784.341, 1236.496 |

- [ ] **Step 1: Write the failing tests**

```python
def test_heat_budget_closes_over_a_run():                        # box(1e5, cells=12), 200 steps
    assert abs(budget(...)["unexplained_heat"]) < 1e-13

@pytest.mark.parametrize("hydrostatic", (False, True))
def test_energy_error_is_time_stepping(hydrostatic):             # box(1e5, cells=12) to t = 25; then ra=1e30 for 0.5 at dt = .005, .0025
    assert abs(error[1]) < abs(error[0]) / 2.5 or abs(error[1]) < 1e-9

def test_divergence_does_not_grow():                             # 2000 steps
    assert np.max(abs(divergence(...))) < 1e-11

def test_a_step_above_the_limit_is_refused():                    # dt = 1.5 * max_stable_dt(config, params, safety=1.0)
    with pytest.raises(ValueError, match="dt"): ...

def test_a_run_that_outgrows_its_step_says_so():                 # hydrostatic box, wind scaled so that |w| dt/dz = 3
    with pytest.raises(FloatingPointError, match=r"step 0.*dt"): ...
```

  `tests/test_benard_gates.py` (markers `slow`, `jax`):

```python
def test_growth_rates_match_linear_theory():      # 32 x 32, amplitude 1e-6, rate from t = 5 to 6
    assert abs(rate / reference - 1) < 0.01       # both models
def test_nusselt_number_converges():              # rolls(1e4, .71, 3.117) at 16 and 32 levels, 120 time units
    extrapolated = fine + (fine - coarse) / 3
    assert abs(extrapolated / 2.652502 - 1) < 1e-3
def test_the_three_nusselt_numbers_agree():       # steady centred2 rolls
    assert abs(work / lower - 1) < 1e-6 and abs(friction / lower - 1) < 1e-6
def test_upwind_faces_open_the_gap_they_dissipate():   # steady upwind3 rolls, 16 levels
    assert abs((work - friction) * kappa - scheme_loss) < 1e-6 * abs(scheme_loss)
def test_no_convection_below_onset():             # rolls(3600) decays, rolls(4000) grows, 32 levels
```

- [ ] **Step 2: Run** `pytest tests/test_benard_runs.py -v`. Expected: FAIL, no `run`.
- [ ] **Step 3: Implement.** `run` raises `ValueError` if `dt > max_stable_dt(config, params, safety=1.0)`; the guard
  raises `FloatingPointError("step n: … reduce dt …")` when a field is not finite or when the largest |w|·dt/dz exceeds
  1.4. `config` is static, `params` traced.
- [ ] **Step 4: Negative control.** Add to the gates a test that recomputes `work` with the plain mean of b on "upwind3"
  faces (in the test, from the state) and asserts that it differs from the potential energy lost by more than 1e-3 of
  the work, in the same state where the model's own `work` agrees to 1e-12.
- [ ] **Step 5: Run** `pytest tests/test_benard_runs.py tests/test_benard_gates.py -q`. Expected: pass, in under two
  minutes.
- [ ] **Step 6: Commit** `feat(benard): dry convection runs, checked against linear theory and spectral Nusselt numbers`

### Task 5: The dilute condensible and the surface flux

**Files:**
- Modify: `climt_fv/benard/boussinesq.py`, `climt_fv/benard/cases.py`
- Test: `tests/test_benard_moist.py`; extend `tests/test_benard_jax.py`

**Interfaces:**
- Consumes: the state, parameters and ledger of Task 3 (their moist fields already exist).
- Produces: `saturation(b, config, params)` = exp(α(b − βz)) at centres. With `config.moist`: rain = max(q − q_s, 0)/τ;
  b gains γ·rain. With `config.lower == "bulk"`: plate fluxes of b and q become `exchange`·(plate value − lowest level).
- Produces: `cases.rainy(ra, gamma, beta=1.2, alpha=3., tau=.05, levels=24, aspect=4, slip=(False, False),
  lower="plate", scheme="upwind3", wavenumber=None) -> (config, params, state)`: b plates 0 and β − 1, q plates 1 and
  e^(−α), start from the lines between the plates with q capped at saturation; `wavenumber` sets the box length to one
  wave. `REFERENCES["moist_critical_ra"] = 1.56e4` (α 3, γ 0.19, β 1.1, k 2.68, τ 1e-3, lower plate no-slip, upper
  free-slip; Oishi & Brown 2025, §4.1).

- [ ] **Step 1: Write the failing tests**

```python
def test_water_and_static_energy_close():         # rainy(2e6, .38), every scheme, plate and bulk, 200 steps
    assert abs(d_mean_q - (vapour_lower - vapour_upper - rain)) < 1e-13
    assert abs(d_mean_m - (heat_lower - heat_upper + gamma * (vapour_lower - vapour_upper))) < 1e-13     # m = b + gamma q
def test_no_moisture_is_the_dry_model():          # moist=True with q = 0, q plates 0, alpha 0, so q_s = 1: b, u, w equal the dry run's exactly
def test_condensation_time_limits_the_step():     # dt = 3 * tau
    with pytest.raises(ValueError, match="tau"): ...
def test_supersaturated_start_rains_out():        # q = 1.5 q_s everywhere, no diffusion to speak of (ra 1e12), 10 tau
    assert np.max(q / q_s) < 1.01 and water_budget_closes
def test_rest_state_is_a_straight_line():         # slow: rainy(1e3, .19) with one column, 32 levels, t = 400
    assert np.max(abs(b + .19 * q - line)) < 1e-10
def test_moist_onset_matches_the_published_one(): # slow, jax: 24 levels, tau 1e-3, growth at Ra 1.4e4 and 1.8e4, interpolated to zero
    assert abs(critical / 1.56e4 - 1) < 0.02
def test_published_case_is_stable_as_printed():   # slow, jax: rainy(2e6, .19) dies out, rainy(2e6, .38) convects, 250 time units
```

  For the onset: spin the single column up to rest, spread it over the box, add 1e-8 of one wave in b, and measure the
  growth from t = 50 to 60 at dt = 2e-3 (prototype: `boussinesq_runs.py moist_onset`).

- [ ] **Step 2: Run** `pytest tests/test_benard_moist.py -v -m "not slow"`. Expected: FAIL.
- [ ] **Step 3: Implement**, all inside `tendency`; no second code path. The docstring says that q is dilute: it has no
  weight and no heat capacity.
- [ ] **Step 4: Run** `pytest tests/test_benard_moist.py tests/test_benard_jax.py -q`. Expected: pass.
- [ ] **Step 5: Commit** `feat(benard): a dilute condensible with rain and a bulk surface flux`

### Task 6: The stress-test script and its page

**Files:**
- Create: `scripts/experiments/benard_stress_test.py`, `docs/benard_hierarchy.md`
- Modify: `HISTORY.rst`, `tests/test_docs.py` only if the page needs a skip rule
- Test: `tests/test_benard_stress_script.py`

**Interfaces:**
- Produces: `benard_stress_test.py --rung boussinesq-dry|boussinesq-dilute --scheme NAME [--limiter monotone]
  [--hydrostatic] [--cells 24] [--quick]`, one run per call, appending one JSON line to
  `debug_data/benard/results.jsonl` with: the arguments, `nusselt_lower`, `nusselt_work`, `nusselt_friction`,
  `scheme_over_friction`, `unexplained_energy` at dt and at dt/2 (each over the last 5 time units, from the same state),
  `unexplained_heat`, `unexplained_water`, `min_q`, `seconds`. `--table` prints all lines as one Markdown table. The box
  rungs are added by the second plan.

- [ ] **Step 1: Write the failing test:** `--quick` (8³, 20 steps) for both rungs exits 0 and writes a line in which
  `unexplained_heat` is below 1e-12.
- [ ] **Step 2: Implement.** Ra = 10⁶ for the dry box; Ra = 2×10⁶, γ = 0.38 for the moist one; 40 time units of
  spin-up, 40 of averages.
- [ ] **Step 3: Produce the table** for schemes centred2, centred4, upwind3, upwind5, weno5z and upwind3 with the
  monotone limiter, hydrostatic or not, both rungs: 24 runs of one to two minutes, at most three at a time.
- [ ] **Step 4: Write `docs/benard_hierarchy.md`:** the laws of the spec's §3, the table (`scheme_over_friction` with
  its sign) with one sentence on what it says about each scheme, one runnable example, and what is not shown. Report a
  failed run as failed.
- [ ] **Step 5: Run** the fast suite and flake8. Expected: pass.
- [ ] **Step 6: Commit** `feat(benard): stress-test table for the Boussinesq rungs`
