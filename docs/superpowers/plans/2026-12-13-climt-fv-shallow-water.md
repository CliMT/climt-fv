# Rotating shallow water and the wind-driven gyre notebook — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A validated one-layer rotating shallow-water core in climt-fv (Cartesian β-plane, closed basin, NumPy and JAX) and a Colab notebook in which students spin up Stommel, Munk, no-β and nonlinear gyres.

**Architecture:** A `climt_fv/shallow_water/` package: parameters and C-grid geometry, operators (mass fluxes, Bernoulli gradient, corner vorticity with wall rules, Sadourny PV flux, vector-invariant viscosity), a model (tendency, SSP-RK3 step from `climt_fv.integrate`, a `run` loop that uses `jax.lax.scan` for JAX inputs) and diagnostics. Validation is pytest against analytic solutions. The notebook lives in `~/github/physical_oceanography` and only sets parameters, calls `run` and plots.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX (x64, CPU), pytest; test-only SciPy (sparse solve) and SymPy (manufactured-solution forcing); nbformat + nbclient for the notebook. Conda env `climt`, `PYTHONPATH=$PWD` in the worktree.

**Spec:** `docs/superpowers/specs/2026-12-13-climt-fv-shallow-water-design.md` (approved 2026-12-13). Read it before Task 1.

## Global Constraints

- One implementation over `xp` (`climt_fv._xp.namespace`); `import climt_fv` must not import jax, scipy or numba (`tests/test_import_hygiene.py` stays green).
- JAX runs in x64 (`require_x64` is called by `namespace`); JAX test files start with `jax = pytest.importorskip("jax")` and `pytestmark = pytest.mark.jax`; long tests also get `pytest.mark.slow`.
- Grid convention: face k lies between cells k − 1 and k on every axis; h (ny, nx) at centres, u on x-faces, v on y-faces, ζ and q at corners. Bounded axes have n + 1 faces, periodic axes n.
- Notation and signs follow Vallis (2017) ch. 19: u = −∂ψ/∂y, v = ∂ψ/∂x; δ_S = r/β, δ_M = (A/β)^{1/3}, δ_I = (U/β)^{1/2}.
- f = f₀ + β(y − L_y/2) (reference latitude at mid-basin); wind τ_x = −τ₀ cos(πy/L_y) ("single"), −τ₀ cos(2πy/L_y) ("double"), τ_y = 0.
- Library defaults are the notebook's physical values: L_x = L_y = 2000 km, nx = ny = 100, f₀ = 1e-4 s⁻¹, β = 2e-11 m⁻¹ s⁻¹, g′ = 0.02 m s⁻², H = 500 m, ρ₀ = 1025 kg m⁻³, τ₀ = 0.1 N m⁻², r = 2e-6 s⁻¹, A = 2e4 m² s⁻¹, walls "no-slip", linear, PV scheme "energy".
- Every convergence/validation test docstring records the measured numbers (climt-fv practice); bars are set from measurements, orders ≥ 1.8 unless a task says otherwise.
- Paper equations cited in code comments are checked against the original papers in Zotero first (Sadourny 1975; Arakawa & Lamb 1977; Stommel 1948; Munk 1950; Gill 1982; Fofonoff 1954).
- Notebook budget: each experiment ≤ 60 s on Colab free CPU after compilation, first compilation ≤ 30 s; boundary layers ≥ 3 cells (defaults ~5 cells).
- Commit after every task on branch `feature/shallow-water` (climt-fv worktree `~/github/climt-fv-shallow-water`) or `feature/gyre-notebook` (physical_oceanography). Never push: pushing climt-fv public is Joy's step (Task 11).

## Review Focus

1. A strong nonlinear run that drives h to ≤ 0 or NaN must stop with an error naming the step, not hand back NaN fields that plot as blank panels (test in Task 3).
2. A Δt above the stability limit (a student editing `dt`) must raise `ValueError` before stepping (test in Task 3).
3. β = 0, r = 0 or A = 0 must give infinite or undefined widths and a warning, never `ZeroDivisionError` (test in Task 5).
4. Changing a parameter between two JAX runs must give the second parameter set's result, never a stale compiled function's (test in Task 8).
5. Non-square basins (nx ≠ ny, L_x ≠ L_y) must not transpose anything (tests in Tasks 1 and 7).

---

## File structure

climt-fv (`~/github/climt-fv-shallow-water`):

| File | Responsibility |
|---|---|
| `climt_fv/shallow_water/__init__.py` | Public names: `SWParams`, `SWState`, `geometry`, `rest_state`, `tendency`, `step`, `run`, `max_stable_dt`, diagnostics |
| `climt_fv/shallow_water/params.py` | `SWParams` (frozen dataclass, validated), `SWState`, `SWGeometry`, `geometry`, `rest_state` |
| `climt_fv/shallow_water/operators.py` | C-grid averages, mass fluxes, Bernoulli, corner vorticity, PV flux, viscosity |
| `climt_fv/shallow_water/model.py` | `tendency`, `step`, `run`, `RunResult`, `max_stable_dt`, guards |
| `climt_fv/shallow_water/diagnostics.py` | ψ, widths, Sverdrup transport, energy, enstrophy, mass, `resolution_warnings` |
| `tests/sw_reference.py` | Analytic and reference solutions (dispersion, Kelvin, Rossby, Stommel, Munk) |
| `tests/test_sw_params.py`, `test_sw_operators.py`, `test_sw_model.py`, `test_sw_model_jax.py`, `test_sw_waves.py`, `test_sw_gyres.py`, `test_sw_nonlinear.py` | Tests per task |
| `scripts/sw_benchmark.py` | Step time and compile time at the teaching configuration |
| `pyproject.toml` | `test` extra gains `scipy`, `sympy` |

physical_oceanography (`~/github/physical_oceanography`, branch `feature/gyre-notebook`):

| File | Responsibility |
|---|---|
| `notebooks/build_01_wind_driven_gyre.py` | Generates the notebook with nbformat (the reviewable source) |
| `notebooks/01_wind_driven_gyre.ipynb` | Generated notebook |
| `notebooks/data/*.npz` | Stored spun-up states (only if Task 8 measures > 60 s from rest) |
| `scripts/make_spunup_states.py` | Produces those states |
| `README.md` | Open-in-Colab link, what the notebook needs |

---

## Phase A — core and the must-pass gate (spec §6.5)

### Task 1: Parameters, state and C-grid geometry

**Files:**
- Create: `climt_fv/shallow_water/__init__.py`, `climt_fv/shallow_water/params.py`
- Test: `tests/test_sw_params.py`

**Interfaces:**
- Produces:
  - `SWParams` — `@dataclass(frozen=True)` (hashable, used as a static JAX argument), fields with the Global-Constraints defaults: `Lx, Ly, nx, ny, periodic_x=False, periodic_y=False, f0, beta, gprime, H, rho0, tau0, wind="single", r, A, walls="no-slip", nonlinear=False, pv_scheme="energy"`. `__post_init__` raises `ValueError` for: `wind` ∉ {"single", "double", "none"}, `walls` ∉ {"no-slip", "free-slip"}, `pv_scheme` ∉ {"energy", "enstrophy"}, any of `H, gprime, Lx, Ly` ≤ 0, `nx` or `ny` < 4, negative `r` or `A`, `periodic_y` with `beta != 0`.
  - `SWState(NamedTuple)`: `u` (ny, nxu), `v` (nyv, nx), `h` (ny, nx), with nxu = nx + (0 if periodic_x else 1), nyv = ny + (0 if periodic_y else 1).
  - `SWGeometry(NamedTuple)`: `dx, dy`; coordinates `x_c (nx,), y_c (ny,), x_f (nxu,), y_f (nyv,)` (faces at k·dx, centres at (k + ½)·dx); `f_u (ny, 1)`, `f_v (nyv, 1)`, `f_q (nyv, 1)` (f at the rows of u, v and corners); `tau_u (ny, 1)` (τ_x at u rows); `wall_u (nxu,) bool`, `wall_v (nyv,) bool` (True on wall faces); `grid` (`CartesianGrid((ny, nx), (dy, dx), (periodic_y, periodic_x))`).
  - `geometry(p: SWParams) -> SWGeometry`; `rest_state(p: SWParams, xp=np) -> SWState` (u = v = 0, h = H).

- [ ] **Step 1: Write the failing tests** in `tests/test_sw_params.py`:
  - `test_shapes_all_topologies`: for (periodic_x, periodic_y) in {(F,F), (T,F), (T,T) with beta=0} and nx=12, ny=8: `rest_state` shapes are as above; `geometry(p).grid.face_shape(-1) == state.u.shape`, `face_shape(-2) == state.v.shape`.
  - `test_coordinates_and_f`: `x_f[0] == 0`, `x_f[-1] == Lx` (bounded), `x_c == (arange(nx) + 0.5)·dx`; `f_v[:, 0] == f0 + beta·(y_f − Ly/2)`.
  - `test_wind_profiles`: single: `tau_u[0] ≈ −tau0·cos(π·y_c[0]/Ly)`; double uses 2π; none is 0.
  - `test_non_square`: nx=30, ny=20, Lx=3e6, Ly=1e6 → dx = 1e5, dy = 5e4, shapes (20, 31), (21, 30).
  - `test_invalid_params` (parametrised over each rule above) raises `ValueError`.
  - `test_params_hashable`: `hash(SWParams()) == hash(SWParams())`.
- [ ] **Step 2: Run** `PYTHONPATH=$PWD conda run -n climt python -m pytest tests/test_sw_params.py -q` — expect ImportError.
- [ ] **Step 3: Implement** `params.py` and export the names from `__init__.py` (do not import `shallow_water` from `climt_fv/__init__.py`; users import `climt_fv.shallow_water`).
- [ ] **Step 4: Run** the tests — all pass; also `tests/test_import_hygiene.py`.
- [ ] **Step 5: Commit** `feat(sw): parameters, state and C-grid geometry`.

### Task 2: Operators

**Files:**
- Create: `climt_fv/shallow_water/operators.py`
- Test: `tests/test_sw_operators.py`

**Interfaces:**
- Consumes: `SWParams`, `SWState`, `SWGeometry` (Task 1); `climt_fv.flux.flux_divergence(F, axis=, periodic=)`.
- Produces (all `xp`-generic, arrays in → arrays out):
  - `h_at_u(h, p)`, `h_at_v(h, p)` — two-point averages to faces (wall faces: the one adjacent cell); `h_at_q(h, p)` — four-point average to corners, using only cells that exist (two on a wall, one in a basin corner).
  - `mass_fluxes(state, p) -> (U, V)` — U = h_u·u, V = h_v·v; with `p.nonlinear == False`, h_u = h_v = H.
  - `divergence(U, V, p, g) -> (ny, nx)` — `flux_divergence(U, axis=-1)/dx + flux_divergence(V, axis=-2)/dy`.
  - `corner_vorticity(u, v, p, g) -> (nyv, nxu)` — ∂v/∂x − ∂u/∂y at corners; wall rule below.
  - `bernoulli(state, p) -> (ny, nx)` — g′h + ½(avg_x(u²) + avg_y(v²)) when nonlinear, g′h when linear.
  - `pv_flux(q, U, V, p) -> (Cu, Cv)` — the PV-flux term on u and v faces, scheme below.
  - `viscous(u, v, p, g) -> (Vu, Vv)` — A∇²u = A(∂D/∂x − ∂ζ/∂y), A(∂D/∂y + ∂ζ/∂x), D = ∂u/∂x + ∂v/∂y at centres, ζ from `corner_vorticity`.

**Wall rule for corner vorticity** (spec §4.1). On a wall corner the derivative of the tangential velocity across the wall uses a ghost value: **free-slip** sets ζ = 0 on every wall corner; **no-slip** mirrors the tangential velocity with opposite sign, so on the west wall ∂v/∂x = 2·v[:, 0]/dx, east −2·v[:, −1]/dx, south ∂u/∂y = 2·u[0, :]/dy, north −2·u[−1, :]/dy. Normal velocities on walls are 0, so the other term of ζ on a wall corner is computed from face values as in the interior.

**PV flux** (Sadourny 1975; spec §4.3), with q = (f_q + ζ)/h_q when nonlinear and q = f_q/H when linear, and overbars two-point averages (Ū^y: U averaged in y to corners; zero across walls where the face does not exist):

```
energy:    Cu = + avg_y( q · avg_x(V) )        Cv = − avg_x( q · avg_y(U) )
enstrophy: Cu = + avg_y(q) · avg_y(avg_x(V))   Cv = − avg_x(q) · avg_x(avg_y(U))
```
(check these against Sadourny's equations before citing them; the tests below decide.)

- [ ] **Step 1: Write the failing tests** in `tests/test_sw_operators.py` (NumPy only):
  - `test_divergence_of_uniform_flux_periodic_is_zero`; `test_divergence_closed_basin_sums_to_zero` (random U, V with walls zeroed: Σ divergence·dx·dy = 0 to 1e-12 relative).
  - `test_corner_vorticity_solid_body`: u = −Ω(y − y₀), v = Ω(x − x₀) sampled on faces, doubly periodic interior corners → 2Ω to 1e-12.
  - `test_no_slip_wall_vorticity`: u = 0, v = 1 on the column next to the west wall → ζ on west-wall corners = 2/dx; free-slip → 0.
  - `test_energy_pv_flux_does_no_work`: random fields, closed basin, nonlinear and linear: Σ(U·Cu)·dx·dy + Σ(V·Cv)·dx·dy = 0 to 1e-12 relative to Σ|U·Cu|. (Sadourny's energy scheme: the PV flux does no work.)
  - `test_fplane_coriolis_fourier_factor`: doubly periodic, linear, f-plane, u = 0, v = cos(k·x_c + l·y_f) on v-faces → `Cu` at u-faces (x_f, y_c) equals f₀·cos(kΔx/2)·cos(lΔy/2)·cos(k·x_f + l·y_c) to 1e-12 (the four-point average's factor; with linear q = f/H and V = Hv the H cancels).
  - `test_viscous_exact_for_quadratics`: interior faces, u = a x² + b y², v = 0 → Vu = 2A(a + b) to 1e-10.
  - `test_bernoulli_linear_drops_kinetic`.
- [ ] **Step 2: Run** them — fail on import.
- [ ] **Step 3: Implement** `operators.py`, citing Sadourny (1975) equation numbers in the docstrings.
- [ ] **Step 4: Run** — pass.
- [ ] **Step 5: Commit** `feat(sw): C-grid operators (Sadourny PV flux, wall vorticity, viscosity)`.

### Task 3: Model — tendency, step, run (NumPy and JAX), stability and guards

**Files:**
- Create: `climt_fv/shallow_water/model.py`
- Test: `tests/test_sw_model.py`, `tests/test_sw_model_jax.py`

**Interfaces:**
- Consumes: Tasks 1–2; `climt_fv.integrate.ssp_rk3(state, rhs, dt) -> (new_state, step_flux)` where `rhs(state) -> (tendency, flux)`.
- Produces:
  - `tendency(state, p, t=0.0, forcing=None) -> (SWState, (U, V))`: du/dt = Cu − ∂B/∂x + tau_u/(ρ₀·h_u) − r u + Vu (H in place of h_u when linear), dv/dt likewise without wind, dh/dt = −divergence(U, V); tendencies on wall faces set to 0; `forcing(t) -> SWState` added if given (manufactured solutions).
  - `step(state, p, dt, t=0.0, forcing=None) -> (SWState, (U, V))`: one SSP-RK3 step; the time-dependence trick: integrate the pytree `(state, t)` with rhs `(tendency(...), 1.0)` so the RK3 stages see t, t + dt, t + dt/2. The returned flux is the RK3 step flux, so h_new = h − dt·divergence(step flux) exactly.
  - `RunResult(NamedTuple)`: `state`, `snapshots` (SWState with a leading time axis, or None), `flux` (step flux of the last step), `t` (final time).
  - `run(state, p, dt, nsteps, *, save_every=None, forcing=None, check_every=200) -> RunResult`: NumPy inputs → Python loop; JAX inputs → `jax.jit` of a `lax.scan` over chunks of `check_every` steps with `p` static, host check between chunks. Before stepping: `ValueError` if `dt > max_stable_dt(p, safety=1.0)`. After each chunk: `FloatingPointError(f"step {n}: ...")` if any field is non-finite or min(h) ≤ 0. jax is imported inside `run` only.
  - `max_stable_dt(p, safety=0.9) -> float`: safety × min(√3/ω_max, 2.51/(r + 4A(1/dx² + 1/dy²))) with ω_max = sqrt(f_max² + 4g′H(1/dx² + 1/dy²)), f_max = max |f| over the basin (RK3's imaginary-axis and real-axis limits; the nonlinear advective limit is left to the h/NaN guard).

- [ ] **Step 1: Write the failing tests** (`tests/test_sw_model.py`):
  - `test_rest_stays_at_rest`: no wind, β ≠ 0, 50 steps → u, v exactly 0, h exactly H.
  - `test_wall_faces_stay_zero` and `test_mass_conserved`: default params, nonlinear and linear, 200 steps at `max_stable_dt(p)`: u on x-walls and v on y-walls exactly 0; |Σh − Σh₀|/Σh₀ < 1e-13.
  - `test_step_flux_closes_continuity`: h_new − h equals −dt·divergence(step flux) to 1e-13.
  - `test_dt_too_large_raises`: `run(..., dt=1.1·max_stable_dt(p, safety=1.0))` raises `ValueError`.
  - `test_thin_layer_raises` (Review Focus 1): nonlinear, H = 5 m, τ₀ = 2 N m⁻² → `run` raises `FloatingPointError` whose message contains "step".
  - `test_forcing_sees_stage_times`: rest state, no wind, a forcing whose h-tendency is cos(ωt), ω = 2π/86400 s⁻¹ → after one step of Δt = 3600 s, h − H = sin(ωΔt)/ω to within (ωΔt)⁴/ω (RK3 local error).
- [ ] **Step 2: Write the failing JAX tests** (`tests/test_sw_model_jax.py`, header per Global Constraints):
  - `test_tendency_parity`: `numpy_vs_jax(tendency, (state,), {"p": p})` on a random state for linear/nonlinear × no-slip/free-slip (`tests.helpers.numpy_vs_jax` binds static kwargs with `functools.partial`).
  - `test_run_parity`: 30 steps, `save_every=10`, NumPy vs JAX snapshots agree to 1e-11.
- [ ] **Step 3: Run** both files — fail.
- [ ] **Step 4: Implement** `model.py`.
- [ ] **Step 5: Run** — pass; run the whole suite `PYTHONPATH=$PWD conda run -n climt python -m pytest -q` (no regressions).
- [ ] **Step 6: Commit** `feat(sw): tendency, RK3 step, run (NumPy and JAX), stability and guards`.

### Task 4: Linear waves and balance (gate items 1, 2, 3, 5)

**Files:**
- Create: `tests/sw_reference.py`, `tests/test_sw_waves.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces in `tests/sw_reference.py`: `cgrid_inertia_gravity_omega(k, l, p)` = sqrt(f₀²·cos²(kΔx/2)·cos²(lΔy/2) + 4g′H(sin²(kΔx/2)/Δx² + sin²(lΔy/2)/Δy²)) (Arakawa & Lamb 1977, C-grid); `kelvin_fields(p, k, t)` (η = η₀e^{−y/L_d}cos(k(x − ct)), u = (g′/c)η, v = 0, c = √(g′H), L_d = c/f₀); `rossby_channel_omega(p, k, n, W)` = −βk/(k² + (nπ/W)² + L_d⁻²).

All wave tests: linear, r = A = 0, wind "none".

- [ ] **Step 1: Write the failing tests** in `tests/test_sw_waves.py`:
  - `test_inertia_gravity_discrete_dispersion`: doubly periodic f-plane, nx = ny = 32, mode (k, l) = (2·2π/Lx, 2π/Ly). Build the 3×3 complex matrix of `tendency` on the mode's u, v and h basis fields (apply `tendency` to each basis field, project back); its non-zero eigenvalue magnitudes equal `cgrid_inertia_gravity_omega` to 1e-10 relative. Then integrate the eigenmode for one period at Δt = 0.5·max_stable_dt: phase error < 1e-3 rad and it falls ≥ 2.8 in order as Δt halves (RK3).
  - `test_inertia_gravity_converges_to_continuous`: the semi-discrete ω at nx = 16, 32, 64 (same physical mode) against sqrt(f₀² + g′H(k² + l²)): order ≥ 1.9.
  - `test_kelvin_wave_speed_and_decay` (slow): channel periodic in x (Lx = 2000 km), walls in y (W = 10·L_d), f-plane, g′H = 100, f₀ = 1e-4, n = 32, 64, 128 in x with dy = dx. Initialise `kelvin_fields` at t = 0, run one period 2π/(kc); phase speed (from the phase of the row next to the south wall's k-component) and the decay length (least-squares slope of log|η| over the first 3 L_d) converge to c and L_d at order ≥ 1.8.
  - `test_rossby_channel_frequency` (slow): β-plane channel, W = 500 km, Lx = 2000 km, g′H = 100, mode k = 2π/Lx, n = 1, initialised from the QG streamfunction ψ = ε·sin(πy/W)·cos(kx) (η = f₀ψ/g′, geostrophic u, v), run 3 periods; frequency from the phase drift of the k-component of h at mid-channel. Relative error against `rossby_channel_omega` ≤ 0.03 at the finest grid and smaller at each refinement (the QG formula has an O(βW/f₀) floor; record the measured floor).
  - `test_geostrophic_balance_drift`: doubly periodic f-plane, η = η₀·exp(cos(2πx/Lx) + cos(2πy/Ly)) (mean removed), u, v from continuous geostrophy at their faces; 10 inertial periods; ‖h − h₀‖₂/‖h₀ − H‖₂ converges at order ≥ 1.8 over nx = 16, 32, 64.
- [ ] **Step 2: Run** — they fail (missing reference) or pass already; a test that passes before `sw_reference.py` exists is wrong.
- [ ] **Step 3: Implement** `tests/sw_reference.py`; adjust only bars, by measurement, never the physics.
- [ ] **Step 4: Run** `pytest tests/test_sw_waves.py -q` (include slow) — pass; record the measured numbers in each docstring.
- [ ] **Step 5: Commit** `test(sw): C-grid wave dispersion, Kelvin and Rossby waves, geostrophic balance`.

### Task 5: Diagnostics, Stommel and Sverdrup (gate items 6, 8; Review Focus 3)

**Files:**
- Create: `climt_fv/shallow_water/diagnostics.py`; Modify: `tests/sw_reference.py`; Test: `tests/test_sw_gyres.py`; Modify: `pyproject.toml` (`test` extra: `scipy`, `sympy`).

**Interfaces:**
- Consumes: Tasks 1–3 (`RunResult.flux` for transports).
- Produces (diagnostics, NumPy outputs):
  - `transport_streamfunction(U, p) -> (nyv, nxu)` in m³ s⁻¹: ψ = 0 on the south wall, ψ[j + 1, i] = ψ[j, i] − U[j, i]·dy (Vallis sign).
  - `boundary_current_width(V, p) -> float`: at the row nearest y = L_y/2, (∫₀^{x₀} V dx)/max V, x₀ the first zero crossing of V east of its maximum (equals δ for V ∝ e^{−x/δ}).
  - `analytic_widths(p, U=None) -> dict` with keys "stommel" r/β, "munk" (A/β)^{1/3}, "inertial" (U/β)^{1/2} (None without U); `math.inf` when β = 0 or the numerator is 0 makes the formula undefined — no division error.
  - `sverdrup_transport(p) -> float`: interior meridional transport at y = L_y/2 summed across the basin, L_x·(k·∇×τ)/(ρ₀β) (m³ s⁻¹; inf if β = 0).
  - `energy(state, p)`, `potential_enstrophy(state, p)`, `total_mass(state, p)` — Sadourny-consistent sums (energy: Σ ½h_u u² + ½h_v v² + ½g′h²).
  - `resolution_warnings(p, U=None) -> list[str]`: one message per width (stommel if r > 0, munk if A > 0, inertial if U given) below 3·max(dx, dy), and one when β = 0.
- Produces in `tests/sw_reference.py`: `gyre_reference(p, x, y, walls)` → ψ of A∇⁴ψ − r∇²ψ − β∂ψ/∂x = −k·∇×τ/(ρ₀H) (spec §3). For A = 0 (Stommel 1948) and for free-slip walls the solution is ψ = F(x)·sin(πy/L_y) with F from the constant-coefficient ODE (k = π/L_y)
  `A(F'''' − 2k²F'' + k⁴F) − r(F'' − k²F) − βF' = τ₀k/(ρ₀H)`
  with F = 0 at x = 0, L_x (and F'' = 0 there when A > 0, free-slip): particular solution plus exponentials from `numpy.roots`, coefficients from a small linear solve. No-slip with A > 0 is Task 6.

- [ ] **Step 1: Write the failing tests** in `tests/test_sw_gyres.py`:
  - `test_reference_satisfies_ode`: the Stommel and free-slip-Munk F satisfy the ODE to 1e-8 relative (finite differences on 4000 points) and the boundary conditions to 1e-12.
  - `test_widths_undefined_without_beta` (Review Focus 3): β = 0 → `analytic_widths` all inf, `sverdrup_transport` inf, `resolution_warnings` has a β message; r = 0 → no Stommel warning; no exception anywhere.
  - `test_resolution_warnings`: defaults → empty list; r = 2e-7 (δ_S = 10 km < 60 km) → one message mentioning "Stommel".
  - `test_streamfunction_closes`: ψ on the north wall equals Σ over the column of −U·dy, and for a steady linear state is ~0 there (|ψ_N| < 1e-6·max|ψ|).
  - `test_stommel_converges` (slow, jax): linear, A = 0, L_x = L_y = 1000 km, r = 2.5e-6 (δ_S = 125 km: 4 cells at n = 32), g′H = 1250 (Rossby crossing ≈ 1/r so spin-up is short), n = 32, 64, 128; run from rest at `max_stable_dt` until the relative change of ψ over 1/r is below 1e-5 (expect ~20/r); normalised l2 error of ψ against `gyre_reference` converges at order ≥ 1.8.
  - `test_sverdrup_interior` (slow, reuse the n = 128 run): the meridional transport ∫V dx across the mid row from x = 3δ_S to L_x equals `sverdrup_transport(p)`·(L_x − 3δ_S)/L_x within 2% (linear mode: βHv = k·∇×τ/ρ₀, so V = Hv = k·∇×τ/(ρ₀β) in the interior).
- [ ] **Step 2: Run** — fail.
- [ ] **Step 3: Implement** `diagnostics.py`, the reference, the `pyproject.toml` extra.
- [ ] **Step 4: Run** `pytest tests/test_sw_gyres.py -q -m "slow or not slow"` — pass; record numbers and wall time in the docstrings.
- [ ] **Step 5: Commit** `feat(sw): gyre diagnostics; test(sw): Stommel and Sverdrup against analytic solutions`.

### Task 6: Munk, free-slip and no-slip (gate item 7)

**Files:**
- Modify: `tests/sw_reference.py`, `tests/test_sw_gyres.py`

**Interfaces:**
- Consumes: Task 5 (`gyre_reference`, diagnostics).
- Produces in `tests/sw_reference.py`: `munk_noslip_reference(p, n_ref)` → ψ on an n_ref × n_ref corner grid from a second-order finite-difference solve (scipy.sparse, `spsolve`) of the same equation with ψ = 0 and ∂ψ/∂n = 0 on all walls (ghost-point closure), interpolated bilinearly to the model's corners. n_ref = 4 × the finest model n.

- [ ] **Step 1: Write the failing tests:**
  - `test_munk_reference_self_converges`: the no-slip reference at n_ref = 128, 256, 512 converges at order ≥ 1.9 (its error is then < 1/16 of the model error at n = 128).
  - `test_munk_free_slip_converges` (slow, jax): linear, A with δ_M = 125 km (A = β·δ_M³ ≈ 3.9e4 m² s⁻¹), a small drag r = 0.2·β·δ_M (= 5e-7 s⁻¹, included in the reference) so spin-up ends in ~10/r, L = 1000 km, g′H = 1250, n = 32, 64, 128; ψ against `gyre_reference(walls="free-slip")`: order ≥ 1.8.
  - `test_munk_no_slip_converges` (slow, jax): the same, no-slip, against `munk_noslip_reference`: order ≥ 1.8.
  - `test_munk_overshoot`: in the n = 128 no-slip run, V at the mid row changes sign east of the boundary current (the Munk counter-current), and `boundary_current_width` is within 15% of the same diagnostic on the reference.
- [ ] **Step 2: Run** — fail. **Step 3: Implement** the reference. **Step 4: Run** — pass; record numbers and wall time.
- [ ] **Step 5: Commit** `test(sw): Munk gyre, free-slip (analytic) and no-slip (reference solve)`.

### Task 7: Nonlinear terms — manufactured solution, mass and energy (gate item 9, mass of 10; Review Focus 5)

**Files:**
- Test: `tests/test_sw_nonlinear.py`

**Interfaces:**
- Consumes: Tasks 1–3 (`run(..., forcing=)`), `energy`, `total_mass` (Task 5).

Manufactured fields (s(t) = 1 + ½ sin(ωt), ω = 2π/(10 days), U₀ = V₀ = 0.5 m s⁻¹, η₀ = 0.1·H):
- no-slip: u = U₀ s sin²(πx/L_x) sin(2πy/L_y), v = V₀ s sin(2πx/L_x) sin²(πy/L_y);
- free-slip: u = U₀ s sin(πx/L_x) cos(πy/L_y), v = V₀ s cos(πx/L_x) sin(πy/L_y) (ζ = 0 on every wall);
- h = H + η₀ cos(πx/L_x) cos(πy/L_y)(1 + ½ sin ωt).
Forcing = the exact time derivative minus the continuous right-hand side of spec §3 (both switch settings), built with SymPy (`lambdify` to NumPy), evaluated at u-faces, v-faces and centres at the stage time.

- [ ] **Step 1: Write the failing tests:**
  - `test_manufactured_solution_converges` (parametrised: nonlinear × walls × pv_scheme): non-square basin L_x = 1500 km, L_y = 1000 km, nx = 3·n/2, ny = n for n = 16, 32, 64, β-plane, r and A at the defaults, Δt ∝ dx (0.5·`max_stable_dt` at n = 16, halved each refinement), 2 days; max error of u, v, h against the exact fields converges at order ≥ 1.8.
  - `test_mass_round_off`: nonlinear, inviscid, unforced, closed basin, a smooth initial state (sum of the two manufactured patterns at s = 1): relative mass change < 1e-13 after 500 steps.
  - `test_energy_conserved_to_time_error` (energy scheme): same state, nonlinear, no wind, r = A = 0, fixed T = 2 days at Δt, Δt/2, Δt/4: |E(T) − E(0)|/E(0) falls at order ≥ 2.8.
- [ ] **Step 2: Run** — they fail only if something is wrong; a test that passes on first run with no implementation work still needs its numbers recorded and a deliberate break (flip a sign in `pv_flux`) to confirm it can fail; revert the break.
- [ ] **Step 3: Fix** any defect the tests find in Tasks 2–3 code (one fix per root cause, with its own test if the MMS test did not localise it).
- [ ] **Step 4: Run** the whole suite — pass.
- [ ] **Step 5: Commit** `test(sw): manufactured solution with walls, mass and energy conservation`.

### Task 8: JAX path for the notebook — gradients, parameter changes, benchmark (gate item 13; Review Focus 4)

**Files:**
- Modify: `tests/test_sw_model_jax.py`; Create: `scripts/sw_benchmark.py`

**Interfaces:**
- Consumes: `run` (Task 3).
- Produces: `scripts/sw_benchmark.py` printing, for the default `SWParams()` (linear and nonlinear): compile time of the first `run` call, steps per second after compilation, steps for spin-up from rest (one Rossby crossing L_x·f₀²/(βg′H) at `max_stable_dt`), and the implied wall time.

- [ ] **Step 1: Write the failing tests:**
  - `test_grad_through_run_finite`: `jax.grad` of mean h after 20 steps with respect to τ₀ (pass τ₀ as a traced scale on the wind: `run` accepts `wind_scale=1.0`, a traced float multiplying `tau_u`) is finite and agrees with a centred finite difference to 1e-6 relative.
  - `test_params_change_not_stale`: JAX `run` with `SWParams(r=2e-6)` then `SWParams(r=4e-6)`, 50 steps each, equals the NumPy runs of each to 1e-11.
- [ ] **Step 2: Run** — fail (`wind_scale` missing). **Step 3: Implement** `wind_scale` in `tendency`/`step`/`run` (default 1.0, traced under JAX) and the benchmark script.
- [ ] **Step 4: Run** the tests — pass. Run the benchmark locally and record its output in `docs/superpowers/specs/evidence/2026-12-13-sw-benchmark.md` with the machine name.
- [ ] **Step 5: Decide from the numbers** (write the decision into the evidence file): if spin-up from rest at the defaults takes ≤ 40 s locally after compilation (leaving margin for Colab's slower CPU), the notebook runs from rest; otherwise Task 9 is required.
- [ ] **Step 6: Commit** `feat(sw): traced wind scale for gradients; benchmark at the teaching configuration`.

**Release gate check after Task 8:** spec §6.5's must-pass items are 1–3, 5 (Task 4), 6–8 (Tasks 5–6), 9 and mass of 10 (Task 7), 13 (Tasks 3, 8). Run the full suite including slow and jax; all green before Task 10's notebook goes to students.

---

## Phase B — the notebook (drafted alongside Phase A; released only after the gate)

### Task 9: Stored spun-up states (only if Task 8 decided it)

**Files (physical_oceanography):** Create `scripts/make_spunup_states.py`, `notebooks/data/{stommel,munk_noslip,munk_freeslip}.npz`

**Interfaces:**
- Consumes: `climt_fv.shallow_water.run`, `SWParams`.
- Produces: `.npz` files with `u, v, h, t`, the `SWParams` fields as attributes (`params_json`), and the climt-fv commit hash; plus the spin-up animation frames `notebooks/data/spinup_frames.npz` (h every 30 days of the first linear Stommel spin-up).

- [ ] **Step 1:** Write the script (runs each default configuration from rest to steady state using the Task 5 criterion) and a check that reloading a file and running 10 more steps changes ψ by < 1e-4 relative.
- [ ] **Step 2:** Run it; total `.npz` size < 5 MB (float32 storage is fine for initial states).
- [ ] **Step 3: Commit** on `feature/gyre-notebook`: `feat: stored spun-up gyre states`.

### Task 10: The notebook

**Files (physical_oceanography):** Create `notebooks/build_01_wind_driven_gyre.py`, generated `notebooks/01_wind_driven_gyre.ipynb`; Modify `README.md`.

**Interfaces:**
- Consumes: `climt_fv.shallow_water` (`SWParams`, `rest_state`, `run`, `max_stable_dt`, `transport_streamfunction`, `boundary_current_width`, `analytic_widths`, `sverdrup_transport`, `resolution_warnings`), Task 9 data if made (loaded from `https://raw.githubusercontent.com/JoyMonteiro/physical_oceanography/<tag>/notebooks/data/...`).

Cell structure (the generator writes these; prose is short prompts only, Vallis notation):
1. Title, one paragraph on what the notebook does, Open-in-Colab badge.
2. Install: `%pip install -q "git+https://github.com/<CliMT org>/climt-fv@<tag>"`; `jax.config.update("jax_enable_x64", True)`; imports. (Placeholder org/tag filled in Task 11.)
3. Setup cell (collapsed with `#@title` form header): plotting helpers in the house style — `plot_gyre(result, p)` (two panels, `figsize=(12, 5)`: ψ in Sv with contours, h − H as thermocline displacement in m), `plot_boundary_current(results, labels, p)` (V at mid-basin vs x within 500 km of the west wall, analytic widths as vertical `'r--'` lines), `grid(True, alpha=0.3)`, `tight_layout()`; `run_experiment(p)` that prints `resolution_warnings(p)`, times the run and reports seconds.
4. Experiments, each = a markdown "What do you expect?" prompt (1–2 lines), one parameter cell (`p = SWParams(...)` with only the knobs that experiment varies, commented), a run cell, a plot cell, a markdown "How does it differ?" prompt:
   1. Spin-up from rest (linear Stommel): snapshots or the stored animation; Sverdrup transport against `sverdrup_transport(p)` in Sv.
   2. Stommel: boundary current vs δ_S; suggested change: halve r.
   3. Munk: A instead of r (r = 0), no-slip vs free-slip; counter-current.
   4. β = 0: symmetric gyre.
   5. Nonlinear: `nonlinear=True`, τ₀ raised in steps; print δ_I from the measured boundary-current speed beside δ_M; optional double gyre.

- [ ] **Step 1:** Write the generator; run it to produce the `.ipynb`.
- [ ] **Step 2:** Execute the notebook locally with nbclient against the local climt-fv (`pip install -e ~/github/climt-fv-shallow-water` in a scratch env or `PYTHONPATH`), recording each experiment's wall time; each ≤ 40 s locally, compile ≤ 20 s (margin for Colab). Fail the step if any `resolution_warnings` appear at the default settings.
- [ ] **Step 3:** Check every figure by eye against the expectations in the spec (western intensification in 1–3, none in 4, northward overshoot in 5); save the executed copy outside the repository for Joy to look at.
- [ ] **Step 4:** README: what the notebook is, the Colab link, the climt-fv tag it pins.
- [ ] **Step 5: Commit** `feat: wind-driven gyre notebook (Stommel, Munk, no β, nonlinear)`.

### Task 11: Release (Joy approves the public push)

**Files:** climt-fv `README.md` (a "Validated" section), `pyproject.toml` version; physical_oceanography notebook install cell.

- [ ] **Step 1:** climt-fv README: which parts are validated (shallow-water core: the gate items and their tests) and which are not yet (transport: CAM-FV validation suite pending), plus how to install from GitHub.
- [ ] **Step 2:** Set the version to `0.1.0`; tag `v0.1.0` locally. Fill the org and tag in the notebook generator, regenerate, commit.
- [ ] **Step 3: Stop and ask Joy** to approve creating the public `climt-fv` repository and pushing `main` + tag (and pushing `feature/gyre-notebook`). Do nothing remote without that approval.
- [ ] **Step 4 (Joy, manual):** open the notebook in Colab from GitHub, run all cells, note per-experiment times; if any experiment exceeds 60 s, reopen Task 8's decision.

---

## Phase C — after the class (spec §6.5 "may follow")

### Task 12: Rossby adjustment (gate item 4)
**Files:** `tests/test_sw_waves.py`. f-plane, periodic in y with ny = 4 (a 1-D problem), x bounded with L_x = 60·L_d, a step η = ±η₀ at x = L_x/2, linear, inviscid. Gill (1982, §7.2–7.3) final state: η = η₀·sign(x − x_m)(1 − e^{−|x − x_m|/L_d}), v = (g′/f₀)∂η/∂x. Compare the time mean over 20 inertial periods, taken after the gravity-wave fronts are > 10 L_d away and before they reach the walls, within |x − x_m| < 5L_d: error order ≥ 1.8 over three resolutions. Commit `test(sw): Rossby adjustment against Gill`.

### Task 13: Enstrophy-conserving scheme (gate item 10, enstrophy)
**Files:** `tests/test_sw_nonlinear.py`. As `test_energy_conserved_to_time_error` with `pv_scheme="enstrophy"` and `potential_enstrophy`: order ≥ 2.8. If it fails, check `pv_flux`'s enstrophy branch against Sadourny (1975) first. Commit `test(sw): potential enstrophy conservation`.

### Task 14: Fofonoff free inertial gyre (gate item 11)
**Files:** `tests/test_sw_nonlinear.py`, `tests/sw_reference.py` (`fofonoff_psi(p, lam, amplitude)`: the steady inviscid QG solution with potential vorticity linear in ψ, i.e. (∇² − 1/λ² − 1/L_d²)ψ = −β(y − L_y/2) with ψ = 0 on the walls, solved as a sine series; λ = 100 km; check the form against Fofonoff 1954 and Vallis 2017 §19.6). Nonlinear, inviscid, unforced, closed basin, initialised in geostrophic balance from ψ; over 5 advective times L/U the normalised ψ drift is < 5% and falls with the Rossby number U/(f₀L) (three values, monotone). Commit `test(sw): Fofonoff free inertial gyre`.

### Task 15: Bryan (1963) comparison (qualitative, not a gate)
**Files:** `scripts/sw_bryan1963.py`, `docs/superpowers/specs/evidence/2026-…-sw-bryan1963.md`. Nonlinear Munk gyre at Bryan's Reynolds numbers; figures of ψ beside his; note where the northward overshoot and recirculation appear. Commit `docs(sw): nonlinear gyre against Bryan (1963)`.

---

## Self-review notes (for the executor)
- Spec §4.5 "which run arguments are static": decided here — `SWParams` static, `wind_scale` traced (Task 8).
- Spec §4.4 viscosity form is the vector-invariant identity; if the Munk no-slip test fails because of it, the spec allows another form that passes.
- Spec §7 "precomputed animation if over budget": Task 9, triggered by Task 8 Step 5.
