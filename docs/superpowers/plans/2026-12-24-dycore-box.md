# The dycore's box and vertical slice — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `climt_fv.dycore`: the dycore's equations in a box with periodic sides, over flat ground or hills, hydrostatic or not, dry or with vapour and
condensate, with energy, mass, water and momentum exact in space, tested against linear waves, a density current and air at rest.

**Architecture:** One energy function with closed-form derivatives defines the pressure force, the balance and the budgets. `motion` is one operator over the
directions of a lattice of squares or hexagons. `sources` turns what a process brings (mass, water, momentum, energy) into tendencies by one rule. Time steps are
plain WS-RK3; the acoustic sub-steps are the next plan and will be tested against this one.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, scipy (tests only), flake8.

**Spec:** `docs/superpowers/specs/2026-12-23-dycore-equation-set.md` (§§3–7) and `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md` (§6, §10 phase 2). Derivations:
`docs/dycore_equations.md` §§8–10, `docs/vertical_slice.md`. **Start from the prototype** `docs/superpowers/specs/evidence/2026-12-24-slice/lattice_terrain.py` with `EXTRAPOLATE = BALANCED = True`:
clean it up, test it, make it run on NumPy. The other files there give the reference and the runs. The prototypes stay as they are.

**Not in this plan:** acoustic sub-steps, `tridiagonal`, rotation (on the sphere it is part of the angular momentum that A carries), curvature, the polar filter, FFSL tracers, rates of condensation or of
falling rain (these belong to the caller), hybrid coordinates other than through the layers' shares.

## Global Constraints

- `import climt_fv` loads NumPy only; pure-Python wheel; no scipy at runtime. One implementation over `xp` (`climt_fv._xp.namespace`); no in-place writes in kernels; float64 (`require_x64`). `jax.grad`,
  `jax.jvp` and `jax.vjp` may appear in tests, never in the package.
- Imports point down only: `planet` is a model and imports core only; `dycore` is an app. Nothing imports `dycore` yet; `benard` will, through its `__init__`.
- No physical constant is a literal in `climt_fv/dycore`, `cases/` excepted. No Earth default inside a kernel.
- `lax.scan` appears only in `climt_fv/driver.py`. `tests/test_golden.py` passes after every task; never regenerate a fixture.
- Arrays are (level, y, x), **level 0 at the top**. Wind component `a` is on the face between a cell and the one behind it in direction `a`, positive ahead. z on nz + 1 interfaces, the last one the ground, which never moves.
  w on interfaces 0 … nz − 1 (positive up); it is 0 at the ground by convention.
- Per layer and unit area: mass M (kg m⁻²), entropy S = Mσ, water masses. σ = c_p ln(T/T₀) − R ln(p/p₀).
- Sources are positive when they bring something to the air. Budgets are box means per unit area.
- A process states mass, water, momentum and energy. It never states a heating.
- flake8 with `max-line-length = 120`, `extend-ignore = E203`. Every public name gets a line in `HISTORY.rst` in the same commit. Commit messages say what changed in words, never a task or phase number. No push.
- Tests: `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …` from the worktree root. Over 5 s: `slow`. Needs JAX: `jax`. Published or analytic benchmark: also `gate` (add the marker to `pyproject.toml`).

## Review Focus

- **The box at rest for hours, non-hydrostatic.** The straightforward way to move z when layers exchange mass makes sound grow by 2–21 e-foldings per hour, and no budget shows it. Tests in Tasks 4 and 7.
- **Ground that is not flat.** The wrong ground pressure also leaves every budget exact. It must be ∂H/∂z at the ground. Test in Task 4.
- **A user passes a dry state with sources that carry vapour, or water arrays that do not match.** `ValueError` naming both, not a silent drop. Test in Task 5.
- **Pure vapour (q = 1) and slightly negative q** must give finite thermodynamics. Test in Task 1.
- **A step above the sound limit** must be refused before stepping, with the limit in the message. A run that fails later must name the step. Test in Task 6.

## File structure

| File | Holds |
|---|---|
| `climt_fv/planet.py` | `Planet`: constants, passed in |
| `climt_fv/dycore/config.py` | `DycoreConfig`, `Lattice`, shifts, face values along a direction |
| `climt_fv/dycore/thermo.py` | mixture, equation of state, enthalpies and Gibbs functions of the species |
| `climt_fv/dycore/state.py` | `DycoreState`, `Column` |
| `climt_fv/dycore/energy.py` | kinetic energy, total energy, its derivatives, balanced heights |
| `climt_fv/dycore/motion.py` | adiabatic motion |
| `climt_fv/dycore/sources.py` | `Sources`, the source rule, budget-exact constructors for the processes of the equation set's §5 |
| `climt_fv/dycore/model.py` | `tendency`, `step`, `max_stable_dt`, `run` |
| `climt_fv/dycore/budgets.py` | `totals` |
| `climt_fv/dycore/cases/slice.py` | the cases of Task 7 |
| `tests/dycore_helpers.py`, `tests/reference/linear_waves.py` | rough states; the linear reference |

---

### Task 1: Constants and mixture thermodynamics

**Files:**
- Create: `climt_fv/planet.py`, `climt_fv/dycore/__init__.py` (`__experimental__ = True`), `climt_fv/dycore/thermo.py`
- Modify: `tests/test_import_hygiene.py` (add `climt_fv.planet`, `climt_fv.dycore`), `HISTORY.rst`
- Test: `tests/test_dycore_thermo.py`, `tests/test_dycore_thermo_jax.py`

**Interfaces:**
- Produces: `Planet(radius, omega, g0, r_dry, cp_dry, r_vap, cp_vap, cp_cond, latent_ref, t_ref, p_ref)`, a NamedTuple of floats; `latent_ref` is the latent heat at `t_ref`. `Planet.earth()` = (6.371e6, 7.292e-5, 9.81, 287., 1004.,
  461.5, 1860., 4186., 2.5e6, 300., 1e5). `planet.diluted()` returns it with `r_vap = r_dry` and `cp_vap = cp_cond = cp_dry`: vapour then changes nothing but its own budget, which is the dilute approximation.
- Water is a tuple of masses per layer: `()` dry, `(vapour,)`, or `(vapour, condensate)`.
- Produces: `mixture(mass, water, planet) -> (R, cp)`; `pressure_temperature(mass, entropy, water, thickness, planet) -> (p, T)`; `sigma(T, p, mass, water, planet)`; `latent_heat(T, planet)` = latent_ref + (cp_vap − cp_cond)(T −
  t_ref); `enthalpies(T, planet) -> (h_dry, h_vapour, h_condensate)`; `gibbs(T, p, planet) -> (g_dry, g_vapour, g_condensate)`, g_i = h_i − Tσ_i; `balanced_temperature(mass, entropy, water, p, planet)`.

- [ ] **Step 1: Write the failing tests** (random T 180–350 K, p 1e3–1e5 Pa, q 0–1, r_c 0–0.02)

```python
@pytest.mark.parametrize("species", (0, 1, 2))
def test_equation_of_state_round_trip(species):
    p2, T2 = pressure_temperature(M, M * sigma(T, p, M, water, planet), water, M * R * T / p, planet)
    np.testing.assert_allclose(T2, T, rtol=1e-12); np.testing.assert_allclose(p2, p, rtol=1e-12)
def test_dry_sigma_is_potential_temperature():      # cp ln(theta/T0), rtol 1e-13
def test_no_vapour_matches_dry_bit_for_bit():       # water (0,) and (0, 0) against ()
def test_latent_heat_is_the_difference_of_enthalpies():
def test_mixture_sigma_is_the_weighted_sum():       # sigma = sum x_i (h_i - g_i)/T, rtol 1e-12
def test_diluted_vapour_changes_no_thermodynamics():      # p, T with planet.diluted() equal the dry ones, rtol 1e-14; latent heat constant
def test_pure_vapour_and_slightly_negative_vapour_are_finite():      # q = 1 and q = -1e-6
def test_no_constants_in_the_package():             # greps climt_fv/dycore, cases/ excepted: 9.81 9.80665 6.371e6 7.292e-5 287. 1004. 461.5 1860. 2.5e6
```

- [ ] **Step 2: Run** `pytest tests/test_dycore_thermo.py -v`. Expected: FAIL, no module.
- [ ] **Step 3: Implement.** ln(p/p₀) = [σ + c_p ln(R T₀/(p₀ α))]/(c_p − R), α = thickness/mass.
- [ ] **Step 4: Run** the same with `tests/test_dycore_thermo_jax.py` (NumPy against JAX, rtol 1e-12) and `tests/test_layers.py tests/test_import_hygiene.py`. Expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): planet constants and mixture thermodynamics`

### Task 2: Configuration, the lattice, and values on its faces

**Files:**
- Create: `climt_fv/dycore/config.py`
- Test: `tests/test_dycore_lattice.py`

**Interfaces:**
- Produces: `DycoreConfig(shape, spacing, lattice="squares", nonhydrostatic=True, scalar_scheme="upwind3", momentum_scheme="upwind3", limiter=None)`, a frozen dataclass; `shape` = (nz, ny, nx), `spacing` = distance between centres in m.
  `lattice` ∈ {"squares", "hexagons"}. `ValueError` naming the field for unknown values, `nz < 3`, or hexagons with `ny == 1`.
- Produces: `config.geometry -> Lattice(shifts, normals, per_area, distance, weight)`: `squares` and `hexagons` of the prototype; with `ny == 1`, squares have the x direction only (a slice).
- Produces: `ahead(c, shift)`, `behind(c, shift)`; `face_value(c, flux, shift, scheme, limiter=None)`; `level_value(c, flux, scheme, limiter=None)` on the nz − 1 interior interfaces, `flux` positive downward; `with_ends(c)`, zeros at lid
  and ground.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("scheme", ("centred2", "upwind3", "upwind5", "weno5z"))
@pytest.mark.parametrize("limiter", (None, "monotone"))
def test_face_values_are_the_librarys(scheme, limiter):       # squares, both directions, against transport.face_value: equal
def test_hexagons_have_three_equivalent_directions(): # rotate a random field by the lattice symmetry; values permute, 1e-13
def test_no_flux_takes_the_mean():
def test_level_values_are_second_order_next_to_the_lid_and_the_ground():
    # layer means of sin(z); error at the first interior interface falls by > 3.5 when nz doubles from 20 to 40, all schemes
def test_bad_configurations_name_the_field():
```

- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement.** *Horizontal:* stack the seven shifted copies c(−3 … 3 cells along the direction) on a new last axis and call `edge_pairs` and `apply_limiter` on it (n = 1 cell); then `upwind_value`'s selection with `behind`. Measured: bit
  for bit the library's values, and it works along the hexagons' diagonal. *Vertical:* pad three layers at each end by linear extrapolation, then `edge_pairs` without `open_cells`. The library's `open_cells` would lower the order there, and repeating the last
  layer is first order; measured, that costs the wave test its second order.
- [ ] **Step 4: Run**, expected: pass. **Step 5: Commit** `feat(dycore): configuration, square and hexagonal lattices, face values`

### Task 3: The energy, its derivatives, and balanced heights

**Files:**
- Create: `climt_fv/dycore/state.py`, `climt_fv/dycore/energy.py`, `tests/dycore_helpers.py`
- Test: `tests/test_dycore_energy.py`

**Interfaces:**
- Produces: `DycoreState(wind, mass, entropy, water, z, w)`, `wind` and `water` tuples. Hydrostatic: `w` is 0 and `z` a diagnostic that `step` refreshes. `Column(p_top, shares)`: pressure at the lid; the share of each layer in a change of the
  column's mass, shape (nz, 1, 1), summing to 1.
- Produces: `interface_mass(mass)` (interfaces 0 … nz − 1: half the top layer, then means of neighbours); `kinetic(state, config)` per unit mass; `total_energy(state, config, planet, column)`, box mean of Σ M e + p_top z₀;
  `slopes(state, config, planet) -> Slopes(mass, entropy, water, z)`; `balanced_heights(mass, entropy, water, ground, planet, column) -> z`.
- Closed forms, with K kinetic energy and Φ = g₀ × mean height of the layer: `mass` = K + Φ + g_dry; `entropy` = T; `water` = (g_vapour − g_dry, g_condensate − g_dry); `z` on all nz + 1 interfaces = g₀ m_k + p_(k−1) − p_k,
  p_(−1) = p_top. **On the ground it is p_(nz−1) + ½ g₀ M_(nz−1), which is the ground pressure.**
- Produces (tests): `rough_state(config, planet, species, hills=0., seed=0) -> (state, column)`: T from 320 K at 1e5 Pa to 220 K at 3.7e4 Pa with ± 3 K, winds 8 m/s, w 5 m/s, z ± 20 m, q 0.02 ± 30 %, condensate up to 2e-3, ground up to `hills` m.

- [ ] **Step 1: Write the failing tests** (hills 200 m; squares and hexagons)

```python
@pytest.mark.parametrize("species", (0, 1, 2))
def test_slopes_are_the_derivatives_of_the_energy(species):         # marker jax: jax.grad(total_energy) times the number of columns; rtol 1e-11
def test_balanced_heights_leave_no_vertical_force():                # |slopes.z[:-1]| < 1e-9 g0 M
def test_heights_follow_the_ground():                               # z[-1] is the ground given; adding 100 m to it adds 100 m everywhere
```

- [ ] **Step 2: Run**, expected FAIL. **Step 3: Implement.** Kinetic energy: ¼ `weight` (u² on a cell's two faces, over directions) + ¼ (w² on its two interfaces), 0 for w if hydrostatic. Balanced: p at a layer's centre is the mean of its two interface
  pressures p_top + g₀ Σ M.
- [ ] **Step 4: Run**, expected: pass. **Step 5: Commit** `feat(dycore): one energy function, its derivatives and balanced heights`

### Task 4: Adiabatic motion

**Files:**
- Create: `climt_fv/dycore/motion.py`
- Test: `tests/test_dycore_motion.py`, `tests/test_dycore_motion_jax.py`, `tests/test_dycore_stability.py`

**Interfaces:**
- Produces: `motion(state, slopes, mass_source, config, planet, column, *, return_heat=True) -> (DycoreState of rates, heat)`: rates of wind, mass, entropy, water, z, w; `heat` (W m⁻² per layer) is what is returned and is already in the entropy
  rate as heat/T. `return_heat=False` is the negative control and nothing else.

- [ ] **Step 1: Write the failing tests** for every pair of model and lattice and for the schemes "centred2", "upwind3", "weno5z", two species, `rough_state` with hills of 200 m and a random `mass_source`

```python
def test_energy_is_exact():                         # sum of slopes x rates, with the winds and w, less slopes.mass x mass_source: < 1e-14 of the summed terms
def test_mass_water_and_momentum_are_exact():       # momentum along each direction over flat ground: < 1e-14 of the summed terms
def test_momentum_over_hills_changes_by_the_ground_pressure_only():
def test_uniform_water_stays_uniform():             # q = 0.3: rate of water = 0.3 x rate of mass, 1e-13
def test_layers_keep_their_shares():                # rate of mass - shares x column sum = 0
def test_x_and_y_are_alike():                       # transpose a square state, 1e-12
def test_left_and_right_are_alike():                # mirror a slice, 1e-12
def test_diluted_vapour_moves_like_a_tracer():      # planet.diluted(): all rates but water's equal the dry ones, rtol 1e-11
def test_leaving_out_the_heat_or_the_waters_force_opens_the_budget():      # negative controls: > 1e-6 of the terms
def test_rest_over_a_hill():
    # isothermal 288 K, lid 200 hPa, hill 1000 m, half-width 10 km in 120 km; (10, 1, 60), (20, 1, 120), (40, 1, 240)
    # largest |du/dt| < 1.3e-2, 4.2e-3, 1.2e-3 m/s2 (prototype 1.05e-2, 3.4e-3, 9.6e-4); the wrong ground pressure gives 0.3
```

  `tests/test_dycore_stability.py` (`jax`): port `eigen.py`'s `growth` onto `motion`.

```python
@pytest.mark.parametrize("layers", (("mass", 10, 2e3), ("mass", 20, 500.), ("depth", 10, 500.), ("depth", 20, 500.)))
def test_no_mode_grows_at_rest(layers, nonhydrostatic):             # largest real part x 3600 s < 1e-8
def test_the_linear_growth_test_can_fail():         # negative control: add to the rate of z the difference between -W/rho and the balanced exchange; growth > 1 per hour
```

  `tests/test_dycore_motion_jax.py`: NumPy and JAX agree, rtol 1e-11.

- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement,** in the prototype's order (`motion` in `lattice_terrain.py`):
  1. Mass fluxes F = M_face u; downward W from continuity with fixed shares, `mass_source` included, 0 at lid and ground.
  2. Fluxes of S and of each water with `face_value` and `level_value`. **Keep the face values.**
  3. The force that does no net work: δ(∂H/∂M − K) + σ_face δT + Σ q_face δ(∂H/∂Q); the same across interfaces. K cancels against the centred momentum advection and appears in neither.
  4. Momentum: −½ Σ (flux × difference) per wind component, and the scheme's departure from it, flux × (face value − mean); the kinetic energy that the departure removes goes to `heat`, half to each cell beside the face. The prototype has only the
     dissipative part of the departure, for one scheme; use the general form.
  5. Pressure force in flux form, interface pressures: p_top at the lid, means between layers, **∂H/∂z at the ground**.
  6. `heat` −= flux × (force of 3 − force of 5), half to each neighbour; and W × the vertical expression of 3.
  7. Non-hydrostatic: w_t = −(∂H/∂z)/m − advection of w (centred, plus the scheme's departure with its kinetic energy to `heat`); z_t = w − horizontal advection of z + the exchange of 8. The matching terms of the horizontal force as in the prototype.
  8. **The exchange moves z as in a balanced column:** each layer's depth changes at the rate given in `docs/vertical_slice.md` §3, in closed form, added up from the ground. What this adds to the energy compared with −W/ρ, ∂H/∂z × the difference,
     is taken from `heat`.
- [ ] **Step 4: Run** the four files. Expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): adiabatic motion with exact energy, mass, water and momentum`

### Task 5: What a process brings

**Files:**
- Create: `climt_fv/dycore/sources.py`
- Test: `tests/test_dycore_sources.py`

**Interfaces:**
- Produces: `Sources(mass, water, momentum, energy, force_w)`: per layer kg m⁻² s⁻¹ (total mass, then each water, as in the state), per face N m⁻² (what the process brings, mass × wind included), W m⁻², per interface N m⁻². `Sources.zero(state)`; `add(*sources)`;
  `with_local_wind(mass, state, config)` = the momentum that `mass` has if it arrives with the wind it finds.
- Produces: `source_rates(sources, state, slopes, config) -> DycoreState of rates`, z's rate 0: wind (momentum − face mean of `mass` × u)/M_face; T dS/dt = energy − slopes.mass·mass − Σ slopes.water·water − work of (momentum − mass × u) and of `force_w` on the
  winds of the layer. Its mass goes to `motion` as `mass_source`, so the caller must not add it twice; the rate of mass here is 0.
- Produces, each a `Sources` that obeys the table of the equation set's §5, from rates that the caller supplies:
  `condensation(rate, state)` (vapour to condensate; needs two waters; negative evaporates);
  `falling(flux, state, config, planet) -> (Sources, Fallen(mass, energy, momentum))`, `flux` on nz + 1 interfaces, 0 at the lid; `Fallen` is what reaches the ground;
  `raining_out(rate, state, config, planet) -> (Sources, Fallen)`: condenses, and falls to the ground within the step, J the sum of `rate` above; one or two waters;
  `leaving(rate, state, config, planet)`: vapour gone at once with all it has;
  `from_ground(rate, t_ground, state, config, planet)`: at rest, at the ground's temperature and height, into the lowest layer.
- `ValueError` naming both when the water tuples of state and sources differ in length, or a constructor needs a species that the state lacks.

- [ ] **Step 1: Write the failing tests** (`rough_state`, hills, both models, both lattices)

```python
def test_the_energy_changes_by_what_is_stated():    # random Sources: slopes x rates + slopes.mass x mass = sum of energy, 1e-13 of the terms
def test_condensation_warms_by_the_latent_heat():   # at rest, all three treatments of condensate: M cp dT/dt at fixed p = latent_heat(T) x rate, plus drag, rtol 1e-10
def test_falling_rain_warms_by_g_per_metre():       # isothermal, at rest, uniform J: heating = g0 J dz, rtol 1e-10
def test_nothing_is_lost_on_the_way_down():         # column sums of mass, energy and momentum + Fallen = 0 for falling and raining_out, 1e-13
def test_vapour_from_the_ground_slows_the_wind_and_brings_its_warmth():
def test_mismatched_waters_are_refused():
```

- [ ] **Step 2: Run**, expected FAIL. **Step 3: Implement.** **Step 4: Run**, expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): one rule for what a process brings`

### Task 6: Step, run and budgets

**Files:**
- Create: `climt_fv/dycore/model.py`, `climt_fv/dycore/budgets.py`
- Test: `tests/test_dycore_model.py`, `tests/test_dycore_model_jax.py`

**Interfaces:**
- Produces: `tendency(state, config, planet, column, sources=None) -> (DycoreState of rates, heat)`; `step(state, config, planet, column, dt, sources=None) -> (state, returned)`: `integrate.ws_rk3`; `sources` and the entropy they give are evaluated once, at the start,
  and held; hydrostatic heights are refreshed at every stage and at the end; `returned` = box mean of the last stage's heat, W m⁻².
- Produces: `run(state, config, planet, column, dt, nsteps, *, processes=None, save_every=None, check_every=200, snapshot=None) -> RunResult` through `driver.run`; `processes(state, t, config, planet, column) -> Sources` is static by identity, planet and column are traced.
  Health is one boolean: all finite, M > 0, layer depths > 0. The guard raises `FloatingPointError("step n: …")` and says to reduce dt.
- Produces: `max_stable_dt(state, config, planet, *, safety=0.8)` = safety × 1.73/(2(c + |wind|)√(Σ 1/dx² + 1/dz²)), c the largest sound speed, dz the smallest depth and only if non-hydrostatic; Σ 1/dx² = 1/d² for a slice, 2/d² for squares, 3/(2d²) for hexagons (from the largest eigenvalue of each lattice's Laplacian, 4, 8 and 6 over d²). `run` refuses a
  larger dt (safety 1) with `ValueError` giving both numbers.
- Produces: `totals(state, config, planet, column) -> Totals(mass, water, momentum, energy)`, box means per unit area.

- [ ] **Step 1: Write the failing tests**

```python
def test_mass_and_water_are_exact_over_a_run():     # 200 steps with a held random source: 1e-13 relative
@pytest.mark.parametrize("nonhydrostatic", (True, False))
def test_energy_error_shrinks_with_the_step():      # rising bubble of 2 K, no sources: error at dt/2 < error at dt / 5
def test_dry_equals_water_of_zero():                # species 0 against 2 with zero water: 1e-13 after 50 steps
def test_restart_is_bit_for_bit():                  # 20 steps against 10 + 10
def test_too_long_a_step_is_refused(): ...          # message holds the limit
def test_a_failed_run_names_the_step(): ...
# jax: NumPy against JAX after 20 steps, rtol 1e-10; jax.grad of the final energy with respect to g0 is finite; two planets share one compilation
```

- [ ] **Step 2: Run**, expected FAIL. **Step 3: Implement.** **Step 4: Run**, expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): explicit time steps, run loop and budgets`

### Task 7: Cases and gates

**Files:**
- Create: `climt_fv/dycore/cases/__init__.py`, `climt_fv/dycore/cases/slice.py`, `tests/reference/linear_waves.py` (from the prototype)
- Test: `tests/test_dycore_cases.py`, `tests/test_dycore_gates.py` (`slow`, `gate`, `jax`)

**Interfaces:**
- Produces, each `(…) -> (config, planet, column, state)`: `wave(nz, nonhydrostatic=True)`: isothermal 250 K, 1e5 to 2.5e4 Pa, 160 km × 16 nz columns, wind 20 m/s, T′ = 0.01 sin(πs)/(1 + ((x − 80 km)/5 km)²); `hill(nz, height=1e3, lapse=0., nonhydrostatic=True)`: as in
  Task 4; `density_current(spacing)`: Straka et al. (1993), 51.2 × 6.4 km, θ = 300 K, T′ = −7.5 (1 + cos πr) K; `bubble(spacing, excess=2.)`.
- Produces: `cases.slice.diffusion(viscosity) -> processes`: viscosity × Laplacian of u, w and θ with no frictional heating, as Straka et al. define it, written as `Sources` (energy = the work it does on the winds + c_p (T/θ) × the change of Mθ). `front(state, …)`: the furthest
  x where θ′ = −1 K in the lowest layer.

- [ ] **Step 1: Write the reference's own tests:** no negative squared frequency; fastest hydrostatic wave 246.537 m/s to 1e-5; T′ at t = 0 returned to 1e-12.
- [ ] **Step 2: Write the gates.** Bars are 1.25 × the prototype's score (`docs/vertical_slice.md`, section 4, which has the source of each).

```python
def test_waves_converge(nonhydrostatic):            # 1200 s, nz = 10, 20, 40: rms errors of T', u, w below the bars; T' error falls by > 3 at each halving
def test_rest_for_three_hours():                    # hill(10), both models: largest |u| < 1.1 m/s at 1 h and 3 h, and not larger at 3 h than 1.2 x at 1 h
def test_density_current():                         # viscosity 75 m2/s, 900 s: front between 14 533 and 17 070 m at 400 and 200 m; |front(200) - 15 289| < 100; mirror symmetric to 1e-6 K; mass 1e-13
def test_prescribed_condensation_closes_the_budgets():
    # bubble with 2 waters, a fixed rate in a patch for 600 s, treated as raining_out and as leaving: column mass lost = integrated sink to 1e-12;
    # energy not accounted for falls by > 5 at half the step
def test_hexagons_and_squares_agree():              # bubble in three dimensions, 300 s, equal cell area: largest w within 5 % (a guess: no prototype has run this)
```

- [ ] **Step 3: Implement** the cases. **Step 4: Run** both files. Expected: pass; the gates in under five minutes on one core each. If a bar fails, find out why; do not widen it.
- [ ] **Step 5: Commit** `feat(dycore): vertical-slice cases and their gates`

### Task 8: The page, the example and the public names

**Files:**
- Create: `docs/dycore_box.md`, `examples/density_current.py`
- Modify: `climt_fv/dycore/__init__.py`, `HISTORY.rst`, `AGENTS.md` (the "one of each" table: energy function, source rule), the design's §10 (record of this part, as for the groundwork), `docs/vertical_slice.md` (scores of the package beside the prototype's)
- Test: `tests/test_examples.py`, `tests/test_docs.py` picks the page up

**Interfaces:**
- Produces: `climt_fv.dycore` exports `DycoreConfig, DycoreState, Column, Planet, Sources, tendency, step, run, max_stable_dt, totals, balanced_heights` and the modules `sources`, `thermo`, `cases`.

- [ ] **Step 1: Write** the page: what the model solves, the state, how to write a process (one worked example, condensation that rains out, with the budget printed), the scores, what does not conserve (entropy: by how much; energy in time; momentum over hills), and the limit of explicit sound
  (about 1 s for layers of 400 m). Its Python blocks run in under 20 s.
- [ ] **Step 2: Run** the whole suite, slow tests included, in parallel parts, and flake8. Expected: pass.
- [ ] **Step 3: Commit** `docs(dycore): the box model, how to add a process, and what it scores`

## After this plan

The acoustic sub-steps: prototype first, in `docs/`, since two choices in them are open (off-centring; whether damping is still needed now that rest is stable). Their tests are this plan's gates at steps 6 to 10 times longer. The Rayleigh–Bénard box can start on Tasks 1–6 as soon as they are merged; its plan
uses `planet.diluted()` for the dilute rung and `sources` for its rain and evaporation.
