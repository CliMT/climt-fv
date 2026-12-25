# Acoustic sub-steps in the dycore: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `DycoreConfig(..., n_acoustic=4)` lets the non-hydrostatic box take steps limited by sound along the horizontal and not by its thinnest layer: about 6 s per km of cell width in a slice, 4.5 s in three dimensions.

**Architecture:** `step` stays Wicker–Skamarock RK3. With `n_acoustic` each stage goes through the existing hook `integrate.ws_rk3(..., fast_step=, n_substeps=)`. `motion` hands out the quantities that it computes anyway, a new module `dycore/acoustic.py` linearises
sound about them and does one sub-step, and a new module `climt_fv/tridiagonal.py` solves for w. The explicit step stays the default and does not change.

**Tech stack:** Python ≥ 3.10, NumPy, optional JAX (float64), pytest, scipy (tests only), flake8.

**Spec:** `docs/acoustic_substeps.md` (the scheme, its measurements, the step limit in section 3) and `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md`, §6 and §8. **Start from the prototype** in
`docs/superpowers/specs/evidence/2026-12-25-acoustic-substeps/`: `acoustic.py` is the step, `amplify.py` the matrices of the stability scans. The prototype files stay as they are.

**Not in this plan:** sub-steps in the hydrostatic model, damping of the divergence, rotation and the sphere, returning as heat the energy that off-centring removes, tracers outside the state.

## Decisions taken here

The maintainer can change any of them before the work starts.

1. **Off-centring's energy is accepted, stated and bounded by a test** (0.35 W/m² in the density current at 400 m, 8×10⁻⁴ W/m² on climt's layers with cells of 10 km). Returning it as heat is untried and would need its own prototype.
2. **No damping of the divergence.** On squares it would lengthen the step from 2.0 to at most 2.4 in c Δt/Δx with 4 sub-steps, and alone it makes gravity waves grow.
3. **The step limit is c Δt √(Σ 1/Δx²) < 2.8 whatever the number of sub-steps,** so 4 is the number to recommend.
4. **`lax.scan` is allowed in `climt_fv/tridiagonal.py`** beside `driver.py`. The rule exists so that there is one run loop, and a sweep over the levels of a column is not one.
5. **`n_acoustic` with `hydrostatic=True` is refused.** Nothing has tested it.
6. **Off-centring is a static field of the configuration,** like the number of sub-steps, not a traced parameter: nobody has asked for a gradient in it.

## Global constraints

- `import climt_fv` loads NumPy only; no scipy at run time; jax is imported inside functions only. One implementation over `xp` (`climt_fv._xp.namespace`); float64. `jax.grad`, `jax.jvp` and `jax.jit` appear in tests, not in `climt_fv/dycore`.
- Imports point down only: `tridiagonal` is a model and imports core only.
- No physical constant is a literal in `climt_fv/dycore`, `cases/` excepted. No algorithmic parameter is a planet field or a module constant.
- **Without `n_acoustic` every result stays the same.** Never regenerate a golden fixture. Never loosen a bar silently: report the measured value and why.
- Arrays are (level, y, x), level 0 at the top; w on interfaces 0 … nz − 1, positive up, 0 at the ground.
- flake8, 120 columns: `climt_fv validation tests examples scripts`. Every public name goes in `HISTORY.rst` in the same commit. Commit messages, issues and pull requests say what changed in words, never by task number.
- **Everything runs on the efficiency cores:** `PYTHONPATH=$PWD OMP_NUM_THREADS=1 taskpolicy -b conda run -n climt-dev python -m pytest …`. Split long suites by file, at most 6 parts at a time. Over 5 s: `slow`. Needs JAX: `jax`. Benchmark: also `gate`.

## Review focus

1. **A three-dimensional box at the default step.** The prototype ran only slices, and 6 s per km is at the edge there. Noise in wind must not grow. Task 4.
2. **A configuration that cannot work** (`hydrostatic=True` with `n_acoustic`, an odd number, off-centring of −0.1 or 2): `ValueError` naming the field when the configuration is made. Task 2.
3. **Water with `limiter="monotone"`.** The face values are limited for the stage's fluxes, but the sub-steps move water with other fluxes. A dry layer must not become noticeably negative. Task 6.
4. **Hills.** The linear scans are over flat ground. Air at rest over a 1000 m hill must stay as quiet as with the explicit step. Tasks 3 and 6.
5. **Rain held over a step four times longer.** Mass and water must stay exact, and the energy error stated. Tasks 3 and 6.

## File structure

| File | Holds |
|---|---|
| `climt_fv/tridiagonal.py` (new) | `solve`: tridiagonal systems along the first axis |
| `climt_fv/dycore/config.py` | the fields `n_acoustic` and `off_centring` |
| `climt_fv/dycore/thermo.py` | `pressure_slopes`: derivatives of the pressure |
| `climt_fv/dycore/motion.py` | `Parts` and `motion_and_parts`: what `motion` computes on the way |
| `climt_fv/dycore/acoustic.py` (new) | sound linearised about a stage's state; one sub-step |
| `climt_fv/dycore/model.py` | `step` through the hook; the new limit in `max_stable_dt` |
| `tests/dycore_modes.py` (new) | amplification matrices of a sub-step and of a step |

---

### Task 1: the tridiagonal solver

**Files:** create `climt_fv/tridiagonal.py`, `tests/test_tridiagonal.py`, `tests/test_tridiagonal_jax.py`; modify `tests/test_layers.py` (`test_one_run_loop`), `tests/test_import_hygiene.py` (add `climt_fv.tridiagonal`), `AGENTS.md`, `HISTORY.rst`.

**Interfaces:** produces `tridiagonal.solve(below, diagonal, above, right) -> x` with below[k] x[k−1] + diagonal[k] x[k] + above[k] x[k+1] = right[k], k along axis 0. All four have the shape of `right`. `below[0]` and `above[-1]` are not read. No pivoting: the docstring says that the
diagonal must dominate.

- [ ] **Step 1: failing tests.** Random `below` and `above` in [−1, 1], `diagonal` = 2.5 + noise in [0, 1], shapes (1,), (2, 3), (28, 4, 5):

```python
def test_agrees_with_a_dense_solve(shape):          # np.linalg.solve column by column, rtol 1e-12
def test_the_corners_are_not_read(shape):           # nan in below[0] and above[-1] changes nothing
def test_the_arguments_are_not_changed():
# jax: solve under jit equals NumPy, rtol 1e-13; jax.grad of sum(x**2) in the diagonal is finite and agrees with a centred difference, rel 1e-6
```

- [ ] **Step 2: run** `pytest tests/test_tridiagonal.py tests/test_tridiagonal_jax.py -q`. Expected: fail, no module.
- [ ] **Step 3: implement** the Thomas algorithm: a loop over levels for NumPy, two `lax.scan`s for JAX arrays (`tridiagonal` in the prototype). Import jax inside the function.
- [ ] **Step 4:** in `test_one_run_loop` the allowed set becomes `{"climt_fv/driver.py", "climt_fv/tridiagonal.py"}`, and its docstring says why. In `AGENTS.md` take `climt_fv.tridiagonal` out of "not written yet". Run both files with `tests/test_layers.py tests/test_import_hygiene.py`.
  Expected: pass.
- [ ] **Step 5: commit** `feat(tridiagonal): solver for the implicit vertical step`

### Task 2: the configuration, and what the sub-steps need from the motion

**Files:** modify `climt_fv/dycore/config.py`, `thermo.py`, `motion.py`, `tests/golden/make_golden.py`, `tests/test_golden.py`, `HISTORY.rst`; create `tests/golden/dycore.npz`; tests in `tests/test_dycore_lattice.py`, `tests/test_dycore_thermo_jax.py`, `tests/test_dycore_motion.py`.

**Interfaces:**
- Produces: `DycoreConfig(..., n_acoustic: int | None = None, off_centring: float = .1)`, the last two fields. `n_acoustic` is the number of sub-steps in the last stage; None is the explicit step.
- Produces: `thermo.PressureSlopes(mass, entropy, water, depth)` and `thermo.pressure_slopes(mass, entropy, water, depth, p, planet) -> PressureSlopes`: the partial derivatives of the p of `pressure_temperature` with each argument, `water` a tuple; `depth` is −(c_p/c_v) p/depth.
- Produces: `motion.Parts(fluxes, carried, p, T, lift, unpaid_along, unpaid_down)` and `motion.motion_and_parts(state, slopes, mass_source, config, planet, column, *, return_heat=True) -> (rates, heat, parts)`. `motion` keeps its signature and returns the first two. `lift` is
  `slopes.z[:-1]` / interface mass, None if hydrostatic. `unpaid_along` holds, per direction, the final `along` less the pressure force; `unpaid_down` is the final `between` (J/kg).

- [ ] **Step 1: the golden fixture, before any edit of `climt_fv`.** Add `"dycore"` to `make_golden.NAMES` and a function `dycore()` that returns, for the four configurations below, every field of `tendency` and its heat, and every field and the `returned` of one `step` of
  `.5 * max_stable_dt` with the sources `held_source(state)` of `tests/test_dycore_model.py` (move that function to `tests/dycore_helpers.py` and import it where it was). States: `rough_state(config, Planet.earth(), species, hills=200.)`.

| shape | lattice | hydrostatic | species | scheme, limiter |
|---|---|---|---|---|
| (6, 1, 8) | squares | False | 2 | upwind3, None |
| (6, 5, 8) | squares | False | 0 | centred2, None |
| (5, 6, 6) | hexagons | False | 2 | weno5z, "monotone" |
| (6, 5, 8) | squares | True | 1 | upwind3, None |

  Run `python -m tests.golden.make_golden` (it does not overwrite the other files), add the test to `tests/test_golden.py`, run it, and commit: `test(dycore): golden fixture of the tendency and the explicit step`.
- [ ] **Step 2: failing tests.**

```python
@pytest.mark.parametrize("field, value", [("n_acoustic", 3), ("n_acoustic", 0), ("n_acoustic", 2.5), ("n_acoustic", True),
                                          ("off_centring", -.1), ("off_centring", 1.1), ("off_centring", float("nan"))])
def test_bad_acoustic_settings_name_the_field(field, value):       # ValueError, match=field, on a config with n_acoustic=4 otherwise
def test_sub_steps_are_for_the_non_hydrostatic_model():            # hydrostatic=True, n_acoustic=4: ValueError, match="hydrostatic"
def test_explicit_is_the_default():                                # DycoreConfig((4, 1, 5), 1e3).n_acoustic is None
# test_dycore_thermo_jax.py, species 0, 1, 2:
def test_pressure_slopes_are_the_derivatives_of_the_pressure(species):     # jax.grad of the sum of p in each argument, rtol 1e-11
# test_dycore_motion.py:
def test_the_parts_are_those_of_the_motion(config):
    # parts.p, parts.T equal pressure_temperature; parts.lift equals slopes.z[:-1] / interface_mass, or is None if hydrostatic; divergence of
    # parts.fluxes.across summed over the column = -(column sum of rates.mass - mass_source), 1e-13 of the terms. Task 3 tests the unpaid work.
```

- [ ] **Step 3: run** them. Expected: fail.
- [ ] **Step 4: implement.** The derivative formulas are in `frozen` of the prototype (`by_mass`, `by_entropy`, `by_water`, `by_depth`); the terms with ln p come from the dependence of the mixture on the water. `motion` calls `motion_and_parts`; no formula changes place or order.
- [ ] **Step 5: run** the three files, `tests/test_golden.py` and all of `tests/test_dycore_*.py` that are not slow. Expected: pass, the fixture to 1e-12.
- [ ] **Step 6: commit** `feat(dycore): settings of the acoustic sub-steps, and the motion's parts`

### Task 3: one sub-step, and the step made of them

**Files:** create `climt_fv/dycore/acoustic.py`, `tests/dycore_modes.py`, `tests/test_dycore_acoustic.py`, `tests/test_dycore_acoustic_jax.py`; modify `climt_fv/dycore/model.py` (`step`), `HISTORY.rst`.

**Interfaces:**
- Consumes: `tridiagonal.solve`, `thermo.pressure_slopes`, `motion.motion_and_parts`, `config.n_acoustic`, `config.off_centring`.
- Produces: `acoustic.Frozen(state, parts, heat, pressure, ground)` and `acoustic.frozen(state, parts, heat, slopes, planet) -> Frozen`; `pressure` is a `PressureSlopes`, `ground` is `slopes.z[-1]`.
- Produces: `acoustic.Moved(across, heat)`: the **whole** mass fluxes across the faces (those of the stage plus the departure), kg/m/s per direction, and the whole returned heat, W/m² per layer.
- Produces: `acoustic.sub_step(y, slow, frozen, dtau, config, planet, column) -> (DycoreState, Moved)`, and `acoustic.wind_departure(frozen, departure, p, config, planet, column)`, the accelerations by the pressure of the departures.
- `model.step` keeps its signature. With `n_acoustic` its `returned` is the box mean of the column sum of `Moved.heat`, averaged over the last stage's sub-steps.
- Produces (tests): `dycore_modes.Modes(p, spacing, wind=0., *, T=288., scheme="upwind3", columns=12, off_centring=.1)` with `rate(wave)`, `sub_step(wave, dtau) -> (own, from_stage)`, `step(wave, dt, n)`, `growth(dt, n) -> (per hour, wavelength in cells, frequency)`, and
  `climts_layers(nz=28, lid=20.)`. Port of `amplify.py` without the damping, so without the pressure of the sub-step before. It calls the package's functions and holds no numerics of its own.

- [ ] **Step 1: failing tests.** `rough_state` over hills of 100 m with 2 waters on a slice, squares and hexagons where nothing else is said; `n_acoustic=4`; dt = 2 × the `max_stable_dt` of the same configuration without `n_acoustic`, unless given. **Call `step`, not `run`:** until Task 4 `run` refuses anything longer than the explicit limit.

```python
# at rest, Modes(np.linspace(1e3, 1e5, 11), 1e3) and Modes(climts_layers(), 1e3), wave 2 pi / 6
def test_the_sub_steps_hold_all_of_sound_at_rest(layers):
    # off_centring 0: |(own - 1)/dtau - rate| / |rate| falls by > 5 from dtau = 1e-2 to 1e-3 s and is < 1e-2 at 1e-3; |from_stage| < 1e-6 |own - 1|
def test_a_step_at_rest_is_its_sub_steps(layers):    # step(wave, 6., 4) = own(1.5)^4, 1e-5 of the largest entry
def test_without_the_heat_of_the_exchange_sound_grows(monkeypatch):
    # negative control: the departure's heat left out of the entropy; 10 equal layers, 6 s: growth > 1 per hour (prototype 2 to 4)
# the step
def test_short_split_steps_approach_explicit_ones():     # largest difference of one split and one explicit step, each field: falls by > 3.5 when dt is halved from 1/4 of the explicit limit
def test_mass_and_water_are_exact():                 # 50 steps with held_source: 1e-13 relative, as in test_dycore_model.py
def test_uniform_water_stays_uniform():              # q = 0.3, 20 steps: water = 0.3 x mass, 1e-13
def test_the_returned_flux_moves_the_mass():         # ws_rk3 called as in step, no sources: column sum of new - old = -dt x column sum of divergence(mean across), 1e-13 of the terms
def test_the_pressure_of_the_departures_pushes_no_net_momentum():      # flat ground: sum of face mass x wind_departure, 1e-13 of the terms
def test_x_and_y_are_alike():                        # transposed state on squares, 1e-10
def test_rest_over_a_hill_stays():                   # cases.hill(10), 20 steps of 6 s: largest |u| < 0.70 m/s (the bar of the explicit gate)
# jax
def test_numpy_and_jax_agree(lattice):               # 10 steps, step jitted with the config static, 1e-10
def test_the_gradient_is_finite():                   # slow: jax.grad of the final energy in g0 after 2 steps, against a centred difference, rel 1e-5
```

- [ ] **Step 2: run**, expected: fail.
- [ ] **Step 3: implement `acoustic.py`** from the prototype's `pressure_departure`, `wind_departure_rate`, `moved_by` and `sub_step` with damping 0. Order in a sub-step: wind with the old pressure; mass, entropy, waters and the horizontal part of z with the new wind; then w and z
  together. With s = (1 + off_centring)/2, P = −∂p/∂(depth) and m the interface mass, the rows for w are

      diagonal m_k + (s dtau)² (P_(k−1) + P_k),   below −(s dtau)² P_(k−1),   above −(s dtau)² P_k,   P_(−1) = 0, w = 0 at the ground

  divided by m_k. **The heat that the departures' fluxes and exchange return goes into the entropy inside the sub-step.** Use the private helpers of `motion.py` as `motion._name`, so that the tests can replace them; do not copy them.
- [ ] **Step 4: implement `step`.** With `n_acoustic`, `rhs(stage)` returns (rates + held sources, `frozen(...)`) from one call of `motion_and_parts`, and `ws_rk3` gets `fast_step` and `n_substeps`. Without it the code path is the present one. The docstring says that off-centring removes energy.
- [ ] **Step 5: run** both new files, `tests/test_golden.py`, `tests/test_dycore_model.py` and `tests/test_dycore_model_jax.py`. Expected: pass. If a bar that the prototype did not measure fails (`short_split_steps`), report the value and the reason before changing it.
- [ ] **Step 6: commit** `feat(dycore): acoustic sub-steps in the non-hydrostatic step`

### Task 4: how long the step may be

**Files:** modify `climt_fv/dycore/model.py` (`max_stable_dt`, `run`'s docstring), `HISTORY.rst`; tests in `tests/test_dycore_acoustic.py`, `tests/test_dycore_acoustic_jax.py`.

**Interfaces:** `max_stable_dt(state, config, planet, *, safety=.8, column=None)`. Without `n_acoustic` nothing changes and `column` is not read. With it

    1 / limit = (c + |wind|) √(Σ 1/Δx²) / min(n_acoustic, 2.8) + max(|exchange| / mass)

c and Σ 1/Δx² are the present ones; |wind| is the largest horizontal component, without w. *exchange* is `_mass_fluxes(...).down` between two layers and *mass* the smaller of theirs: vertical advection stays explicit, and no layer may pass on all its mass in one step. It needs the column's
shares: `column=None` with `n_acoustic` takes each layer's share of the box's mass. `run` passes its column.

- [ ] **Step 1: failing tests.**

```python
def test_the_limit_with_sub_steps(shape, lattice, inverse_squares):    # the formula above, rel 1e-13, on slice, squares, hexagons; n = 2 and 4
def test_thin_layers_no_longer_limit_the_step():     # climt's 28 layers, 20 m/s: 1 km > 50 x the explicit limit, 10 km > 500 x
def test_more_sub_steps_do_not_lengthen_the_step():  # n = 4 and 12: equal
def test_exchange_between_layers_shortens_the_step():        # the overturning wind of test_dycore_model.overturned at 200 m/s
def test_run_refuses_a_longer_step():                # ValueError with both numbers
# jax, slow: 10 layers of equal mass, lid 10 hPa, 288 K, cells of 1 km, wind 20 m/s in every direction, noise of 1e-6 m/s in the wind
@pytest.mark.parametrize("shape, lattice", [((10, 1, 12), "squares"), ((10, 12, 12), "squares"), ((10, 12, 12), "hexagons")])
def test_noise_does_not_grow_at_the_limit(shape, lattice):   # safety=1, 400 steps: largest |u - mean| at the end < at the start
def test_noise_grows_beyond_the_limit(shape, lattice):       # negative control: 1.5 x the limit through step, 100 steps: > 10 x the start
```

- [ ] **Step 2: run**, expected: fail. **Step 3: implement.** 2.8 is a named constant of `model.py` beside `_RK3_IMAGINARY`, with its source: `docs/acoustic_substeps.md`, section 3.
- [ ] **Step 4: run.** Expected: pass. The 2.8 comes from a model of one layer. If noise grows at the limit in the full model, find the largest quiet value for the three lattices, use the smallest, and correct section 3 of the page. Do not shorten the test.
- [ ] **Step 5: commit** `feat(dycore): the step limit with acoustic sub-steps`

### Task 5: nothing grows, on uneven layers either

**Files:** create `tests/test_dycore_acoustic_stability.py`.

**Interfaces:** consumes `Modes` and `climts_layers` of `tests/dycore_modes.py`. Growth is per hour, `Modes.growth(6. * spacing / 1e3, 4)`.

- [ ] **Step 1: write the tests.** Grids: "equal" = 10 layers of equal mass, lid 10 hPa; "top" and "ground" = the same with the top or the lowest layer split into 4; "climt" = `climts_layers()`; "extreme" = the 14 layers `EXTREME` of `tests/test_dycore_stability.py`.

```python
@pytest.mark.parametrize("grid", ("equal", "top", "ground"))
@pytest.mark.parametrize("wind", (0., 20., 60.))
def test_no_mode_grows(grid, wind):                  # 1 km: < 1e-4
@pytest.mark.slow
@pytest.mark.parametrize("spacing", (1e3, 1e4, 1e5))
def test_no_mode_grows_in_climts_layers(spacing, wind):      # < 1e-4 (prototype 2e-5 at 1 km, 0 beyond)
def test_without_off_centring_sound_grows_in_wind():         # negative control: climt, 1 km, off_centring 0, 60 m/s: > 1 (prototype 25)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known limitation: extremely uneven layers")
def test_no_mode_grows_in_extremely_uneven_layers():         # 1 km, at rest: < 1e-4 (prototype 0.19)
```

- [ ] **Step 2: run** them. Expected: pass, the last one as an expected failure. These test Task 3's code, so a failure is a finding: compare with the prototype's `rest.py` and `wind.py` on the same grid first.
- [ ] **Step 3: commit** `test(dycore): the split step leaves air at rest and uniform wind alone`

### Task 6: the benchmarks at the longer step

**Files:** create `tests/test_dycore_acoustic_gates.py` (`slow`, `gate`, `jax`); modify `tests/test_dycore_gates.py` only to let its helpers be imported; tests of water in `tests/test_dycore_acoustic.py`.

**Interfaces:** every case is that of `cases.slice` with `dataclasses.replace(config, n_acoustic=4)`. *Unaccounted energy* is the change of `total_energy` less the integrated `sources.energy`, J/m².

- [ ] **Step 1: write the gates.** Steps and values are the prototype's (`docs/acoustic_substeps.md`, sections 4 and 5); the bars on errors are those of the explicit gates, those on energy 1.25 × the prototype's.

| test | step | bar |
|---|---|---|
| `test_waves` nz = 10, 20, 40 | 6, 3, 1.5 s | `WAVE_BARS[False]`; error of T′ falls by > 3 per halving |
| `test_rest_for_three_hours` | 6 s | largest wind < 0.70 m/s after 1 and 3 h; after 3 h < 1.2 × after 1 h |
| `test_density_current` 400, 200 m | 2.4, 1.2 s | front within 20 m of 15 420 and 15 475 m; asymmetry < 1e-6 K; mass 1e-13; unaccounted energy between −395 and 0, −225 and 0 J/m² |
| `test_warm_bubble` 250 m, 300 s | 1.5 s | largest w within 0.5 % of the explicit step's |
| `test_rain`, the rate of `_condensation` in the explicit gates, 600 s | 1.5 s | largest w within 0.5 % of the explicit step's; mass and vapour lost − sink < 1e-12 of the column's mass; unaccounted energy above −170 J/m² and falling by > 1.5 at half the step |
| `test_hexagons_and_squares_agree` 300 s, three dimensions | `max_stable_dt` | largest w within 5 % of each other, and each within 1 % of its explicit run |
| `test_climts_layers_quieten`, 28 layers, 16 cells of 10 km, 20 m/s, noise of 1 m/s | 60 s, one day | largest \|u − mean\| at the end < at the start |

- [ ] **Step 2: write the test of water.** `overturned` of `tests/test_dycore_model.py` with `n_acoustic=4` at the longest step of `max_stable_dt`, a dry end layer beside vapour of 0.01, `limiter` None and "monotone":

```python
def test_the_limiter_keeps_a_dry_layer_nearly_dry(end):      # lowest q with "monotone" > lowest without a limiter / 10; print both
```

  Nobody has measured this. The bar says that the limiter still does most of its work. If it holds to −1e-16 as in the explicit step, tighten the test to that. If the bar fails, stop and report: the cure (moving water with the mean fluxes of the stage) changes the design.
- [ ] **Step 3: run** by file and case, at most 6 at a time. Expected: pass. If a bar fails, find out why; do not widen it.
- [ ] **Step 4: commit** `test(dycore): benchmarks with acoustic sub-steps`

### Task 7: the documentation

**Files:** modify `docs/dycore_box.md`, `docs/acoustic_substeps.md`, `docs/superpowers/specs/2026-12-23-compressible-dycore-design.md`, `AGENTS.md`, `README.md`, `examples/density_current.py`, `HISTORY.rst`; test `tests/test_examples.py`.

- [ ] **Step 1: `docs/dycore_box.md`.** "The limit of explicit sound" becomes "How long a step may be", with a runnable block that prints `max_stable_dt` of climt's 28 layers at 1 and 10 km, with and without `n_acoustic=4`. It says when to use the sub-steps, that more than 4 gain nothing and why, that
  the hydrostatic model refuses them, and what the limiter holds (Task 6). "What is not conserved" gains the energy that off-centring removes, with the numbers of Task 6. The scores get a column for the split step.
- [ ] **Step 2: `docs/acoustic_substeps.md`** says at its top that the scheme is now in the package, and gets the limit measured in the full model (Task 4). The prototype's numbers stay.
- [ ] **Step 3: the rest.** The design's §10 gets a record: what was built, what departs from this plan. `AGENTS.md`: the fast step is written (`climt_fv.dycore.acoustic`). `README.md`: the dycore is no longer "designed but not written yet". `examples/density_current.py` gets `--substeps N` (default none).
- [ ] **Step 4: run** the whole suite in parallel parts, slow tests included, and flake8. Expected: pass. Measure and write down the cost of a split step against an explicit one on the density current at 200 m (prototype: 1.3 to 1.6 times).
- [ ] **Step 5: commit** `docs(dycore): long steps with acoustic sub-steps`

## Tests still to run

*Added 2026-12-25.* The whole suite ran on 18c845e, before the last small fixes, which ran their own tests only, and before `main` was merged in (2541 passed; one failure that also occurs without this branch, in
`tests/test_dycore_schemes_script.py`). The run on the merged tree (e99c05e, with shallow water on the sphere) was stopped part way by the maintainer. Start nothing here without the maintainer's word.

- [ ] **On the merged tree**, on the efficiency cores, at most 6 files at a time. 100 files of `tests/test_<name>.py` had not started:

`benard_moist`, `benard_pressure`, `benard_runs`, `benard_stress_script`, `benard_walls`, `sphere_gates`,
`sphere_model`, `sphere_model_jax`, `sphere_operators`, `sphere_transport`, `sw_damping`, `sw_gyres`, `sw_model`,
`sw_model_jax`, `sw_nonlinear`, `sw_operators`, `sw_params`, `sw_phys`, `sw_phys_jax`, `sw_sponge`, `sw_waves`,
`sw_wind`, `sw_wind_jax`, `cgrid`, `cgrid_jax`, `departure`, `departure_jax`, `docs`, `driver`, `driver_jax`,
`dycore_acoustic`, `dycore_acoustic_stability`, `dycore_api`, `dycore_cases`, `dycore_energy`, `dycore_energy_jax`,
`dycore_equations`, `dycore_lattice`, `dycore_lattice_jax`, `dycore_model`, `dycore_motion`, `dycore_motion_jax`,
`dycore_page_jax`, `dycore_pieces`, `dycore_pieces_jax`, `dycore_schemes_script`, `dycore_sources`,
`dycore_sources_jax`, `dycore_stability`, `dycore_thermo`, `dycore_thermo_jax`, `examples`, `face_values`,
`face_values_jax`, `fast_step`, `fast_step_jax`, `ffsl_courant`, `ffsl_courant_jax`, `ffsl_mass`, `ffsl_mass_jax`,
`filters`, `filters_jax`, `golden`, `grid_cartesian`, `grid_cartesian_jax`, `grid_latlon`, `grid_latlon_deep`,
`grid_latlon_jax`, `import_hygiene`, `layers`, `lcs_domain`, `lcs_driver`, `lcs_driver_jax`, `lcs_equatorial_gates`,
`lcs_wave_gates`, `lcs_waves`, `limiter_per_tracer`, `limiter_per_tracer_jax`, `limiters`, `limiters_jax`, `mol`,
`mol_jax`, `order_reduction`, `order_reduction_jax`, `positivity_mol`, `positivity_mol_jax`, `reconstruct_linear`,
`reconstruct_linear_jax`, `reconstruct_weno`, `reconstruct_weno_jax`, `split_sweeps`, `split_sweeps_jax`, `stencil`,
`tridiagonal`, `tridiagonal_jax`, `vertical`, `vertical_jax`, `walls`, `xp`, `xp_jax`

- [ ] **Files that had started** when the run was stopped, and were left to finish: `dycore_model_jax`, `dycore_acoustic_gates`, `dycore_acoustic_jax`, `dycore_gates`, `benard_gates`, `benard_jax`. All but
  `dycore_model_jax` have passed; it was still running at 21:20 and has to be run again if it left no result. `benard_dry` and `tests/validation` passed too.

## After this plan

- Returning the energy that off-centring removes as heat, layer by layer, if the maintainer wants the budget closed. Prototype first.
- The violent start with nearly pure vapour, whose energy error the Rayleigh–Bénard design suspects to be sound: run it with the sub-steps.
- Sub-steps with rotation on the sphere. Without damping a resting rotating sphere already showed growth at long steps (design, §12), so damping has to be looked at again there.
- The momentum that the sub-steps leave behind: the term, its evidence and the tests it needs are in https://github.com/CliMT/climt-fv/issues/20.
