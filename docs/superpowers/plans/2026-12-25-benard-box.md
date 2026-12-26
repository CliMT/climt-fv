# Rayleigh–Bénard hierarchy, compressible box — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement
> this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Status: decided by the maintainer on 2026-12-25; built on `feature/benard-box`, but for the runs of Task 7
> ([issue 63](https://github.com/CliMT/climt-fv/issues/63)).** It replaces `2026-12-23-benard-box.md`. Start in a fresh session, on a new branch
> from
> `main` that has pull requests 12 (dycore: air at rest over uneven layers) and 13 (Bénard: infinite parameters) and this plan. Check first that both
> are
> merged. Pull request 12 also changes layers of equal depth, so record no number without it.

**Goal:** Convection in a doubly periodic box between a slab and a lid, on the equations of `climt_fv.dycore`: dry, with a dilute vapour, or with
vapour
and rain that have weight; hydrostatic or not; with budgets of energy, mass, water and entropy that name every process.

**Architecture:** `climt_fv.dycore` moves the air and turns what a process brings into rates of change; nothing of that is rebuilt. `climt_fv.benard`
adds
three modules: `physics` (what each process brings, and what the slab gets), `entropy` (the budget by process) and `box` (a state of air, slab and
ledger, its
step on `dycore.step`, its run on `climt_fv.driver.run`). `dycore.run` is not used, because its processes see only the air and cannot carry a slab.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8.

**Spec:** `docs/superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md` (§2, §6, §7), on `2026-12-23-dycore-equation-set.md`.

**Prototype:** `docs/superpowers/specs/evidence/2026-12-25-benard-box/`: `box_on_dycore.py` is `lattice.py` (2026-12-23) carried over to the dycore.
Its output is
in `README.md` there: space budgets, the energy and entropy gaps against the step, the Boussinesq limit, time to balance and cost. Not yet tried with
it: the limit of little
vapour, nearly pure vapour, and the negative controls. The formulas are to be taken from it. Prototypes are never edited or removed.

## Decided on 2026-12-25

1. **The entropy budget is optional, and on in the box simulations,** above all with vapour that has weight. Over 200 s the budget with rain closes to
   0.02 %
   of its terms when they are taken at every step, and to 0.4 % when taken at every tenth, so they are summed at every step. That costs one more
   evaluation of the motion beside the three of a step. The option in `BoxConfig` is off by default; the cases switch it on for `"dry"` and `"full"`.
   Dilute air has no closed entropy budget, so there it stays off.
2. **Two additions to the dycore's public names:** the module `energy` (the entropy budget needs `energy.slopes`) and the helpers `ahead` and `behind`
   (conduction needs neighbours on either lattice). No behaviour changes. The dycore session knows and has no plan to rename them.
3. **Plates and molecular viscosity only for dry air.** They serve one purpose, the comparison with the Boussinesq model (design, choice 8).
4. **The stress table runs under strong forcing:** cooling over 6 hours and a transfer velocity of 0.1 m/s, not 40 days and 0.01 m/s. A 12³ box then
   comes
   to within 3 to 6 % of balance in a day of model time; with weak forcing it takes weeks. Grid: 16 × 24 × 24 cells over 8 km × 32 km × 32 km.
   *Estimate*
   from the measured cost per step: 3 to 5 hours of computing in all, three runs at a time.
5. **All four of Pauluis & Held's runs,** moist (60 days) and dry (40 days), hydrostatic and not, on a machine that the maintainer adds in the week
   after
   2026-12-25. *Estimate* at the laptop's speed under load, with the entropy budget: about 3 and 1.5 hours hydrostatic, 5 and 2.5 days not. So the
   runs must
   be able to stop and go on (Task 7).

## Global Constraints

- `import climt_fv` loads NumPy only. One code path for NumPy and JAX through `climt_fv.dycore.namespace`; float64; no in-place writes. `lax.scan`
  appears only in `climt_fv/driver.py`.
- `climt_fv.benard` imports from the dycore only what `climt_fv/dycore/__init__.py` exports (`tests/test_layers.py`). The dycore never imports
  `benard`.
- No physical constants (9.81, 9.80665, 287., 1004., 461.5, 1860., 2.5e6, 2.501e6) in `climt_fv/benard` outside `cases.py`: they come from `Planet`
  and `BoxParams`. The fitted
  numbers of `drops.py` are named module constants in `physics.py`, with their source.
- Arrays are (level, y, x), **level 0 at the top**, as in the dycore. (The Boussinesq model has level 0 at the bottom; the docstrings of both say so.)
- Fluxes and sources are positive when they bring something to the air; what enters the slab is positive into the slab. Budgets are box means per unit
  area.
- `step`, `run`, `budget` and `max_stable_dt` of the box stay in `climt_fv.benard.box`; the package exports the module `box`, not these names. The
  switch is `hydrostatic=False`.
- Layers of equal depth in every case (`docs/dycore_box.md`, known limitation).
- **Never divide by the vapour or by the relative humidity:** third-order faces make the vapour slightly negative in very dry air.
- flake8 with `max-line-length = 120`, `extend-ignore = E203`. Every public name goes in `HISTORY.rst` in the same commit. Commit messages in words.
  No push without the maintainer's word.
- Tests: `PYTHONPATH=$PWD OMP_NUM_THREADS=1 conda run -n climt-dev python -m pytest …`. Over 5 s: `slow`. Needs JAX: `jax`. `tests/test_golden.py`
  passes after every task.

## Review Focus

- **Air that boils** (saturation pressure ≥ pressure) or is pure vapour: the saturation mass fraction is exactly 1 and nothing is infinite. Test in
  Task 1.
- **Slightly negative vapour or rain**, as transport leaves it: every rate stays finite, and no rain falls or evaporates from it. Test in Task 1.
- **A slab that runs dry** stops evaporating at zero water and never goes below. Test in Task 2.
- **A step longer than the condensation time, or rain falling more than a layer in a step:** refused with a `ValueError` that names the cause, not a
  slowly growing error. Test in Task 3.
- **Dilute mode with much vapour** (saturation mass fraction at the ground above 0.1) runs and is wrong by tens of kelvin: the case warns. Test in
  Task 5.

---

### Task 1: Saturation, rain and radiation

**Files:**
- Create: `climt_fv/benard/physics.py`
- Test: `tests/test_benard_physics.py`

**Interfaces:**
- Consumes: `climt_fv.dycore`: `Planet, Sources, sources, thermo, namespace`.
- Produces: `BoxParams`, a NamedTuple: `planet, e_ref, exchange, tau, t_rad, tau_rad, slab_heat, t_ground, viscosity=0., prandtl=1., t_lid=0.`; units
  in its docstring: saturation
  pressure at `planet.t_ref` in Pa, m/s, s, K, s, J/m²/K, K, kg/m/s, –, K. `tau_rad=inf` switches radiation off.
- Produces, with `kind` one of `"dry"`, `"dilute"`, `"full"`:
  `air_planet(kind, planet)` (the constants the dycore gets: `planet.diluted()` if dilute);
  `saturation_pressure(T, kind, params)`; `saturation(p, T, mass, water, kind, params)` (mass fraction);
  `fall_speed(content, density)` (m/s); `evaporation_rate(content, density, T, p, e_s, r_vap)` (kg/m³/s per unit of 1 − H);
  `in_air(state, kind, config, params) -> (dict[str, Sources], Fallen)`. Keys: `"radiation"`, and with water `"condensation"`, and if full
  `"rain evaporating"`, `"falling rain"`.

- [ ] **Step 1: Write the failing tests**, on `rough_state` of `tests/dycore_helpers.py`, NumPy:

```python
def test_saturation_pressure_obeys_clausius_clapeyron(kind):      # d ln e/dT = L(T)/(r_vap T2) by central difference, rtol 1e-6;
    ...                                                           # L is thermo.latent_heat if full, planet.latent_ref if dilute
def test_boiling_air_saturates_at_one():                          # e_ref 1e6 Pa: saturation == 1. everywhere, all rates finite
def test_a_little_negative_water_gives_no_rain_and_no_infinity(): # vapour and rain -1e-6 of the mass: finite; falling flux 0; rain evaporating 0
def test_the_drops_fit():
    assert fall_speed(1e-3, 1.16) == pytest.approx(21.93 * 1e-3**.1911 * 1.16**-.380)
def test_dilute_rain_has_no_weight():                             # Sources.mass is 0; energy is latent_ref x rate; vapour leaves
def test_condensation_moves_no_energy_and_no_mass():              # full: energy 0, mass 0, vapour lost = rain gained
def test_rain_never_evaporates_faster_than_tau():                 # rate <= rain / tau, and 0 where H >= 1
def test_what_falls_out_reaches_the_ground():                     # full: box sum of mass and energy + Fallen = 0 to 1e-14 of the terms
```

- [ ] **Step 2: Run** `pytest tests/test_benard_physics.py -v`. Expected: FAIL, no module `physics`.
- [ ] **Step 3: Implement**, formulas from the prototype's functions of the same purpose. Condensation = mass · max(q − q_s, 0)/tau. Radiation = −mass
  · c_p (T − t_rad)/tau_rad.
  Relative humidity = q r_vap p/(R e_s), with R that of the mixture. Rain leaves at once in dilute mode and is returned as
  `Fallen(mass=rate summed over the column, energy=0, momentum=0)`.
- [ ] **Step 4: Run** again, expected: pass. **Step 5: Commit** `feat(benard): saturation, rain that falls and evaporates, and cooling to space`.

### Task 2: The ground

**Files:**
- Modify: `climt_fv/benard/physics.py`, `climt_fv/dycore/__init__.py` (export `energy`, `ahead`, `behind`), `HISTORY.rst`
- Test: `tests/test_benard_ground.py`

**Interfaces:**
- Produces: `Slab(energy, water)`, J/m² and kg/m² on (ny, nx); `slab_at(T, water, kind, params) -> Slab`; `slab_temperature(slab, kind, params)`, the
  inverse.
- Produces: `physics(air, slab, dt, kind, surface, config, params) -> (dict[str, Sources], Ground)`: those of `in_air` and `"sensible heat"`,
  `"friction"`, with water `"evaporation"`.
  `Ground(energy, water, rain, evaporation, lid_heat)` on (ny, nx); the first two are what the slab gains per second, `lid_heat` is what comes in
  through the lid.
- `surface`: `"slab"` (transfer velocity, temperature from the slab), `"fixed"` (the same at `t_ground`, and the ground never runs dry), `"plates"`
  (dry only: conduction and no slip at
  `t_ground` and `t_lid`, and `viscosity` in the air). The slab books what crosses the ground whatever `surface` is.

- [ ] **Step 1: Write the failing tests**, over kinds × surfaces × lattices × hydrostatic or not:

```python
def test_slab_temperature_inverts_slab_at(kind): ...                  # rtol 1e-13, water 0 and 100 kg/m2
def test_nothing_is_created(kind, surface, lattice, hydrostatic):
    # rates from dycore.tendency with the summed sources: energy of air + slab - radiation - lid heat, mass, water: each below 1e-14 of its terms
def test_friction_states_no_energy(): ...                             # its Sources.energy is 0 and it slows a uniform wind
def test_vapour_leaves_the_ground_at_rest_at_its_temperature(): ...   # equals sources.from_ground(rate, slab temperature, ...)
def test_a_nearly_dry_slab_never_goes_negative():                     # water 1e-3 kg/m2, dt 10 s, exchange 1 m/s
    assert np.all(slab.water + dt * ground.water >= 0)
def test_no_evaporation_at_equal_vapour_pressure(): ...
def test_plates_refuse_moist_air(): ...                               # ValueError naming surface="plates"
```

  The energy of dilute air counts `latent_ref` per kg of vapour on top of `totals(...).energy`. On hexagons a face has 2/3 of the weight in the
  kinetic energy
  (`config.geometry.weight`); leaving it out of the check shows up as a false gap of 4×10⁻⁴.
- [ ] **Step 2: Run**, expected: FAIL. **Step 3: Implement** after the prototype's `physics`, `slab_at`, `slab_temperature`, and `molecular` in
  `box_limits.py` for the plates.
  Evaporation = exchange · (e_s(T_s) − e_air)/(r_vap T_1), at most slab water/dt with `"slab"`; r_vap is that of the real planet, also if dilute.
- [ ] **Step 4: Run** this file, `tests/test_layers.py` and the fast dycore tests, expected: pass. **Step 5: Commit**
  `feat(benard): a slab, fixed ground or plates under the compressible box`.

### Task 3: The box: state, step, run, budget

**Files:**
- Create: `climt_fv/benard/box.py`; modify `climt_fv/benard/__init__.py` (export `box`, `BoxParams`), `HISTORY.rst`
- Test: `tests/test_benard_box.py`, `tests/test_benard_box_jax.py`

**Interfaces:**
- Produces: `BoxConfig(dycore: DycoreConfig, kind="dry", surface="slab", entropy=False)`, frozen and hashable. It refuses an unknown name and
  `"plates"` with moist air.
- Produces: `BoxState(air: DycoreState, slab: Slab, ledger: Ledger)`; `Ledger(radiation, lid_heat, rain, evaporation, returned, entropy)`: time
  integrals of box means, `returned` from
  `dycore.step`, `entropy` `()` until Task 4.
- Produces: `step(state, config, params, column, dt) -> BoxState`;
  `run(state, config, params, column, dt, nsteps, *, save_every=None, check_every=200) -> RunResult`;
  `max_stable_dt(state, config, params, column, *, safety=0.8)`.
- Produces: `budget(before, after, config, params, column, time) -> dict` with `energy` in W/m², `mass` and `water` in kg/m²: what is not accounted
  for.

- [ ] **Step 1: Write the failing tests**

```python
def test_mass_and_water_over_a_run(kind):            # 8x6x6 cells, 50 steps: mass < 1e-9 kg/m2 of 1e4, water < 1e-11
def test_dry_air_in_the_moist_model_is_the_dry_model():   # full, no vapour, no rain, slab water 0: every field equals "dry" to rtol 1e-12
def test_a_step_longer_than_tau_is_refused(): ...    # ValueError naming tau
def test_rain_through_a_layer_in_one_step_is_refused(): ...   # at the start ValueError; later FloatingPointError from the run's guard, both naming the fall speed
def test_max_stable_dt_is_the_smallest_limit(): ...  # sound; tau; depth/fall speed; viscosity: each made the smallest in turn
def test_numpy_and_jax_agree(kind): ...              # rtol 1e-12 after 20 steps (jax)
def test_runs_that_differ_in_params_share_one_compilation(): ...      # jax
```

- [ ] **Step 2: Run**, expected: FAIL. **Step 3: Implement.** `step`: `physics` once at the start of the step, `dycore.step` with `sources.add(*...)`
  and `air_planet(kind, params.planet)`, slab
  and ledger forward with the same rates. A first state is balanced before it reaches `physics`, as in the prototype's `balanced`; `dycore.step`
  returns balanced ones. Health: the dycore's
  conditions and the largest fall speed · dt/depth. Viscous limit: 2.5/(4 ν (Σ1/dx² + 1/dz²)).
- [ ] **Step 4: Run**, expected: pass. **Step 5: Commit** `feat(benard): the compressible box with its slab and ledger`.

### Task 4: The entropy budget

**Files:**
- Create: `climt_fv/benard/entropy.py`; modify `climt_fv/benard/box.py`, `climt_fv/benard/__init__.py`, `HISTORY.rst`
- Test: `tests/test_benard_entropy.py`

**Interfaces:**
- Produces: `total(air, params)`, the box mean of the entropy of the air in J/m²/K;
  `terms(state, config, params, column, dt) -> Entropy(exchange: dict, production: dict)`, W/m²/K, keys those of `physics` and
  `"scheme: returned heat"`, `"scheme: mixing"`. For dry and full; dilute raises `ValueError`, because its budget is not closed (design, choice 9).
- With `BoxConfig(entropy=True)` the ledger's `entropy` holds the time integral of `terms`, and `box.budget` gains `entropy` in W/m²/K.

- [ ] **Step 1: Write the failing tests**, squares and hexagons, rough states with condensing and evaporating layers:

```python
def test_exchange_and_production_make_up_the_change():    # against the entropy slopes times dycore.tendency: gap < 1e-14 of the terms
def test_total_has_the_slopes_it_is_built_from():         # central difference of total along mass, entropy, vapour, rain: rtol 1e-7
def test_each_process_against_its_formula(process):       # rtol 1e-9, no wind; formulas below
def test_sensible_heat_condensation_and_drag_only_produce():   # production >= 0 at every random seed of 20
def test_dilute_is_refused(): ...
```

  Formulas (design §6.1; `lattice_runs.py entropy` writes them out): condensation C r_vap ln H; rain evaporating −E r_vap ln H; sensible heat Q
  (1/T_air − 1/T_s); falling rain and evaporation from
  the ground as in the variables `drag`, `crossing`, `warm`, `lifted` there.
- [ ] **Step 2: Run**, expected: FAIL. **Step 3: Implement** after the prototype's `entropy_slopes` and `entropy_budget`: a process's production is
  the change it makes less what it brings.
  Scheme heat = heat/T; scheme mixing = the change by motion less that.
- [ ] **Step 4: Run**, expected: pass. **Step 5: Commit** `feat(benard): the entropy budget of the box, process by process`.

### Task 5: Cases and gates

**Files:**
- Modify: `climt_fv/benard/cases.py`, `HISTORY.rst`
- Test: `tests/test_benard_box_cases.py`, `tests/test_benard_box_gates.py`

**Interfaces:** each case returns `(config, params, column, state)`, NumPy, layers of equal depth, constants `Planet.earth()`.
- `compressible_box(kind="full", cells=(16, 24, 24), depth=8e3, width=32e3, lattice="squares", hydrostatic=False, scheme="upwind3", limiter=None,
  e_ref=3533., exchange=.1, tau=20.,
  tau_rad=21600., surface="slab", t_ground=300., slab_heat=1e8, slab_water=1e3, humidity=.8, noise=.5, entropy=None,
  seed=0)`: lapse rate 6.5 K/km, `t_rad` 200 K. `entropy=None` means on, except in dilute air. On hexagons `width` is
  the side of the rhombus. Warns (`UserWarning`) if dilute and the saturation mass fraction at the ground exceeds 0.1.
- `thin_layer(ra, contrast=.1, adiabatic=.5, cells=24, hydrostatic=False, scheme="centred2")`: a dry slice between plates, one roll with k = 2π, as in
  `box_limits.py thin`; and
  `superadiabatic_nusselt(lid_heat, config, params, column, state)`.
- `pauluis_held(kind, columns=128, levels=40, scheme="upwind3", hydrostatic=True)`: 18 km deep, 2 km between columns, ground fixed at 298.15 K,
  exchange 0.01 m/s, cooling to 200 K over
  40 days, lapse rate 6.5 K/km (full) or 9.7 (dry), humidity 0.6, entropy budget on.

- [ ] **Step 1: Write the failing tests** of the cases: shapes, equal depths to 1 %, no tendency of w in the mean state, the warning, the names of
  refused arguments.
- [ ] **Step 2: Run**, expected: FAIL. **Step 3: Implement.** **Step 4: Run**, expected: pass.
- [ ] **Step 5: Write the gates** (`slow`, `jax`); 12³ cells of 667 m after 1200 s at 0.8 s, then 200 s, unless said. In brackets what the prototype
  gave with pull request 12;
  the last two were measured only with the first prototype, `box.py`, so their bars may need the maintainer's decision:

```python
def test_energy_gap_halves_with_the_step(hydrostatic):    # full, 0.8 and 0.4 s: ratio 1.8-2.2 and gap < 0.2 W/m2   (0.080, 0.041; hydrostatic 0.022, 0.011)
def test_dry_energy_gap():                                # < 2e-3 W/m2 at 0.8 s and at least 5 times less at 0.4 s   (3.5e-4, 2.3e-5)
def test_entropy_gap_halves_with_the_step():              # full: < 1e-3 of the summed terms, ratio 1.8-2.2   (2.3e-4, 1.1e-4)
def test_thin_layer_gives_the_boussinesq_heat_flux():     # against climt_fv.benard on the same 24 levels, contrast 0.1:
    assert abs(nu / 2.3030 - 1) < .01                     # Ra 1e4   (2.3132)
    assert abs(nu_hydrostatic / 1.6325 - 1) < .025        # Ra 2e3   (1.6583)
def test_dilute_differs_in_proportion_to_vapour():        # e_ref 1000 and 250 Pa, same start, 300 s: rms(dT)/max(q) within 20 % of each other
def test_nearly_pure_vapour():                            # e_ref 3e4: finite; mass and water as in Task 3; energy gap falls from 1/4 to 1/8 s
```

- [ ] **Step 6: Negative controls** (`slow`). From one developed full state, change one source in the test and advance; the energy gap must grow by
  the time and box mean of what was left out,
  added up from the states of the same run, within 5 %: potential energy of the falling rain; latent heat held at `latent_ref`; vapour arriving at the
  air's temperature; vapour arriving at the layer's height.
  Each of these must be at least 10 times the gap of the right model, or the test says nothing. Heat not returned by the scheme is covered in
  `tests/test_dycore_motion.py`.
- [ ] **Step 7: Run** both files, expected: pass in under four minutes. If a gate fails, report the number; do not widen the bar. **Step 8: Commit**
  `feat(benard): cases and gates of the compressible box`.

### Task 6: The stress table and the page

**Files:**
- Modify: `scripts/experiments/benard_stress_test.py`, `tests/test_benard_stress_script.py`, `docs/benard_hierarchy.md`, `HISTORY.rst`, the header of
  `docs/superpowers/plans/2026-12-23-benard-box.md`

**Interfaces:**
- Produces: `--rung box-dry|box-dilute|box-full`. A run starts from a state spun up once per rung and model for 18 h with `upwind3`, kept in
  `debug_data/benard/`, then takes 2 h with its own scheme and
  averages over 4 h. Columns: heat from the ground, rain, returned heat (W/m²) with its sign, production by scheme mixing × 300 K, scheme's share of
  all production, largest w, energy gap at
  dt and dt/2, mass gap. Dashes for entropy in dilute air.

- [ ] **Step 1: Extend the test:** `--quick` for the three rungs exits 0, appends one line and stays out of the results. **Step 2: Run**, expected:
  FAIL. **Step 3: Implement.** **Step 4: Run**, expected: pass.
- [ ] **Step 5: Time one spin-up and one run,** and tell the maintainer the total before starting the rest if it exceeds 6 hours.
- [ ] **Step 6: Produce the table:** `centred2`, `upwind3`, `upwind3` with the limiter, `upwind5`, `weno5z` × three rungs × two models, at most three
  at a time. `centred2` may fail: report a failed run as failed.
- [ ] **Step 7: Write** what the table says: which scheme takes least, whether the ranking holds hydrostatic and not, dry and moist, and against the
  Boussinesq table; what is measured and what is conjecture. Add how to run the box
  and a runnable example, tested by `tests/test_docs.py`. Mark the old plan as replaced.
- [ ] **Step 8: Run** the fast suite, the gates and flake8, expected: pass. **Step 9: Commit**
  `docs(benard): the stress table from Boussinesq to vapour with weight`.

### Task 7: Pauluis & Held's equilibria

**Files:**
- Create: `scripts/experiments/benard_equilibrium.py`; modify `docs/benard_hierarchy.md`, `HISTORY.rst`
- Test: `tests/test_benard_equilibrium_script.py`

**Interfaces:**
- Produces: `python scripts/experiments/benard_equilibrium.py dry|full [--non-hydrostatic] --days N --out DIR`. It runs `cases.pauluis_held` in blocks
  of 6 hours of model time.
  After each block it appends one JSON line (means over the block: sensible and latent heat, radiation, every exchange and production term, the
  entropy and energy gaps,
  largest winds, seconds of computing) and writes the whole state to `DIR/state.npz`, first under another name and then renamed, so that a stop never
  leaves half a file.
  Started again with the same arguments it goes on from there; with others it refuses.

- [ ] **Step 1: Write the failing tests** (small grid through the options `--columns 16 --levels 8 --block 60`, the last in seconds):

```python
def test_a_run_in_two_parts_is_the_run_in_one():     # states equal bit for bit, the same JSON lines but for the time taken
def test_other_arguments_do_not_go_on_from_a_state(): ...    # exit code not 0, names the argument that differs, state untouched
def test_a_failed_run_keeps_its_last_good_state(): ...       # FloatingPointError: exit code not 0, state.npz is that of the block before
```

- [ ] **Step 2: Run**, expected: FAIL. **Step 3: Implement.** **Step 4: Run**, expected: pass.
  **Step 5: Commit** `feat(benard): runs to equilibrium that can stop and go on`.
- [ ] **Step 6: Stop here and tell the maintainer** the commands for the four runs and what the new machine needs (Python, NumPy, JAX, this
  repository). The runs start when the
  machine is there. On it, time one block of each before promising an end.
- [ ] **Step 7: With the runs done,** put them beside the paper's numbers and the first prototype's (design §6.1), × 281.3 K moist and × 298.15 K dry.
  Say whether sensible + latent
  heat balance the cooling, and what hydrostatic or not changes. It is a comparison, not a test. **Step 8: Commit**
  `docs(benard): equilibria beside Pauluis and Held (2002)`.

## Not in this plan

- Shear, cloud water, ice, and the entrainment runs of the design's §8.1.
- Acoustic sub-steps (the dycore's next step) and sources evaluated at every stage, which would make the energy gap with rain fall faster than the
  step.
- The resolved three-dimensional heat flux of the Boussinesq model, which is deferred.
