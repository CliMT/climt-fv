# Rayleigh–Bénard hierarchy, compressible box — Implementation Plan

> **Replaced by `2026-12-25-benard-box.md`** (waiting for the maintainer's review).
>
> **Do not execute this plan as it stands.** The design changed on 2026-12-24 (hexagons, falling rain, no prescribed
> viscosity, an entropy budget). It will be rewritten once the maintainer has accepted the design's §2, and will start from
> the prototype `lattice.py`: clean it up, test it and improve it. The prototypes themselves stay.
>
> **Names to change in the rewrite.** The Boussinesq box now has `cases.box`, and `climt_fv.benard` exports its `step`,
> `run`, `budget` and `max_stable_dt`. The compressible functions of the same names stay in `climt_fv.benard.box` and are
> not exported from the package; the compressible case gets a name of its own, such as `cases.compressible_box`; and the
> switch is `hydrostatic=False`, as in the Boussinesq cases, not `nonhydrostatic=True`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The dycore's equations in a doubly periodic box between a slab and a lid, dry, with a dilute and with a
non-dilute condensible, whose energy, mass, water and momentum budgets close to round-off in space and shrink with the
time step.

**Architecture:** `climt_fv.dycore` starts here with its box part: one energy function with closed-form derivatives, one
adiabatic motion operator, and one function that turns the mass, water, momentum and energy a process brings into a
change of S. `climt_fv.benard` adds the physics (molecular fluxes, rain, surface), the slab, the ledger and the cases,
on the dycore's public API.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX ≥ 0.5 (float64), pytest, flake8.

**Spec:** `docs/superpowers/specs/2026-12-23-rayleigh-benard-hierarchy-design.md` (§6, §7), on
`docs/superpowers/specs/2026-12-23-dycore-equation-set.md` (§§3–6). **That document must be approved first.** Prototype
for comparison: `docs/superpowers/specs/evidence/2026-12-23-benard-hierarchy/box.py` (JAX only; its scheme passes every
budget test below).

**Needs:** Task 1 of `2026-12-23-benard-boussinesq.md` (`face_value`), and its Task 2 for the `benard` package. Task 7
also needs its Task 6 (the script).

## Global Constraints

- `import climt_fv` loads NumPy only; pure-Python wheel; no scipy at runtime; one implementation over `xp`; no in-place
  writes in kernels; float64 (`require_x64`). `jax.grad` may appear in tests, never in the package.
- Imports point down only. `benard` uses `dycore` through its `__init__` only; `dycore` never imports `benard`. `planet`
  is a model.
- No physical constant is a literal in `climt_fv/dycore` or `climt_fv/benard`, `cases.py` excepted: a test greps for
  9.81, 9.80665, 287., 1004., 461.5, 1860., 2.5e6, 2.501e6. Constants come from `Planet`.
- `lax.scan` appears only in `climt_fv/driver.py`. `tests/test_golden.py` passes after every task.
- Arrays are (level, y, x) with **level 0 at the top**, as in the equation set; u and v on western and southern faces; z
  and w on nz + 1 interfaces, the last one the ground, where z = 0 and w = 0.
- Per layer and unit area: `mass` M (kg m⁻²), `entropy` S = Mσ, `water` Q = Mq. σ = c_p(q) ln(T/T₀) − R(q) ln(p/p₀).
- Fluxes and sources positive when they bring something to the air. Budgets are box means per unit area.
- flake8 with `max-line-length = 120`, `extend-ignore = E203`. Public names go in `HISTORY.rst` in the same commit.
  Commit messages in words. Never push to `main`.
- Tests: `PYTHONPATH=$PWD conda run -n climt-dev python -m pytest …`. Over 5 s: `slow`. Needs JAX: `jax`.

## Review Focus

- **Boiling and pure vapour** (e_s ≥ p, or q = 1): saturation must return exactly 1 and every thermodynamic function
  stay finite. Test in Task 1.
- **A resting atmosphere** in the non-hydrostatic model must stay at rest; a start that is balanced only approximately
  sends sound waves through every test. Test in Task 3.
- **A slab that runs dry** must stop evaporating at zero water, not go negative and create water. Test in Task 5.
- **Condensation time shorter than the step** overshoots saturation, because sources are held over the step. It must
  raise `ValueError`. Test in Task 6.
- **Dilute mode with much vapour** (q_s(T_s) above 0.1) runs without complaint and is wrong by tens of kelvin; the case
  must warn. Test in Task 6.

---

### Task 1: Constants and thermodynamics

**Files:**
- Create: `climt_fv/planet.py`, `climt_fv/dycore/__init__.py` (with `__experimental__ = True`),
  `climt_fv/dycore/config.py`, `climt_fv/dycore/thermo.py`
- Test: `tests/test_planet.py`, `tests/test_dycore_thermo.py`

**Interfaces:**
- Produces: `Planet(radius, omega, g0, r_dry, cp_dry, r_vap, cp_vap, cp_cond, latent_ref, t_ref, e_ref, p_ref)`, a
  NamedTuple; `latent_ref` and `e_ref` are the latent heat and the saturation vapour pressure at `t_ref`.
  `Planet.earth()` = (6.371e6, 7.292e-5, 9.81, 287., 1004., 461.5, 1860., 4186., 2.438e6, 300., 3535., 1e5).
- Produces: `DycoreConfig(shape, size, nonhydrostatic=True, condensible="none", scalar_scheme="upwind3",
  momentum_scheme="upwind3", limiter=None, return_remainder=True)`, frozen; `size` in m in x and y; `condensible` ∈
  {"none", "dilute", "full"}. `ValueError` for anything else.
- Produces, all with arguments `(…, config, planet)`: `mixture(q) -> (R, cp)` (dry values unless "full");
  `pressure_temperature(mass, entropy, water, thickness) -> (p, T)`; `entropy(T, p, q)`; `latent_heat(T)` = latent_ref +
  (cp_vap − cp_cond)(T − t_ref), constant if "dilute"; `condensate_enthalpy(T)` = cp_vap T − latent_heat(T);
  `vapour_pressure(T)`; `saturation(p, T)`, a mass fraction.

- [ ] **Step 1: Write the failing tests**

```python
def test_equation_of_state_round_trip():           # random T 180–350 K, p 1e3–1e5 Pa, q 0–1, "full"
    p2, T2 = pressure_temperature(M, M * entropy(T, p, q), M * q, M * R * T / p)
    np.testing.assert_allclose(T2, T, rtol=1e-12); np.testing.assert_allclose(p2, p, rtol=1e-12)
def test_vapour_pressure_obeys_clausius_clapeyron():
    slope = (np.log(vapour_pressure(T + .01)) - np.log(vapour_pressure(T - .01))) / .02
    np.testing.assert_allclose(slope, latent_heat(T) / (planet.r_vap * T**2), rtol=1e-6)     # "full" and "dilute"
def test_boiling_is_pure_vapour():                 # "full"
    assert saturation(p=1e4, T=373.15) == 1.0
    assert np.isfinite(pressure_temperature(M, M * entropy(T, p, 1.0), M, dz)).all()
def test_saturation_tends_to_the_dilute_one():
    assert abs(full / dilute - 1) < 1e-3           # T = 220 K, p = 1e5 Pa
```

- [ ] **Step 2: Run** `pytest tests/test_planet.py tests/test_dycore_thermo.py -v`. Expected: FAIL, no module.
- [ ] **Step 3: Implement.** ln(e_s/e_ref) = (latent_ref − (cp_vap − cp_cond)t_ref)/r_vap · (1/t_ref − 1/T) + (cp_vap −
  cp_cond)/r_vap · ln(T/t_ref); "dilute": latent_ref/r_vap · (1/t_ref − 1/T). Full: q_s = εe/(p − (1 − ε)e) for e < p,
  else 1. Dilute: εe/p. ε = r_dry/r_vap.
- [ ] **Step 4: Run** the same with `tests/test_layers.py tests/test_import_hygiene.py`. Expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): planet constants and mixture thermodynamics`

### Task 2: The energy and its derivatives

**Files:**
- Create: `climt_fv/dycore/state.py`, `climt_fv/dycore/vertical.py`, `climt_fv/dycore/energy.py`
- Test: `tests/test_dycore_energy.py`

**Interfaces:**
- Produces: `DycoreState(u, v, mass, entropy, water, z, w)` (hydrostatic: `w` is 0 and `z` a diagnostic, refreshed by
  `step`). `Column(p_top, shares)`: the pressure at the lid and the layers' fixed shares of the column mass, shape (nz,
  1, 1), summing to 1.
- Produces: `vertical.interface_mass(mass)` (interfaces 0 to nz − 1: half the top layer, then means of neighbours);
  `vertical.hydrostatic_heights(mass, entropy, water, config, planet, column) -> z`: p at a layer's centre is the mean
  of its two interface pressures p_top + g Σ M.
- Produces: `energy.layer_energy(state, config, planet)` per unit mass; `energy.total(state, config, planet, column)` =
  box mean of Σ M e + p_top z_0; `energy.slopes(state, config, planet, column) -> Slopes(mass, entropy, water, z)`, the
  closed forms of the spec's §6, `z` on interfaces 0 to nz − 1.

- [ ] **Step 1: Write the failing tests.** `rough_state(config)`: noise in every field (T ± 3 K, winds 8 m/s, w 5 m/s, z
  ± 20 m, q ± 30 %) around a profile from 320 K at 1e5 Pa to 220 K at 3.7e4 Pa over 8 km. Put it in
  `tests/dycore_helpers.py`.

```python
@pytest.mark.parametrize("condensible", ("none", "dilute", "full"))
def test_slopes_are_the_derivatives_of_the_energy(condensible):     # marker jax: against jax.grad(energy.total)
    for name in Slopes._fields:
        np.testing.assert_allclose(getattr(slopes, name), getattr(automatic, name), rtol=1e-11, atol=1e-11 * scale)
def test_heights_balance_gravity_exactly():
    state = state._replace(z=hydrostatic_heights(...))
    assert np.max(abs(slopes(state).z)) < 1e-9 * planet.g0 * np.max(state.mass)
```

- [ ] **Step 2: Run** `pytest tests/test_dycore_energy.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** Kinetic energy of a layer: ¼(u² on its two faces + v² on its two faces) + ¼(w² on its two
  interfaces). "dilute" adds latent_ref·q to the energy.
- [ ] **Step 4: Run** the same. Expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): one energy function and its closed-form derivatives`

### Task 3: Adiabatic motion

**Files:**
- Create: `climt_fv/dycore/motion.py`
- Test: `tests/test_dycore_motion.py`, `tests/test_dycore_jax.py`

**Interfaces:**
- Consumes: `transport.face_value`; `Slopes`; `interface_mass`.
- Produces: `motion(state, slopes, mass_source, config, planet, column) -> Motion(mass, entropy, water, push_u, push_v,
  w, z, heat)`: rates per layer; `push_*` = mass × acceleration on the faces; `heat` (W m⁻²) is what is returned and is
  already in `entropy` as heat/T (left out when `config.return_remainder` is False).

- [ ] **Step 1: Write the failing tests**, for every pair of `nonhydrostatic` and scheme in ("centred2", "upwind3",
  "weno5z"), "full" condensible, `rough_state`:

```python
def test_energy_is_exact():
    parts = [Mu * u * u_t, Mv * v * v_t, s.mass * M_t, s.entropy * S_t, s.water * Q_t, (m_i * w * w_t, s.z * z_t)]
    assert abs(sum(np.sum(p) for p in parts)) < 1e-14 * sum(np.sum(abs(p)) for p in parts)
def test_mass_water_and_both_momenta_are_exact():              # sums of M_t, Q_t, d(Mu u)/dt, d(Mv v)/dt: < 1e-14 of the summed terms
def test_uniform_water_stays_uniform():                        # q = 0.3: Q_t = 0.3 M_t to 1e-13
def test_shares_stay_fixed_with_a_mass_source():               # M_t = shares * column sum of M_t, random mass_source
def test_a_resting_atmosphere_stays_at_rest():                 # horizontally uniform, hydrostatic heights: |push|, |w_t| < 1e-9 g M
def test_x_and_y_are_alike():                                  # transpose a square state: swapped results to 1e-12
def test_without_the_returned_heat_energy_is_lost():           # negative control: return_remainder=False misses by > 1e-6 of the terms
```

  `tests/test_dycore_jax.py` (marker `jax`): NumPy and JAX agree to rtol 1e-11.

- [ ] **Step 2: Run** `pytest tests/test_dycore_motion.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.** F = M_u u and G = M_v v on faces, M_u and M_v two-point means. In order:
  1. Downward mass flux W on interfaces from (1) with fixed shares: W_(k+1) = −Σ_(j≤k)(div_j − mass_source_j −
     share_j·column sum); 0 at both ends.
  2. σ and q: fluxes with `face_value` for F, G, W. **Keep the face values.**
  3. Force that would do no net work: δ(∂H/∂M − K) + σ_face δT + q_face δ(∂H/∂Q), K the kinetic energy of the layer. The
     gradients of K cancel against the centred momentum advection, so neither appears in the force. The same expression
     across interfaces, for W.
  4. Momentum: centred advection −½ Σ(flux × difference) over the faces of each u-cell, plus the scheme's departure from
     the centred flux; the kinetic energy that departure removes goes to `heat`, half to each cell beside the face.
  5. Pressure force in flux form: −[δ(p Δz) − (p_i δz)_above + (p_i δz)_below]/Δx, p_i the mean pressure of the two
     layers at an interface, p_top at the lid.
  6. `heat` −= F × (force of 3 − force of 5), half to each neighbour; likewise G, and W × (vertical expression of 3).
  7. Non-hydrostatic: with a_k = (∂H/∂z_k)/m_k, w_t = −a − advection(w), z_t = w − advection(z), both centred with layer
     fluxes averaged to interfaces (the top one takes half of layer 0). Centred for every scheme, as in the prototype.
     Subtract from the force of 3 the layer mean of ½(a + a_west) δz, and the like in y and across interfaces, **with a
     = 0 on the ground**: the prototype lost energy at 10⁻⁴ until that was right.
- [ ] **Step 4: Run** `pytest tests/test_dycore_motion.py tests/test_dycore_jax.py -q`. Expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): adiabatic motion in a box with exact energy, mass and momentum`

### Task 4: Sources, and the dycore's step

**Files:**
- Create: `climt_fv/dycore/sources.py`, `climt_fv/dycore/model.py`
- Test: `tests/test_dycore_sources.py`, `tests/test_dycore_step.py`

**Interfaces:**
- Produces: `Sources(mass, water, energy, force_u, force_v, force_w)`: rates per layer (`force_*` per face or interface,
  N m⁻²); `Sources.zero(config)`.
- Produces: `heating(sources, state, slopes, config) -> T dS/dt` = energy − slopes.mass·mass − slopes.water·water − work
  of the forces on the winds of the layer (half of each face; w's top interface wholly to layer 0).
- Produces: `tendency(state, config, planet, column, sources=None, entropy_source=None) -> (DycoreState of rates,
  heat)`; `step(state, config, planet, column, dt, sources=None) -> (state, returned)`: `ws_rk3`, with `sources` and
  their entropy change fixed at the start of the step; `returned` = heat of the last stage, box mean per area;
  `max_stable_dt(state, config, planet, column, safety=0.8)` = safety × 1.7/(2(c + |wind|)√(1/dx² + 1/dy² + 1/dz²)), c
  the largest sound speed, without the 1/dz² if hydrostatic; an axis with one cell drops out.

- [ ] **Step 1: Write the failing tests**

```python
def test_rain_reproduces_the_first_law():
    """Sources of rain, (-C M, -C M, -C M (h_c + K + Phi)), heat the air by exactly L C M."""
    np.testing.assert_allclose(heating_by_rain - loss_of_vapour_part, latent_heat(T) * C * M, rtol=1e-10)
def test_sources_change_the_energy_by_what_they_state():       # random Sources, both models, "none", "dilute", "full"
    assert abs(energy_rate - np.sum(sources.energy)) < 1e-13 * terms
def test_energy_error_shrinks_with_the_step():                 # rough start smoothed by 50 steps; dt, dt/2, no sources
    assert abs(error[1]) < abs(error[0]) / 3
def test_mass_is_exact_over_a_run():                           # 200 steps with a random mass source: relative 1e-13
```

  `loss_of_vapour_part` = −C M T σ_v, what removing vapour at the air's own temperature and pressure does to S; so the
  test states the equation set's equation (6).

- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `pytest tests/test_dycore_sources.py
  tests/test_dycore_step.py -q`, expected: pass.
- [ ] **Step 5: Commit** `feat(dycore): sources that state their energy, and an explicit time step`

### Task 5: Physics of the box

**Files:**
- Create: `climt_fv/benard/physics.py`
- Test: `tests/test_benard_physics.py`

**Interfaces:**
- Produces: `BoxParams(viscosity, prandtl, t_top, t_ground, exchange, tau, slab_heat)` (kg m⁻¹ s⁻¹, –, K, K, m s⁻¹, s, J
  m⁻² K⁻¹); `Slab(energy, water)` per unit area on (ny, nx); `slab_temperature(slab, params, config, planet)`: T_s from
  E_s = slab_heat·T_s + W_s h_c(T_s) ("dilute", "none": E_s/slab_heat).
- Produces: `physics(state, slab, dt, params, config, planet, column, *, surface, lid) -> (Sources, SlabRates(energy,
  water), Crossing(lid_heat, rain, evaporation, sensible))`; `surface` ∈ {"plate", "bulk", "slab"}, `lid` ∈ {"plate",
  "insulated"}. "plate": conduction and no-slip at t_ground. "bulk": transfer velocity, T_s = t_ground. "slab": the same
  with T_s from the slab.

- [ ] **Step 1: Write the failing tests** (`rough_state`; every surface, "none", "dilute", "full", both models)

```python
def test_nothing_is_created():
    assert abs(sum(E) + slab_E + lid_heat_into_air...) < 1e-13 * terms      # air + slab + lid; the same for water; for "full", mass + slab water
def test_friction_states_no_energy():                                       # dry, isothermal, insulated, rough winds: sources.energy is 0
def test_drag_and_vapour_slow_the_wind():                                   # uniform wind of 5 m/s: force_u < 0 in the lowest layer
def test_an_almost_dry_slab_never_goes_negative():                          # water 1e-3 kg/m2, dt 10 s, vigorous evaporation
    assert np.all(slab.water + dt * rates.water >= 0)
def test_evaporation_vanishes_at_equal_vapour_pressure(): ...
def test_dilute_rain_has_no_mass():                                         # Sources.mass == 0; water leaves; energy 0 for rain
```

- [ ] **Step 2: Run**, expected FAIL.
- [ ] **Step 3: Implement** the table of the spec's §6. Conductivity = viscosity·cp_dry/prandtl; vapour diffusivity
  (times density) = viscosity/prandtl. Horizontal fluxes run along layers and use the mean thickness of the two cells.
  Evaporation = exchange·(e_s(T_s) − e_air)/(r_vap T_1), e_air = q r_vap p/R, limited to slab water/dt; "full": it takes
  −E_v·u from the wind. Sensible heat = ρ·exchange·c_p(q)·(T_s − T_1); drag = ρ·exchange·u. Rain = M·max(q − q_s,
  0)/tau; "full": energy −rain·(h_c(T) + K + Φ), which the slab receives. The slab books everything that crosses the
  ground whatever `surface` is; only "slab" derives T_s from it.
- [ ] **Step 4: Run**, expected: pass.
- [ ] **Step 5: Commit** `feat(benard): molecular fluxes, rain and a slab for the compressible box`

### Task 6: The box model, its cases and gates

**Files:**
- Create: `climt_fv/benard/box.py`; modify `climt_fv/benard/cases.py`, `climt_fv/benard/__init__.py`
- Test: `tests/test_benard_box.py`, `tests/test_benard_box_gates.py`

**Interfaces:**
- Produces: `BoxConfig(dycore: DycoreConfig, surface="slab", lid="plate")`; `BoxSetup(planet, params, column)` (traced);
  `BoxState(air, slab, ledger)`; `BoxLedger(lid_heat, rain, evaporation, returned)`, time integrals; what crosses the
  ground is in the slab.
- Produces: `step(state, config, setup, dt)`: physics once at the start, `dycore.step`, slab and ledger forward with the
  same rates; `run(…, dt, nsteps, *, save_every=None, check_every=200)`; `max_stable_dt(state, config, setup,
  safety=0.8)`, also ≤ 2.5·density·dz²/(4·viscosity·3) and ≤ tau.
- Produces: `budget(before, after, config, setup, time) -> dict(energy, mass, water, returned)`: not accounted for, in W
  m⁻² (energy, returned) and kg m⁻² (mass, water).
- Produces: `cases.box(condensible="none", nonhydrostatic=True, cells=24, depth=8e3, surface="slab", lid="plate",
  scheme="upwind3", e_ref=1e4, viscosity=40., t_ground=320., t_top=220., p_top=3.7e4, humidity=.8, amplitude=1., seed=0)
  -> (config, setup, state)`, `Planet.earth()._replace(e_ref=e_ref, latent_ref=2.5e6)`, tau 20 s, exchange 0.5 m s⁻¹,
  slab 10⁶ J m⁻² K⁻¹ with 100 kg m⁻² of water. Warns (`UserWarning`) when "dilute" and q_s(t_ground) > 0.1.
- Produces: `cases.thin_layer(ra, contrast=.1, adiabatic=.5, cells=24, nonhydrostatic=True)`: dry, two-dimensional,
  plates, T₀ = 300 K; excess = contrast·T₀, depth = adiabatic·excess·c_p/g, Pr 1, viscosity from Ra =
  g·excess·depth³/(T₀νκ); and `superadiabatic_nusselt(lid_heat, …)` = (flux·depth/k − adiabatic·excess)/excess.

- [ ] **Step 1: Write the failing tests**

```python
def test_mass_and_water_over_a_run():              # box("full", cells=12), 200 steps: mass < 1e-11, water < 1e-12 kg/m2
def test_dry_air_in_the_moist_model_is_the_dry_model():     # "full" with q = 0 and an empty slab equals "none", rtol 1e-12
def test_step_longer_than_tau_is_refused():        # ValueError naming tau
def test_dilute_with_much_vapour_warns():          # e_ref 1e4 at 320 K
```

  Gates (`slow`, `jax`), 12³ cells unless said:

```python
def test_energy_error_shrinks_with_the_step(nonhydrostatic):        # "full", after 1200 s; 200 s at 1 s and 1/4 s
    assert abs(energy[.25]) < abs(energy[1.]) / 8 and abs(energy[.25]) < 0.1        # W/m2
def test_closed_box():                             # insulated lid, slab, 1200 s at 1/4 s: energy < 2 W/m2, mass and water as above
def test_thin_layer_approaches_boussinesq():       # thin_layer(1e4), and (2e3, hydrostatic), 24 x 24
    assert abs(nusselt / 2.265632 - 1) < 0.03;  assert abs(nusselt_hydrostatic / 1.612376 - 1) < 0.04
def test_dilute_differs_in_proportion_to_vapour(): # e_ref 1000 and 250 Pa, same start, 300 s: rms(dT)/max(q) within 20 % of each other
def test_nearly_pure_vapour():                     # e_ref 3e4: finite, mass and water as above, energy error falls from dt 1/4 to 1/8 s
```

- [ ] **Step 2: Run** `pytest tests/test_benard_box.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Negative controls** (`slow`): starting from the same developed "full" state, build in the test a wrong
  version of the rain or surface source and show that `budget` misses by the stated amount, within a factor of 2: rain
  without potential energy, 156 W m⁻²; constant latent heat, 110; vapour at the air's temperature, 106;
  `return_remainder=False`, 126. The case is `box("full", cells=12)` after 1200 s at 0.8 s.
- [ ] **Step 5: Run** both files. Expected: pass in under four minutes.
- [ ] **Step 6: Commit** `feat(benard): compressible convection over a slab, dry to non-dilute`

### Task 7: The full stress-test table

**Files:**
- Modify: `scripts/experiments/benard_stress_test.py`, `docs/benard_hierarchy.md`, `HISTORY.rst`,
  `tests/test_benard_stress_script.py`
- Modify: `docs/superpowers/specs/2026-12-23-dycore-equation-set.md` (§5, §6) and
  `2026-12-23-compressible-dycore-design.md` (phase list), as the spec's §10 says

**Interfaces:**
- Produces: `--rung box-dry|box-dilute|box-full` in the script. Columns added: `returned_over_lid`, `unexplained_mass`,
  `unexplained_energy` at dt and dt/2 in W m⁻².

- [ ] **Step 1: Extend the test:** `--quick` for the three rungs exits 0 with `unexplained_mass` below 1e-11.
- [ ] **Step 2: Implement.** `cases.box` at 24³, dilute with e_ref = 1000 Pa and full with 10⁴ Pa, 1000 s of spin-up,
  1000 s of averages.
- [ ] **Step 3: Produce the table** for the schemes of the first plan's table, both models, three rungs: 36 runs of one
  to two minutes, at most three at a time. Report a failed run as failed.
- [ ] **Step 4: Write** what the table says: which schemes lose least at equal resolution, whether the ranking is the
  same hydrostatic and not, dry and moist, and which scheme you recommend as the dycore's default.
- [ ] **Step 5: Run** the fast suite, the gates and flake8. Expected: pass.
- [ ] **Step 6: Commit** `docs(benard): stress-test table from Boussinesq to non-dilute`
