# Sources of mass, water, momentum and energy on the hydrostatic sphere: design

**Status: approved by Joy on 28 December and built on `feature/sphere-sources`.** The plan is [`../plans/2026-12-28-sphere-sources.md`](../plans/2026-12-28-sphere-sources.md). It answers issue 155 and covers issue 29. The equations were tried on a copy of the library; the trial and its output are in
[`evidence/2026-12-28-sphere-sources/`](evidence/2026-12-28-sphere-sources/).

## 1. Why, and what for

On the hydrostatic sphere the layers exchange mass with each other, but none can gain or lose any. When vapour rains out, its layer keeps its mass and dry air takes the place of the vapour. So mass, dry air and energy do not close in a moist run, and the error grows with the share of
vapour. The box (`climt_fv.dycore`) closes these budgets with `Sources`. This design gives the sphere the same.

**What it is for (Joy, 28 December):** steady states of an atmosphere as it approaches the runaway greenhouse. Pierrehumbert & Ding (2016) ran such cases with exo-FMS, 144 × 96 cells, 40 levels, 3000 days: four steady states whose vapour is 0.6, 21, 70 and 100 % of the mass, reached by taking dry air away at a fixed mean
insolation of 300 W/m², and one run away from the first after raising it to 450 W/m². They ask how far dry regions let steady states exist beyond the limit of a single column. Runs of that kind also need grey radiation, a wet slab with its own heat budget and convection for vapour-rich air. Those are a design of their own; this one gives them a dycore whose
budgets close at any vapour share.

- **Goal 1:** evaporation, condensation and rain change the mass of the layers, and mass, water, angular momentum and energy of the air change by exactly what crosses the ground: to rounding in space, for dilute air and for nearly pure vapour.
- **Goal 2:** physics that returns rates of temperature and humidity, as climt's does, can be turned into sources without a hidden loss.
- **Not here:** the wiring into climt and its convection schemes (issue 158), a non-hydrostatic sphere (section 7), an ocean below, the noise beside the poles (issue 160).
- **It would have failed if** a run without sources changed, if a process had to state a heating that the dycore cannot check, or if the box and the sphere ended up with two different rules for the energy.

## 2. Ways to build it

| | For | Against |
|---|---|---|
| **1. A rate inside the step** (chosen by Joy, 28 December) | the sphere computes the exchange ṁ already and closes energy and angular momentum around it; one more term in one line; the box does the same | physics must state rates |
| 2. Change the layers after the step, then remap them, as exo-FMS does (Pierrehumbert & Ding 2016) | fits physics that adjusts a column at once | needs a remapping that conserves energy and angular momentum, which does not exist here |
| 3. Leave the mass, correct the energy afterwards | small | dry air still does not close, and the correction hides errors of the physics |

For the same winds and rain, 1 and 2 move the same mass through each interface. They differ in what that mass carries: 1 takes the value at the interface at every stage, 2 the integral of a fitted profile once per step.

## 3. Equations

m is the mass of a layer per area, R the distance from the axis, A = R(u + ΩR), b the layer's share of a change of the column's mass (`Column.shares`), ṁ the mass that sinks through an interface. A process brings, per layer and area: mass S, water S_q, angular momentum S_A, momentum along v S_v,
and energy S_E.

**Mass and exchange.** The source joins the convergence before the shares are formed:

    ∂m/∂t = −∇·(m u⃗) + S − δṁ
    ṁ(below layer k) = Σ_{j≤k} [S − ∇·(m u⃗)]_j − (Σ_{j≤k} b_j) · Σ_all [S − ∇·(m u⃗)]_j

Ten equal layers without wind, and 10 kg/m² of rain leaving the fourth: 3 kg/m² sink into it, 6 rise into it, and every layer ends 1 kg/m² lighter.

**Water and tracers** get their rates added. The exchange that the source drives carries them like any other exchange.

**Winds.** The angular momentum per area, m A, gets S_A. For v, which is stored as a wind,

    m ∂v/∂t = … + S_v − S v

Rain that leaves with its layer's own wind changes no wind. Vapour that leaves the ground turns with the planet, S_A = S Ω R², so it slows the wind in the lowest layer.

**Energy.** The process states the energy it brings and never a heating. The layer warms by what is left over:

    T ∂(mσ)/∂t = … + S_E − (g z + g_dry + K) S − Σ_waters (g_water − g_dry) S_q − work on the winds
    work on the winds = u (S_A − S A)/R + v (S_v − S v),   half to each cell beside the face

g_dry and g_water are Gibbs energies, z the height of the layer's middle and K the kinetic energy of its winds. This is the box's rule. It holds as it stands because in hydrostatic balance the energy does not change when the heights do.

## 4. When the heat is computed

Mass, water, momentum and energy of a source are held over the step, so each changes by exactly Δt times what was stated. The *heat* depends on the state. The box computes it once, at the start, and this leaves a gap in the energy in proportion to the step (issues 42 and 48). **On the sphere
the rule is applied at every Runge–Kutta stage.** The last stage starts from about the middle of the step, and the slope there gives the change over the step to second order. The physics itself is still called once per step.

One hour, 16 rows, rain with a peak of 500 mm/day and half as much evaporation. Global energy that the sources do not account for, W/m², less that of the same run without rain:

| Vapour's share | Heat computed | 600 s | 300 s | 150 s |
|---|---|---|---|---|
| 0.01 | once | 1.65 | 0.82 | 0.41 |
| 0.01 | every stage | −3.2×10⁻⁴ | −7.0×10⁻⁵ | −1.6×10⁻⁵ |
| 0.9 | once | 0.95 | 0.47 | 0.24 |
| 0.9 | every stage | −4.2×10⁻⁵ | −3.3×10⁻⁶ | 1.1×10⁻⁷ |

Both polar filters give these numbers. At every stage rain adds less than the run without rain has anyway: −3×10⁻³ at 600 s, −4×10⁻⁴ at 300 s. The cost is one more look at temperature and winds per stage, which the stage has at hand.

The box could do the same (issue 48). That is a change of its own and not part of this.

## 5. What the user sees

```python
def processes(state, t, config, planet, column):            # called once per step, at its start
    rate = ...                                              # kg/m2/s condensing in each layer
    rain, fallen = sphere_sources.raining_out(rate, state, config, planet, column)
    vapour = sphere_sources.from_ground(evaporation, t_ground, state, config, planet, column)
    return sphere_sources.add(rain, vapour)

sphere.run(state, config, planet, column, dt, nsteps, processes=processes)
```

- **`sphere.step`, `tendency` and `max_stable_dt`** take `sources=None`; **`run`** takes `processes=None`, called as in the box. `forcing` stays and still acts after the step. With neither, every number is what it is now.
- **`Sources` is the box's type.** On the sphere `momentum` is (angular momentum per area on the west faces, kg/s², momentum per area on the row edges between the poles, N/m²), and `force_w` must be 0. A wrong shape is refused with a message.
- **Makers**, in the new `climt_fv/dycore/sphere_sources.py`: `raining_out`, `falling`, `leaving`, `conversion`, `condensation` and `from_ground`, with the box's names and meanings.
- **`from_tendencies(dT_dt, dq_dt, ...)`** is for climt-like physics: dT/dt at fixed pressure, and dq/dt of each water counted on a layer of
  fixed mass, so that the physics takes m dq of water out of the air when it reports that much rain. With S_q = m dq/dt and S = Σ S_q,

      S_E = m c_p dT/dt + Σ_waters (h_water + g z + K) S_q

  The mass takes the wind it finds: S_A = S A on the west faces, and along v the mean of S × area over the two rows, divided by their mean
  area, times v. The layers warm at the dT/dt given, whatever the vapour's share, and the energy that leaves is that of the liquid. Pressure
  that falls because mass left above cools them further, and the dycore does that by itself. If the physics uses another latent heat than the
  dycore, the difference is in S_E, where it can be seen, and is not hidden.

  *Corrected on 28 December with Joy's yes.* The first version read dq/dt as "the layer keeps its dry air" and took 1/(1 − Σq) times as much
  water: 1.25 times at a share of 0.2, ten times at 0.9.
  *Limit:* the layer loses mass too, so its q changes by (1 − Σq) dq only, and an adjustment to saturation leaves the share q of its excess
  after each step. At 0.9 it takes about 22 steps to fall to a tenth. Physics for vapour-rich air should solve for the mass that condenses and
  use `raining_out`.
- **`brought(sources, ...)`** gives the global rates of mass, water, angular momentum and energy, to set beside `totals`.

## 6. Where the code goes, and what I decided

| File | Change |
|---|---|
| `climt_fv/dycore/sources.py` | the energy rule, and what rain and vapour carry (mass, water, energy), become functions of T, heights and K that both models call. The box's results stay bit for bit |
| `climt_fv/dycore/sphere.py` | the source in `_exchange`; the rates in `tendency`; `processes` in `run`; about 80 lines |
| `climt_fv/dycore/sphere_sources.py` (new) | the makers: the shared column part, and the momentum of the sphere; about 150 lines |
| `docs/dycore_sphere.md`, `AGENTS.md`, `HISTORY.rst` | how to use it, one runnable example, where the rule lives |

My calls, for you to check:

1. **The polar filter does not act on what sources do to the winds.** They are held over the step, so they cannot set off the fast waves that the filter is for, and filtering them would need their withheld work returned. With `polar_filter="fluxes"` the filter leaves alone what a change of mass brings at the same wind;
   the mass of the sources must be kept out of that term, or it is counted twice. *Risk:* physics that is noisy along the narrow cells beside a pole puts that noise into the winds.
2. **Positive water.** With a limiter the flows may take from a cell what it held less what the sources take. A source that takes more than there is leaves negative water, as in the box; the makers say so and do not check.
3. **Step limit.** `max_stable_dt` counts the exchange that sources drive. It will seldom matter: 500 mm/day through a layer of 55 kg/m², climt's lowest, allows 9500 s. `run` checks the sources of the first step only.
4. **The cyclone case stays as published,** with layers that keep their mass. Its rain as sources would be a new option, and an issue.
5. **The ground is the caller's.** The makers return what reaches it (`Fallen`), but `run` does not hand it on. A model with an ocean calls `step` itself, as the Bénard box does.

## 7. What a non-hydrostatic sphere would add

The equation for mass and the exchange are the same. In hydrostatic balance pressure is the weight above, so when a layer loses mass the pressure below falls at once. Without it the pressure follows from the gas law in each layer, p = m R T/δz: only the layer that lost mass feels it at first, and sound carries the
adjustment through the column in about 25 s per scale height. That needs w and z as unknowns, a rule for the w of arriving mass, and sub-steps for sound with rotation and the polar filter (issue 43). The rule for the energy above has the same form and stays.

## 8. Tests that can fail

| Test | Bar | Trial |
|---|---|---|
| Without sources: the golden fixtures and all present tests | unchanged | 40 of the present budget and fixture tests pass on the copy |
| Rates of energy, angular momentum less the ground's torque, mass, water; random sources, states and ground; both filters; vapour shares 0.02 and 0.98 | 10⁻¹³ of the sum of sizes | 10⁻¹⁶ or less |
| Layers keep their shares | round-off | 10⁻¹⁶ |
| One hour of rain and evaporation: mass, water, angular momentum | 10⁻¹³ relative | 4×10⁻¹⁶ or less |
| The same, energy less that of the run without rain | at 500 mm/day and a share of 0.01, falls by more than 3 from 600 to 300 s | 4.6. At 100 mm/day it is 10⁻⁶ W/m² or less at that share, too small to test |
| Control: the energy that rain and vapour carry is ignored | must fail | −153 W/m² |
| Control: the heat computed once | gap in proportion to the step | halves |
| Ten equal layers, rain from the fourth | 3 kg/m² down, 6 up | by hand |
| Rain and evaporation of a column at rest against the box's hydrostatic column | rates agree to 10⁻¹² | 5×10⁻¹⁶ |
| `from_tendencies` meets dT/dt, one and two waters | 10⁻⁸ relative | 10⁻¹⁰ |
| Sources that take all vapour of every cell in a step, with a limiter | none below −10⁻¹³ of the largest amount | −8×10⁻¹⁷ |
| NumPy against JAX; gradient with respect to a rain rate | 10⁻¹²; 10⁻⁵ of a central difference | 8×10⁻¹⁷; 2×10⁻⁸ |
| Slow: 64 rows, several days with condensation at saturation, rain and evaporation | runs, budgets close | not tried |

## 9. Order of work

1. Share the box's energy rule and column parts; the box's fixtures stay bit for bit.
2. Sources in the sphere's `tendency`, `step` and `max_stable_dt`, with the budget tests.
3. The makers, against the box's column.
4. `run(processes=...)`, `brought`, JAX.
5. `from_tendencies`.
6. Documentation and the slow run, on GitHub or in the queue of simulations.
