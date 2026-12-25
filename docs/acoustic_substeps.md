# Acoustic sub-steps: a prototype for the non-hydrostatic box

*2026-12-25. A prototype, not part of the package. Code: `docs/superpowers/specs/evidence/2026-12-25-acoustic-substeps/`.*

**The problem.** The box steps explicitly, so sound may not cross a layer in one step. The lowest of the 28 layers of `climt.get_grid` is 46 m deep, which limits the step to 0.09 s, however wide the cells.

**The answer.** Sound is stepped apart from the rest: implicitly in the vertical, and with short forward–backward sub-steps along. With 4 sub-steps the whole step can then be 6 s per km of cell width in a slice. *Measured* on climt's layers:
6 s with cells of 1 km (64 times the explicit step) and 60 s with cells of 10 km (680 times). **In three dimensions the limit is lower,** about 4.5 s per km with the package's margin of 0.8, and more sub-steps do not raise it (section 3). Two choices were open in the design:

- **Off-centring:** 0.1 in the vertical solve is needed: without it sound grows in wind. In cells of 1 km and wider it is also enough, except on one extremely uneven grid. On climt's layers with cells of 250 m sound still grows a little,
  0.02 e-foldings per hour at rest.
- **Damping of the divergence:** not needed. In the usual form, pressure extrapolated in time, it makes gravity waves grow unless off-centring offsets it.

## 1. The step

The Runge–Kutta stages are those of `climt_fv.integrate.ws_rk3` with sub-steps. Each stage starts again from the state y at the start of the step and integrates

    dy/dt = F(y*) + L (y − y*)

y* is the stage's state, F the package's whole tendency there, and L the part of F that carries sound, linearised about y*. Whatever L leaves out is not lost: it stays in F(y*), one value per stage.

L holds, for the departures from y* (written with ″):

1. *Wind:* the pressure force of p″, z″ and m″, in the package's flux form, so that over flat ground it sums to zero.
   p″ is the linearised equation of state, with ∂p/∂(depth) = −(c_p/c_v) p/depth.
2. *Mass, entropy, water:* the fluxes (face mass)* · (u − u*), with the face values that F used, and the exchange between layers that these fluxes need.
3. *Heat:* what those fluxes and that exchange return to the entropy.
4. *Heights:* w − w*, and what the fluxes do to z.
5. *w:* −[Δp″ + (g₀ − lift*) m″]/m, Δp″ being p″ above the interface minus p″ below.

One sub-step takes the wind forward with the old pressure, then 2 to 4 with the new wind, then w and z together. With the share s = (1 + off-centring)/2 for the new values, w solves one symmetric tridiagonal system per column:

    m_k w_k + (s Δτ)² [ P_(k−1) (w_k − w_(k−1)) + P_k (w_k − w_(k+1)) ] = known,     P = (c_p/c_v) p/depth > 0

Its diagonal always dominates, so it can be solved for any step and any layers.

**The heat must be in the sub-steps.** In air at rest no term is slow, so a step must equal its sub-steps. In the first version it did not: sound grew by 2 to 4 e-foldings per hour (10 equal layers, cells of 1 km, step 6 s). The heat of the exchange between
layers is linear in the wind even at rest, and it had been left in F(y*). With item 3 the step and its sub-steps agree, and the growth is gone. `check.py` tests this, and so does this block:

```python
import sys

import numpy as np

sys.path.insert(0, "docs/superpowers/specs/evidence/2026-12-25-acoustic-substeps")
import amplify

waves = amplify.Modes(np.linspace(1000., 1e5, 11), 1e3)      # 10 equal layers, cells of 1 km, at rest
wave = 2 * np.pi / 6                                         # 6 cells long
whole = waves.amplification(wave, 6., 4, offcentre=.1, damping=0.)
sub_step = waves.sub(wave, 1.5, .1, 0.)[0][:5 * waves.nz]
four = np.linalg.matrix_power(sub_step, 4)
assert np.abs(whole - four).max() < 1e-5 * np.abs(four).max()
assert amplify.largest(whole, 6., 6)[0] < 1e-5               # e-foldings per hour
```

## 2. Does anything grow?

*Measured:* the largest amplification of any Fourier mode by one step, as e-foldings per hour, for small disturbances to a uniform wind over flat ground. 12 cells, dry, 288 K. "0" is below 10⁻⁵.

**At rest,** sub-steps of 0.5 and 0.85 of sound's limit along; the larger of the two is shown:

| layers | cells | (0, 0) | (0.1, 0) | (0, 0.1) | (0.1, 0.1) |
|---|---|---|---|---|---|
| 28 of `climt.get_grid` | 250 m | 0.25 | 0.024 | 0.063 | 0.001 |
| | 1 km | 8×10⁻⁵ | 0 | 0.25 | 0.001 |
| | 10 km | 0 | 0 | 1.5 | 3×10⁻⁵ |
| 10 of equal mass, lid at 10 hPa | 1 km | 3×10⁻⁵ | 0 | 0.31 | 0.001 |
| | 10 km | 0 | 0 | 1.6 | 0 |
| the same, top layer split into 4 | 250 m | 4.1 | 0 | 0.13 | 4×10⁻⁴ |
| | 1 km | 5×10⁻⁵ | 0 | 0.50 | 0.002 |
| the same, lowest layer split into 4 | 1 km | 4×10⁻⁵ | 0 | 0.31 | 0.002 |
| 14 extremely uneven (`vertical_slice.md`, section 3) | 250 m | 0.31 | 0.30 | 0.31 | 0.31 |
| | 1 km | 2.4 | 0.19 | 0.32 | 0.002 |

The columns are (off-centring, damping). At 100 km only damping without off-centring grows, by about 0.01 at most.

**In wind,** steps of 6 s per km, 4 sub-steps, `upwind3`; largest of 0, 20 and 60 m/s:

| layers | cells | (0, 0) | (0.1, 0) | (0.3, 0) | (0.1, 0.1) |
|---|---|---|---|---|---|
| 28 of `climt.get_grid` | 1 km | 25 | 2×10⁻⁵ | 2×10⁻⁵ | 1×10⁻⁵ |
| | 100 km | 0.18 | 0 | 0 | 0 |
| 10 of equal mass | 1 km | 3×10⁻⁵ | 0 | 0 | 0 |
| | 100 km | 0.16 | 0 | 0 | 0 |

- *Off-centring.* A centred vertical solve damps nothing, so sound that the stages of the advection amplify keeps growing. 0.1 is WRF's default too.
- *Damping.* It extrapolates the pressure that drives the wind but not the heights, and the one without the other is no longer the gradient that balances a gravity wave. That is a conjecture; the growth is measured.
- *Centred advection.* With `centred2` in wind (10 equal layers, 1 km), gravity waves grow by 0.02 per hour at 20 m/s and 0.1 at 60 m/s with off-centring 0.1, and by 0.6 with 0.3. More off-centring is worse there. `upwind3`, the default, damps them.
- *The extremely uneven grid* still fails, by 0.3 per hour at 250 m whatever the choice. The sub-steps do not cure it.

## 3. The longest step

Everything above is a slice with steps of 6 s per km, that is c Δt/Δx = 2.0. How much longer may the step be? `sound_limit.py` keeps only sound and `upwind3` advection in one layer, with no vertical. *Measured* there, the largest
c Δt/Δx at which no wave grows, for winds of 5, 20 and 60 m/s:

| | sub-steps | no damping | damping 0.1 |
|---|---|---|---|
| wind and waves along x | 4 | 2.8, 2.8, 2.8 | 3.6, 3.4, 3.2 |
| | 8 | 3.0, 3.0, 3.0 | 7.2, 7.0, 4.0 |
| squares, wind along both | 4 | 2.0, 2.0, 2.0 | 2.4, 2.4, 2.0 |
| | 8 | 2.0, 2.0, 2.0 | 5.0, 5.0, 2.4 |

- *In still air* sound allows c Δt/Δx up to the number of sub-steps. Any wind ends that near 3.
- *Why 3:* the shortest wave of sound has the frequency 2c/Δx, or 2√2 c/Δx on squares. It goes round once per step at c Δt/Δx = π, or π/√2 = 2.2. The advection is held over a stage, so there it can push the wave in step with itself. That the limit is this resonance is
  a conjecture; that it does not move with the number of sub-steps fits it.
- *So more than 4 sub-steps gain little,* and the step must obey c Δt √(Σ 1/Δx²) < 2.8, the sum over the directions.
- *Damping raises the limit,* most with many sub-steps and weak wind. At 60 m/s with 4 sub-steps it gains nothing on squares.

The vertical is missing here, and nothing in the full model has been run in three dimensions.

## 4. The box's benchmarks

Off-centring 0.1, no damping, 4 sub-steps unless stated. **The rows with 6 and 8 sub-steps lie beyond the limit of section 3** (c Δt/Δx = 3.5 to 4.2). There the shortest waves should grow by 0.01 to 0.1 e-foldings per step; runs of 100 to 225 steps from smooth states were too short to
show it. Do not take them as steps to use. "Energy lost" is not accounted for by the sources, as a rate per area.

| case | step | against the explicit step | score, explicit → split | energy lost, W/m², explicit → split |
|---|---|---|---|---|
| waves, 10 layers | 6 s | 4.1 × | errors of T′, u, w: 0.091, 0.129, 0.275 → 0.084, 0.123, 0.258 | 10⁻⁸ → 2×10⁻⁷ |
| the same, 8 sub-steps | 12 s | 8.2 × | → 0.084, 0.124, 0.265 | → 2×10⁻⁷ |
| waves, 20 layers | 3 s | 4.1 × | 0.027, 0.048, 0.137 → 0.024, 0.047, 0.123 | 2×10⁻⁹ → 1×10⁻⁷ |
| rest over a hill of 1000 m | 6 s | 4.6 × | largest wind after 1 and 3 h: 0.49, 0.54 → 0.50, 0.53 m/s | 2×10⁻⁶ → 1×10⁻⁴ |
| density current, 400 m | 2.4 s | 4.4 × | front 15 406 → 15 420 m | 0.013 → 0.35 |
| the same, 6 sub-steps | 4 s | 7.3 × | → 15 412 m | → 0.39 |
| density current, 200 m | 1.2 s | 4.4 × | front 15 474 → 15 475 m | 0.003 → 0.20 |
| warm bubble, 250 m | 1.5 s | 4.2 × | largest w 8.738 → 8.743 m/s | 0.003 → 0.05 |
| the same, 8 sub-steps | 3 s | 8.5 × | → 8.743 m/s | → 0.05 |
| bubble with rain | 1.5 s | 4.2 × | largest w 21.82 → 21.81 m/s | 0.003 → 0.23 |

Mass changes by round-off where there is no rain. A split step with 4 sub-steps costs 1.3 to 1.6 times an explicit one in the larger cases (hill, density current at 200 m).

**climt's 28 layers,** 16 cells, `upwind3`, from random noise in the wind:

| cells | step | wind | run | noise at the start | largest \|u′\| at the end | largest \|w\| |
|---|---|---|---|---|---|---|
| 1 km | 6 s | 0 | 12 h | 10⁻³ m/s | 3×10⁻³ m/s | 1×10⁻³ m/s |
| 1 km | 6 s | 20 m/s | 12 h | 1 m/s | 0.56 m/s | 0.08 m/s |
| 10 km | 60 s | 20 m/s | 5 days | 1 m/s | 0.51 m/s | 0.04 m/s |

"Noise" is the standard deviation. The first row also holds with `centred2`.

## 5. The energy that off-centring takes

The split step loses more energy than the explicit one. In the density current at 400 m with steps of 2.4 s the loss is

| off-centring | 0 | 0.1 | 0.2 |
|---|---|---|---|
| lost in 900 s, J/m² | 1.4 | 315 | 580 |

so nearly all of it is the off-centring, and it falls with the step (178 J/m² at 1.2 s). It is motion that the implicit solve damps, and the model does not return it as heat, as it does for the advection's losses. In this violent case it is 0.35 W/m²; on climt's layers with
noise of 1 m/s, 0.26 W/m² at 1 km and 8×10⁻⁴ at 10 km.

With rain 81 of the 137 J/m² are lost without any off-centring. Probably the sources, held over a longer step, are the cause (`vertical_slice.md`); not tested.

Returning the loss as heat looks possible: the trapezoidal rule conserves the quadratic energy of the linear system, so the loss of a sub-step is a sum of squares per layer. Not tried.

## 6. Not tested

- Water in the linear scans; hills there; three dimensions and hexagons under the split step (their limit is that of section 3, without the vertical).
- A limiter on water with the split step. The prototype takes the package's limited face values, but the sub-steps change the mass and the fluxes after those values are fixed, so the bounds need their own test.
- Wind with shear. The violent start with nearly pure vapour, whose energy error the handover of 2026-12-24 suspects to be sound.
- Rotation, the sphere, the polar filter and the hydrostatic switch, which would drop the vertical solve.
- The limit of section 3 in the full model.

## 7. For the package

1. Off-centring 0.1 as the default, a field of the configuration; no divergence damping; 4 sub-steps; the step limited by section 3 and not by the length of a sub-step.
2. The returned heat in the sub-steps, with the test that a step at rest equals its sub-steps.
3. The scans of section 2 as a test on climt's layers, on a split top layer and on a split lowest layer, and the benchmarks at the explicit step's bars.
4. `ws_rk3(..., fast_step=...)` fits: `aux` is the prototype's `Frozen`; `flux` must be the whole mass flux, where the prototype returns the departure alone. A tridiagonal solver is still to be written.
5. A decision on the energy of section 5: accept it, or return it as heat.

## Running it

From the root of the repository, with it and the folder of the code on `PYTHONPATH`:

| script | what it does |
|---|---|
| `check.py` | the fast terms against the linearised model; a step at rest against its sub-steps |
| `rest.py`, `wind.py` | the scans of section 2, one grid and spacing per call |
| `sound_limit.py` | the longest step of section 3 |
| `box.py` | the benchmarks of section 4 |
| `long.py` | the runs on climt's layers |

`acoustic.py` is the step itself, `amplify.py` the matrices of the scans.
