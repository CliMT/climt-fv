# The dycore in a box

`climt_fv.dycore` (experimental) solves the compressible equations for moist air in a box with periodic sides, on flat ground or over hills, under a lid
of constant pressure. It runs on NumPy or JAX, on squares, hexagons or a slice in x and height, hydrostatic or not. **The box does not rotate:** `Planet` has a rotation rate `omega`, but nothing here reads it.
**Keep the thickness of the layers even, or change it gently with height:** where it jumps, air at rest can start to move by itself, in the hydrostatic model too ([known limitation](#known-limitation-uneven-layers)).

**The idea.** One function gives the energy of the air, `energy.total_energy`. The pressure force, the hydrostatic balance and the budgets are differences
and derivatives of that one function. A process (rain, radiation, drag) does not state a heating. It states what it brings to each layer, mass, water, momentum and
energy, and one rule, the same for every process, turns this into the rates of change:

    T dS/dt = energy brought − (derivative of the energy with mass) × mass brought − (derivative with water) × water brought − work done on the winds

S is the layer's mass × σ, with σ = c_p ln(T/T₀) − R ln(p/p₀), so T dS is the heat the layer gains. **This is an identity:** the energy of the air changes by exactly
the stated energy. The principle is not new. Simmons and Burridge (1981, section 3) choose the pressure force so that angular momentum is conserved, and then the
thermodynamic equation so that energy is, for the vertical differences of the shallow, hydrostatic, dry equations with temperature as the variable. What the scheme here adds, and what
may be claimed, is in section 10 of the equation set.

The equations are derived in [the equation set](superpowers/specs/2026-12-23-dycore-equation-set.md), and the scores are in [the vertical slice](vertical_slice.md).
The blocks below run in order in one Python session, on NumPy (`tests/test_docs.py`). The times are in seconds, everything else in SI units.

## The state and a run

A state (`DycoreState`) holds, per layer and unit area, the mass of everything, mass × σ and the masses of water; the winds on the faces; and the heights z and the
vertical wind w on the interfaces between layers. Arrays are (level, y, x), **level 0 at the top**. A `Column` holds the pressure at the lid and each layer's share of
a change of the column's mass. A case returns `(config, planet, column, state)`.

```python
import numpy as np

from climt_fv.dycore import Sources, max_stable_dt, run, step, tendency, thermo, totals
from climt_fv.dycore.cases import slice as cases

config, planet, column, state = cases.bubble(500.)          # a warm bubble at rest: 12 layers, 20 cells of 500 m
dt = 120. / np.ceil(120. / max_stable_dt(state, config, planet))
end = run(state, config, planet, column, dt, round(120. / dt)).state
before, after = totals(state, config, planet, column), totals(end, config, planet, column)
print(f"after 120 s: largest w {end.w.max():.2f} m/s, mass changed by {after.mass - before.mass:.1e} kg/m2")
```

## Writing a process

A process is a function `processes(state, t, config, planet, column) -> Sources`, handed to `run` as `processes=`. You compute a **rate** from the state, per layer and
horizontal area (kg/m²/s), and a constructor in `climt_fv.dycore.sources` turns it into what arrives. Here vapour above saturation condenses over 600 s and rains out
within the step (`raining_out`). The saturation formula is this example's choice, not part of the dycore.

Write a process over the state's own array module, `xp = namespace(...)`: NumPy for a NumPy state, `jax.numpy` for a JAX one, where `run` compiles it. A call of `np.` on the
state fails under JAX.

**Do not divide by the vapour or by the relative humidity.** Third-order faces can make the vapour slightly negative in very dry air; the budgets do not mind, but a
process that divides by it can run to infinity (equation set, section 6). Below, the rate is clipped at zero.

```python
from climt_fv.dycore import namespace
from climt_fv.dycore.sources import raining_out


def rain(state, config, planet):
    """(sources, fallen): vapour above saturation condenses over 600 s and falls to the ground."""
    xp = namespace(state.mass)
    depth = state.z[:-1] - state.z[1:]
    p, T = thermo.pressure_temperature(state.mass, state.entropy, state.water, depth, planet)
    saturation_pressure = 611. * xp.exp(thermo.latent_heat(273.15, planet) / planet.r_vap * (1 / 273.15 - 1 / T))
    ratio = planet.r_dry / planet.r_vap
    saturation = ratio * saturation_pressure / (p - (1 - ratio) * saturation_pressure)     # mass fraction
    excess = xp.maximum(state.water[0] / state.mass - saturation, 0.)
    return raining_out(state.mass * excess / 600., state, config, planet)


def processes(state, t, config, planet, column):
    return rain(state, config, planet)[0]


config, planet, column, state = cases.bubble(500., humidity=.008)      # moist: vapour 0.008 everywhere
dt = 60. / np.ceil(60. / max_stable_dt(state, config, planet))
end = run(state, config, planet, column, dt, round(60. / dt), processes=processes).state
lost = totals(state, config, planet, column).mass - totals(end, config, planet, column).mass
print(f"after 60 s: {lost:.3f} kg/m2 has rained out")
assert lost > 0
```

**Heat from the ground goes into the lowest layer.** Every field of `Sources` is a scalar, the same in every layer, or an array of the layers' shape (nz, ny, nx). So
`energy=100.` heats *each* layer by 100 W/m². A flux of shape (ny, nx) is refused, because added to the layers it would arrive in every one of them. Put it in place yourself:

```python
def surface_heating(state, t, config, planet, column):
    """100 W/m2 from the ground, all of it into the lowest layer."""
    xp = namespace(state.mass)
    flux = 100. * xp.ones_like(state.mass[-1])      # W/m2, (ny, nx)
    return Sources.zero(state)._replace(energy=xp.concatenate([xp.zeros_like(state.mass[:-1]), flux[None]]))


config, planet, column, state = cases.bubble(500.)
dt = 60. / np.ceil(60. / max_stable_dt(state, config, planet))
heated, alone = [run(state, config, planet, column, dt, round(60. / dt), processes=process).state
                 for process in (surface_heating, None)]
gained = totals(heated, config, planet, column).energy - totals(alone, config, planet, column).energy
print(f"after 60 s the heated box holds {gained:.1f} J/m2 more, stated 100 W/m2 x 60 s = 6000 J/m2")
assert abs(gained - 6000.) < 60.
```

A second process is added with `sources.add`. To write a budget you also need what reached the ground (`Fallen`), so step by hand: `step` holds the sources from the start of the
step, and so does the sum below. The box means are per unit area (J/m², kg/m²).

```python
def budget(refine):
    """Run the moist bubble for 120 s; return the energy of the air that nothing states."""
    config, planet, column, state = cases.bubble(500., humidity=.008)
    n = int(np.ceil(120. / max_stable_dt(state, config, planet))) * refine
    dt, new = 120. / n, state
    stated = fallen_energy = fallen_mass = 0.
    for i in range(n):
        sources, fallen = rain(new, config, planet)
        new, _ = step(new, config, planet, column, dt, sources)
        stated += dt * np.mean(np.sum(sources.energy, axis=0))
        fallen_energy += dt * np.mean(fallen.energy)
        fallen_mass += dt * np.mean(fallen.mass)
    before, after = totals(state, config, planet, column), totals(new, config, planet, column)
    energy, mass = after.energy - before.energy, after.mass - before.mass
    print(f"dt = {dt:.3f} s: energy of the air changed by {energy:.6e}, stated by the process {stated:.6e}, "
          f"reached the ground {fallen_energy:.6e}, remainder {energy - stated:.0f} J/m2")
    print(f"    mass of the air changed by {mass:.4f}, reached the ground {fallen_mass:.4f}, "
          f"remainder {mass + fallen_mass:.1e} kg/m2")
    return energy - stated


remainders = [budget(n) for n in (1, 2, 4)]
assert all(1.8 < a / b < 2.2 for a, b in zip(remainders, remainders[1:]))     # first order in time
```

What the process stated and what reached the ground are equal and opposite (identity: rain takes out of the column what it carries through its bottom). The energy of
the air *rises* when it rains because the enthalpy of condensate is negative with this zero: c_pv T for vapour, less the latent heat for condensate, so the latent heat stays
behind in the air. Mass is exact. The energy remainder is the error of the time step (next section).

## What is not conserved

**Energy in time.** Energy is exact in space, so without sources what changes it is the time step alone. *Measured* for the dry bubble over 120 s, the error falls six- to
eightfold at each halving of the step, which is third order (the Runge–Kutta scheme is formally third order for linear problems only, second otherwise). With
sources it is **first order**, because `step` holds the sources, and the entropy they give, over the whole step: the remainder above halves with the step. The same is
scored for a prescribed rate of condensation in `tests/test_dycore_gates.py`.

**Entropy.** The motion returns to each layer, as heat, the work that the discrete transport and forces fail to account for, and the face values mix σ. So the
column sum of mass × σ changes even without a process. *Measured* for the same bubble:

```python
for spacing in (500., 250.):
    config, planet, column, state = cases.bubble(spacing)
    n = int(np.ceil(120. / max_stable_dt(state, config, planet)))
    for steps in (n, 2 * n, 4 * n) if spacing == 500. else (n,):
        result = run(state, config, planet, column, 120. / steps, steps)
        energy = totals(result.state, config, planet, column).energy - totals(state, config, planet, column).energy
        entropy = np.mean(np.sum(result.state.entropy - state.entropy, axis=0))
        print(f"{spacing:.0f} m, dt = {120. / steps:.3f} s: energy changed by {energy:.3f} J/m2, mass x sigma by "
              f"{entropy:.3f} J/K/m2 (300 K x that / 120 s = {300 * entropy / 120:.2f} W/m2), returned heat "
              f"{result.flux:.2f} W/m2 at the end")
```

The change of mass × σ does not depend on the step and falls about fourfold when the cells are halved (for this bubble; a measurement, not a law).

**Momentum over hills.** Over flat ground the box's horizontal momentum is exact in space. Over hills it changes by the pressure on the ground times the slope of the
ground, which is physical. That pressure is the derivative of the energy with the ground's height. At the first instant, for a state off balance over a 1000 m hill (identity):

```python
from climt_fv.dycore.config import behind, face_mean
from climt_fv.dycore.energy import slopes

config, planet, column, state = cases.hill(10)
phase = 2 * np.pi * np.arange(config.shape[2]) / config.shape[2]
state = state._replace(entropy=state.entropy * (1 + 1e-3 * np.sin(phase)))      # no longer in balance
rates, _ = tendency(state, config, planet, column)
of_the_air = np.mean(np.sum(face_mean(state.mass, (0, 1)) * rates.wind[0], axis=0))      # at rest: d(mass)/dt u = 0
ground_pressure = slopes(state, config, planet, column).z[-1]
ground = state.z[-1]
on_the_ground = -np.mean(face_mean(ground_pressure, (0, 1)) * (ground - behind(ground, (0, 1)))) / config.spacing
print(f"momentum of the air changes by {of_the_air:.6f} N/m2; pressure on the slopes of the ground {on_the_ground:.6f}")
assert abs(of_the_air - on_the_ground) < 1e-10
```

**w momentum of arriving mass.** Rain and vapour from the ground carry no w of their own: mass that arrives takes the w it finds. So w momentum is not conserved, and the
difference in kinetic energy goes to heat, of either sign.

**Water** can become slightly negative. `limiter="monotone"`, which acts on entropy and water, prevents this inside the column **but not in the layers next to the lid and the ground**: the
values beyond the ends are extrapolated linearly, so the limiter does not see a minimum or maximum there as one. *Measured* with 10 layers in an overturning wind, 40 steps: a dry top layer beside air with a
vapour mass fraction of 0.01 fell to −6.7×10⁻⁴ (−6.6×10⁻⁴ without the limiter), a dry lowest layer to −7.5×10⁻⁴ (−7.3×10⁻⁴); a step in the middle of the column stayed within its bounds to round-off.
`limiter=("colella_sekora", "monotone")` gives entropy and water a limiter each, in this order. `colella_sekora` spares smooth peaks, which suits entropy; it lets a tracer become
slightly negative, so water keeps `monotone`. The default is no limiter for either.

## The limit of explicit sound

The step is explicit, so sound limits it, in the vertical as well as along. `max_stable_dt` gives 0.8 of the estimated limit, `safety=1.` the limit itself:

```python
import dataclasses

config, planet, column, state = cases.density_current(400.)
wide = dataclasses.replace(config, spacing=1e5)
print(f"layers of 400 m: {max_stable_dt(state, config, planet, safety=1.):.2f} s with cells of 400 m, "
      f"{max_stable_dt(state, wide, planet, safety=1.):.2f} s with cells of 100 km")
```

So for layers of 400 m the limit is never more than about 0.94 s, however wide the cells, and the default step is 0.8 of the limit. A non-hydrostatic model of the atmosphere at large scales needs acoustic sub-steps, which are not written yet. The
hydrostatic model (`hydrostatic=True`) has no vertical limit.

## Known limitation: uneven layers

The model should leave air at rest alone. *Measured* for isothermal air over flat ground, it does not always do so when neighbouring layers differ much in thickness, and **the cause is not fully known**:

- **Thin layers near the ground**, in both models and under any lid tried. With 10 layers of equal mass, the lid at 200 hPa and the lowest layer split into 4 of equal depth, noise of 10⁻³ m/s grows by 2.0 (non-hydrostatic) and
  2.3 (hydrostatic) e-foldings per hour in cells of 1 km. With the default `upwind3` it reaches about 2 m/s within 12 h, with `centred2` more than 50. The hydrostatic rate goes as 1/spacing, so larger cells only delay it: in
  cells of 20 km the wind reached 2 m/s within 10 days. Splitting the lowest layer in 2 gave no growth.
- **A deep top layer**, in the non-hydrostatic model with cells of 1 km or less: layers of equal mass with the lid at 20 hPa or higher up (from 50 hPa with 20 layers). Splitting the top layer removes these gravity waves and brings
  growing sound waves instead, some too fast for the time step to damp.

**What stayed quiet:** layers of equal mass with the lid at 150 to 400 hPa; layers of equal depth, whose sound waves the default time step damps, with the lid as high as 10 hPa; and 20 layers whose depth changes by 10 % from one to the next.
The numbers are in [the vertical slice](vertical_slice.md), section 3; strict expected failures in `tests/test_dycore_stability.py` hold three of them.

## Scores

Measured, and held by `tests/test_dycore_gates.py`; the tables, beside the prototype's, are in [the vertical slice](vertical_slice.md), section 4.

- **Waves** under the lid, against a linear solution: the error of T′ falls 3.3 to 4.1 times per halving of the grid.
- **Air at rest over a 1000 m hill** with 10 layers: the largest false wind after 1 and 3 hours is 0.82 and 0.63 m/s hydrostatic, 0.56 and 0.51 m/s not.
- **Density current** (Straka et al. 1993) after 900 s: the front is at 15 433 m at 400 m spacing and 15 479 m at 200 m, inside the published 14 533 to 17 070 m, as quoted by later papers.
- **Two checks fail** and are marked as expected failures: the front at 200 m is not within 100 m of the prototype's, and with rain the energy remainder does not fall more than
  fivefold at half the step (it is first order, as above).

## Gradients

`jax.grad` through `run` works and agrees with a finite difference (`tests/test_dycore_model_jax.py`), but the backward pass compiles much more slowly than the forward
run. The cause has not been looked for.

## Running the example

    python examples/density_current.py --spacing 200 --plot
