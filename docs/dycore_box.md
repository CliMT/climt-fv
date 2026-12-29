# The dycore in a box

`climt_fv.dycore` (experimental) solves the compressible equations for moist air in a box with periodic sides, on flat ground or over hills, under a lid
of constant pressure. It runs on NumPy or JAX, on squares, hexagons or a slice in x and height, hydrostatic or not. **The box does not rotate:** `Planet` has a rotation rate `omega`, but nothing here reads it.
**Layers may be uneven, but keep neighbours within about ten times each other's thickness:** beyond that, air at rest can start to move by itself in the non-hydrostatic model ([known limitation](#known-limitation-extremely-uneven-layers)).
Thin layers force the explicit step to be short; [acoustic sub-steps](#how-long-a-step-may-be) lift this limit.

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

## Passive tracers

A state can carry any number of tracers that the air takes along and that do not act back on it: smoke, an age, a tag for the air of the boundary layer. They are one array,
`state.tracers`, of shape (n, nz, ny, nx), and hold the **amount per area**, mass × mixing ratio. Without tracers it is `()`, the default.

```python
from dataclasses import replace

from climt_fv import BOUNDED
from climt_fv.dycore import per_dry_air

config, planet, column, state = cases.bubble(500., humidity=.008)
low = np.zeros(config.shape)
low[-2:] = 1.                                               # a tag for the air of the two lowest layers
state = state._replace(tracers=np.stack([state.mass * low, state.mass * (1 - low)]))
tagged = replace(config, tracers=replace(BOUNDED, positive=True))   # nothing below 0; the default is BOUNDED
dt = 120. / np.ceil(120. / max_stable_dt(state, tagged, planet))
end = run(state, tagged, planet, column, dt, round(120. / dt)).state
before, after = totals(state, tagged, planet, column), totals(end, tagged, planet, column)
print(f"tagged air: {before.tracers[0]:.6f} kg/m2 before, {after.tracers[0]:.6f} after 120 s; "
      f"largest share above the two layers {per_dry_air(end)[0, :-2].max():.3f}")
assert abs(after.tracers[0] / before.tracers[0] - 1) < 1e-12 and end.tracers.min() >= 0
```

**How they move.** At the end of each stage of a step, once, with the mass that this stage moved across the faces (the mean over its sub-steps, if there are any) times the mixing ratio there, by the scheme of `config.tracers`. If the ratio is 1 everywhere this is the equation of the mass,
so a uniform tracer stays uniform to round-off. The total of each tracer is kept, and the air is the same with and without them (`tests/test_dycore_tracers.py`).

**The mixing ratio is per total mass,** water included, because that is what the fluxes move. Rain and evaporation change it a little, not the amount. `per_dry_air(state)` gives the ratio that rain leaves alone.

**Sources.** `Sources.tracers` holds what arrives, in amount per area and second: an array of the tracers' shape, or a tuple with one entry per tracer, each a scalar or of shape (nz, ny, nx). `()`, the default, means that nothing arrives, however many tracers there are, so a process that knows nothing of tracers needs no change.

**Each tracer can have its own choice:** `tracers` is one `Transport` for all, or a tuple with one for each, in the order of `state.tracers`. Each gets what it would get if all had its choice. An anomaly, which has either sign, beside a tag:

```python
from climt_fv import UNLIMITED

warm = state.mass * (state.entropy / state.mass - (state.entropy / state.mass).mean())     # of either sign
both = replace(config, tracers=(UNLIMITED, replace(BOUNDED, positive=True)))
end = run(state._replace(tracers=np.stack([warm, state.mass * low])), both, planet, column, dt, round(120. / dt)).state
assert end.tracers[0].min() < 0 and end.tracers[1].min() >= 0
```

`run` refuses a tuple of another length than the number of tracers, and a start below 0 only for a tracer with `positive=True`. Under JAX the time to compile grows with the number of different choices, not with that of the tracers.

**What limiter and `positive` do.** *Measured* from random fields of 0 and 1, the roughest there are ([the design](superpowers/specs/2026-12-26-tracers-design.md), with sub-steps):

| `limiter` | `positive` | sharp edges | a tag + the rest = 1 | a tag = the sum of its parts |
|---|---|---|---|---|
| "monotone" (default) | False (default) | false extremes of about 0.002; next to the lid and the ground up to 0.12 | to round-off | no: off by 0.12 |
| None | False | false extremes of 0.5 | to round-off | to round-off |
| "monotone" | True | the same, nothing below 0 | off by up to 0.12 next to the lid and the ground | no: off by 0.12 |
| None | True | nothing below 0, 0.5 above 1 | no: off by 0.5 | no: off by 0.24 |

- **If you add up more than two tags,** as in a budget of entrainment, take `tracers=UNLIMITED` and accept the false extremes.
- **`positive=True`** scales the flows out of a cell down where together they would take more than the cell held at the start of the step. `run` then refuses a tracer that starts below 0. Sources are never cut: a sink that takes more than there was makes the tracer negative,
  and one that takes exactly all of it leaves 0 to round-off, never less. A cell that loses more than its whole mass in a step is cut even if the tracer is uniform. `tendency` has no step, so its rates are not cut.
- **With "monotone" the layers next to the lid and the ground keep their slope only where the profile goes on beside them.** Nothing beyond them tells the limiter whether such a layer is an extreme. In a smooth profile the slope stays whole; where the profile turns or is flat it is 0.
  So a tracer can leave its range there beside a sharp edge, by up to 0.12 of it from random fields of 0 and 1, and by about 0.002 two or more layers inside. The error of the lowest layer in a smooth overturning flow on 20 layers was 0.088, against 0.077 with the whole slope, 0.110 with none and 0.061 without a limiter.
  Check that a result about air from the ground does not change with thinner lowest layers or with `tracers=UNLIMITED`.

**Many tracers cost little to compile.** *Measured* under JAX for one step with 4 sub-steps (one run each, on a busy laptop): 2.5 s without tracers, 2.6 s with 1 and 3.7 s with 50.

## What is not conserved

**Energy in time.** Energy is exact in space, so without sources what changes it is the time step alone. *Measured* for the dry bubble over 120 s, the error falls six- to
eightfold at each halving of the step, which is third order (the Runge–Kutta scheme is formally third order for linear problems only, second otherwise). With
sources it is **first order**, because `step` holds the sources, and the entropy they give, over the whole step: the remainder above halves with the step. The same is
scored for a prescribed rate of condensation in `tests/test_dycore_gates.py`.

**Energy that the acoustic sub-steps remove.** With `n_acoustic` ([below](#how-long-a-step-may-be)) the vertical solve damps some of the motion, because it is off-centred: it gives the new values a little more weight than the old ones, which keeps sound from growing. The model does not return the loss as heat, as it does for the losses of the advection. *Measured*, the energy that changes without
anything stating it, with 4 sub-steps:

| case | step | change | as a rate | explicit step |
|---|---|---|---|---|
| density current, 400 m, 900 s | 2.4 s | −311 J/m² | −0.35 W/m² | −0.013 W/m² |
| density current, 200 m, 900 s | 1.2 s | −175 J/m² | −0.19 W/m² | −0.003 W/m² |
| bubble with prescribed rain, 250 m, 600 s | 1.5 s | −41 J/m² | −0.07 W/m² | −0.003 W/m² |
| bubble in which a cloud forms, 400 m, 10 min | 1.5 s | −83 J/m² | −0.14 W/m² | −0.02 W/m² |
| climt's 28 layers, noise of 1 m/s in the wind, cells of 10 km, one day | 60 s | −150 J/m² | −0.002 W/m², mean over the day | not run |

Nearly all of it is off-centring: without it the energy changes by +13 J/m² in the density current at 400 m and by +5 J/m² with rain. The loss with rain nearly halves at half the step. (Until the sub-steps pushed the winds half before and half after, a cloud that formed *gained* energy, 3.1 W/m² in the fourth row, and rain lost three times as much;
[section 1](acoustic_substeps.md#1-the-step) of the page on the sub-steps says why.)
**Whether to accept this loss or to return it as heat is not decided.** Mass and water stay exact. The pressure that drives the sub-steps pushes no net momentum over flat ground, but momentum is not exact over a time step, with the sub-steps or without (see **Momentum** below).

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

**Momentum.** Over flat ground and without sources the box's horizontal momentum is exact in space, but not over a time step. With the explicit step the change is tiny; with acoustic sub-steps it is larger. The reason is what the sub-steps leave out. Within a stage of the step, sound
changes the wind, and the sub-steps move mass with this change of the wind. The advection of momentum is computed once per stage and held, so the mass moved in the sub-steps does not take its momentum along.
This is a property of the scheme. Holding the advection is usual in models that step sound apart; one that steps mass × wind keeps its sum even so, but this one steps the wind.

In a uniform wind the change is 0, because what one cell gains in mass others lose. It needs differences in the wind *and* in the mass moved, so for weak disturbances it falls with their square. In one step it is of third order in the length of the step, like that of the explicit step, but larger.
*Measured* over flat ground, the change of the box's mean wind (momentum over mass) in m/s, with 4 sub-steps; the longest step is that of `max_stable_dt`:

| flow | time | longest split step | half of it | explicit step |
|---|---|---|---|---|
| bubble, 250 m, in a wind of 10 m/s | 12 min | 3×10⁻⁷ | 4×10⁻⁸ | 5×10⁻⁸ |
| density current, 400 m, in a wind of 10 m/s | 10 min | 1×10⁻⁶ | 3×10⁻⁷ | 1×10⁻⁷ |
| random differences between cells of 10 km in every field, up to about 8 m/s in the wind; mean wind 5 m/s | 1.5 h | 1×10⁻⁴ | 4×10⁻⁵ | 1×10⁻⁶ |
| the same, a tenth as strong along each layer | 1.5 h | 7×10⁻⁵ | 1×10⁻⁵ | 2×10⁻⁸ |

So in smooth flows it does not matter over such times. **In long, vigorous runs at the longest step, watch the mean wind:** `totals(...)` gives momentum and mass. Longer runs were not measured. A shorter step helped in all four flows. (`compare.py momentum` in
`docs/superpowers/specs/evidence/2026-12-26-symmetric-substep/` measures the table. Before the winds were pushed half before and half after, the longest step gave 8 to 75 times as much.)

Over hills the momentum also changes by the pressure on the ground times the slope of the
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

**How each field is carried** is a `climt_fv.Transport(scheme, limiter, positive=False)`, one for each field of the configuration. `scheme` is the reconstruction on the faces, `limiter` what
keeps it from making new extremes, and `positive=True` cuts the flows out of a cell so that nothing falls below 0. Three are ready-made: `BOUNDED` ("upwind3", "monotone"), `SMOOTH` ("upwind3", "colella_sekora") and `UNLIMITED` ("upwind3", None).

```python
from climt_fv import BOUNDED, SMOOTH, UNLIMITED, Transport
from climt_fv.dycore import DycoreConfig

config = DycoreConfig((10, 8, 8), 1e3, momentum=Transport("upwind5", None), tracers=replace(BOUNDED, positive=True))
assert (config.entropy, config.water) == (SMOOTH, BOUNDED)          # what is not given keeps its default
```

| configuration | fields and their defaults | `positive=True` for |
|---|---|---|
| `dycore.DycoreConfig` | `entropy=SMOOTH`, `water=BOUNDED`, `momentum=UNLIMITED`, `tracers=BOUNDED` | tracers |
| `dycore.sphere.SphereConfig` | `entropy=UNLIMITED`, `water=replace(BOUNDED, positive=True)`, `tracers=BOUNDED` | water, tracers |
| `benard.BoussinesqConfig` | `b=UNLIMITED`, `q=UNLIMITED`, `momentum=UNLIMITED`, `tracers=BOUNDED` | tracers |
| `shallow_water.SWParams`, `shallow_water.sphere.SphereConfig` | `tracers=BOUNDED` | tracers |

A configuration refuses what its model cannot do, such as a limiter for momentum. The names of before can still be given for one release, with a warning that says what to write; they can no longer be read, and cannot be mixed with only some of the new ones:

| old name | what it changes |
|---|---|
| `scalar_scheme` | the scheme of every field but momentum |
| `momentum_scheme` | the scheme of `momentum` |
| `limiter`, one or a pair | the limiter of `entropy` and of `water`; on the sphere, one for the waters also sets `water.positive` and None clears it. Between plates that of `b` and `q`, where "positive" is for `q` alone |
| `tracer_limiter`, `tracer_positive` | the limiter and `positive` of every one of `tracers` |

**w momentum of arriving mass.** Rain and vapour from the ground carry no w of their own: mass that arrives takes the w it finds. So w momentum is not conserved, and the
difference in kinetic energy goes to heat, of either sign.

**Water** can become slightly negative without a limiter. `water=BOUNDED`, the default, prevents this. Inside the column it also keeps water below its largest value, **but not in the layers next to the
lid and the ground**: the values beyond the ends are extrapolated linearly, so the limiter does not see a minimum or maximum there as one. Any limiter for water therefore also shrinks the parabola of the two end layers until it is nowhere
negative. *Measured* with 10 layers in an overturning wind, 40 steps: a dry top or lowest layer beside air with a vapour mass fraction of 0.01 stays at 0 or above (without a limiter it falls to −6.6×10⁻⁴ and −7.3×10⁻⁴); a top layer with 0.01 above dry air
rises 6.7×10⁻⁴ above that, a lowest layer 7.5×10⁻⁴; a step in the middle of the column stays within its bounds to round-off.
Entropy has `SMOOTH`: its limiter `colella_sekora` spares smooth peaks, which suits entropy; it lets water become slightly negative, so water keeps `monotone`. `entropy=UNLIMITED, water=UNLIMITED` turns both off. [The page on the slice](vertical_slice.md), section 4, shows what it changes.

## How long a step may be

**The picture.** The explicit step moves sound together with everything else, so sound may cross neither a cell nor a layer in one step. The thinnest layer sets the step. The lowest of climt's 28 layers is 46 m deep, which allows 0.09 s however wide the cells are.
With `n_acoustic=4` in the configuration, sound moves apart from the rest: implicitly in the vertical, and in four short sub-steps in the horizontal. Then the width of the cells sets the step, and thin layers do not.

`max_stable_dt` gives 0.8 of the estimated limit, `safety=1.` the limit itself. With sub-steps, hand it the column too:

```python
import dataclasses

from climt_fv.dycore import Column, DycoreConfig, DycoreState, Planet, balanced_heights

# the 28 layers of climt.get_grid: pressures of the interfaces in Pa, with the lid at 20 Pa
below_lid = np.cumsum(np.sin(np.linspace(.1, np.pi - .1, 28)))
interfaces = (20. + (1e5 - 20.) * np.concatenate([[0.], below_lid / below_lid[-1]]))[:, None, None]
planet, column = Planet.earth(), Column(20., np.diff(interfaces, axis=0) / (1e5 - 20.))

for name, ny in (("a slice", 1), ("three dimensions", 8)):
    for spacing in (1e3, 1e4):
        explicit = DycoreConfig((28, ny, 8), spacing)
        split = dataclasses.replace(explicit, n_acoustic=4)
        mass = np.diff(interfaces, axis=0) / planet.g0 + np.zeros(explicit.shape)
        entropy = mass * thermo.sigma(288., .5 * (interfaces[1:] + interfaces[:-1]), mass, (), planet)
        z = balanced_heights(mass, entropy, (), 0., planet, column)
        wind = tuple(20. + 0 * mass for _ in explicit.geometry.shifts)      # 20 m/s along x, and along y if there is one
        state = DycoreState(wind, mass, entropy, (), z, 0 * mass)
        short, long = (max_stable_dt(state, c, planet, column=column) for c in (explicit, split))
        print(f"{name}, cells of {spacing / 1e3:.0f} km: {short:.3f} s explicit, {long:.1f} s with 4 sub-steps")
        assert long > 40 * short
```

So a step can be about 6 s per km of cell width in a slice and 4.4 s per km in three dimensions. To use the sub-steps, hand `split` to `run` or `step` in place of `explicit`; nothing else changes. Without `n_acoustic` the step is the explicit one.

**When to use them.** When the layers are much thinner than the cells are wide. A split step costs 1.5 to 3 explicit ones, and in a slice on climt's layers it is 70 times longer with cells of 1 km and 700 times with cells of 10 km.
Where layers are as deep as the cells are wide there is less to gain. *Measured* for the density current at 200 m under JAX: 750 split steps took 17.0 s and 3283 explicit ones 25.3 s, so a split step cost 2.9 explicit ones and the run was 1.5 times faster. (Each is the fastest of three
runs with nothing else of ours running. The ratio varies with the machine's load: in three earlier pairs a split step cost 1.5 to 2.3 explicit ones, and the run was 1.9 to 2.8 times faster. These times are from before the second push of the winds, which adds 0 to 3 % in a slice.) In return the split step loses more energy ([above](#what-is-not-conserved)).

**Strong damping belongs at the stages.** `step` holds the sources over a step. Friction held like this damps a sound wave only while the wave turns by less than half a turn in the step. Beyond that its wind has reversed and the held friction
pushes along with it, however weak it is ([derivation and runs](superpowers/specs/evidence/2026-12-27-plates-substeps/README.md)). The explicit step never gets there; with sub-steps the shortest waves do from about 0.4 of the limit. Off-centring hides it if the damping is weak. So with sub-steps hand conduction, viscosity or a strong drag to
`step_with_forces(state, config, planet, column, dt, forces, sources)` instead: `forces(state)` is evaluated at every stage and returns `(Forces(momentum, energy, force_w), booked)`, and the step also returns the `booked` of the last stage, such as the fluxes at the ground, whose rates are those of the step.
`run` does not take forces: loop over the step. The box between plates (`climt_fv.benard.box`) does this by itself. The processes that the package holds, over a slab or a fixed ground and in the density current, are weak enough: off-centring outweighs them ([measured](superpowers/specs/evidence/2026-12-27-held-damping/README.md)). With `off_centring=0` it does not.

**In wind that changes with height** sound that turns by half a turn per step would grow with sub-steps, whatever acts on the air, from about 0.62 of the limit on. `sound_damping`, 0.05 by default, [prevents it](acoustic_substeps.md#sound-in-wind-with-shear), and the default of `max_stable_dt`, 0.8 of the limit, can be used. With `sound_damping=0` take `max_stable_dt(..., safety=.5)`.

**When not.** The hydrostatic model (`hydrostatic=True`) refuses `n_acoustic` with a `ValueError`. It has no vertical sound and so no vertical limit: its step depends on the width of the cells, and on how much air passes between two layers (the second term of the limit below), already. Nor do the sub-steps cure [extremely uneven layers](#known-limitation-extremely-uneven-layers).

**The limit** with `n` sub-steps is

    1/Δt = (speed of sound + largest horizontal wind) √(Σ 1/Δx²) / min(n / √(1 + 2 s), 2.8) + largest (mass passed between two layers per second / mass of the lighter one)

s is `sound_damping`: the damping shortens the longest stable sub-step. That counts with 2 sub-steps, where the limit is 5 % shorter with the default 0.05, and not with 4 or more unless s is above 0.52. The sum is over the directions: 1/Δx² in a slice, 2/Δx² on squares, 1.5/Δx² on hexagons. The second term is there because vertical advection stays explicit. It is 0 in a uniform wind and matters where air rushes through thin layers. *Measured* in the package, with 10 equal layers, cells of 1 km and a wind of 20 m/s
along x and y: small noise decays over 2400 steps at this limit, in a slice, on squares and on hexagons. At 1.4 times the limit it still decays, and at 1.5 times the run blows up. `run` refuses a step beyond the limit of the state it starts from. If the wind grows much during a run, take a shorter step from the start.

**More than 4 sub-steps gain nothing.** They shorten only the steps of sound. The advection is still held over a whole stage, and in a wind the longest step is then 2.8 in the units above, however many the sub-steps (*measured* in a model of one layer, [section 3](acoustic_substeps.md#3-the-longest-step) of the page on the
sub-steps). *Conjecture* for the reason: near this step the shortest wave of sound goes round once per step, so the held advection pushes it in step with itself.

**The longest stable step is not always the accurate one. On fine grids, try half of it.** The vertical solve gives the new values a little more weight than the old ones: (1 + `off_centring`)/2 = 0.55 with the default `off_centring=0.1`. This is needed. Without it sound on climt's layers with cells of 1 km grows by 25 e-foldings per
hour in a wind of 60 m/s. But it makes the error first order in time. When cells, layers and step are halved together, this error halves, while the error in space falls to about a quarter. So it shows on the finest grid first. *Measured* for the waves of the scores below, with 40 layers and cells of 250 m, as rms error over rms value. There the limit is 2.1 s and `max_stable_dt` gives 1.7 s, so both split steps are stable:

| step | T′ | u | w |
|---|---|---|---|
| explicit, 0.37 s | 0.0072 | 0.0134 | 0.0380 |
| 4 sub-steps, 1.5 s | 0.0101 | 0.0175 | 0.0492 |
| 4 sub-steps, 0.75 s | 0.0081 | 0.0148 | 0.0400 |
| 4 sub-steps, 0.375 s | 0.0073 | 0.0137 | 0.0372 |
| 0.75 s, without the damping of sound | 0.0077 | 0.0137 | 0.0383 |

With 10 and 20 layers the errors of the split step are at most 3 % above those of the explicit one, at four times its length. With 40 layers about three quarters of the extra error of u at 0.75 s comes from the damping of sound, `sound_damping`, which is needed in wind with shear.

The sources of a process are held over the whole step, so a longer step makes their error larger too. A process that acts faster than the step needs a shorter one.

**Water.** With the limiter `monotone` water stays at 0 or above with the sub-steps too, in the one case tried: a dry layer next to the lid or the ground beside vapour of 0.01, in an overturning wind, 40 steps at the longest step. Without a limiter it falls to −1.4×10⁻³ at the lid and −2.0×10⁻³ at the ground. The limiter
acts on the face values, and the sub-steps then change the fluxes, so this is a measurement and not a guarantee.

How the sub-steps work, and what was measured before they were built, is in [the page on the sub-steps](acoustic_substeps.md).

## Known limitation: extremely uneven layers

The model should leave air at rest alone. *Measured* with a linear calculation over flat ground, it does, hydrostatic or not, for the layers of `climt.get_grid` with the lid at 0.2 hPa, for equal and stretched layers, and for layers split into 4 at the ground, in the
middle or at the lid. Of 22 grids, 8 of them random, in isothermal air, a troposphere, and a troposphere below a warm stratosphere, one fails: 14 random layers with the lid at 2 hPa, in which one of 127 hPa lies on one of 11 hPa. There noise grows by 0.4 to 8
e-foldings per hour in the non-hydrostatic model. Two other random grids have neighbours that differ 10 times in thickness and are quiet, so this is no sharp limit.

The acoustic sub-steps cure it only in wide cells. *Measured* at rest on these 14 layers, with steps of 6 s per km: with cells of 1 km no mode grows since the sub-steps damp sound (before, one grew by 0.10 e-foldings per hour), and with cells of 250 m one still grows by 0.30.

The numbers and the reason are in [the vertical slice](vertical_slice.md), section 3; strict expected failures in `tests/test_dycore_stability.py` and `tests/test_dycore_acoustic_stability.py` hold the case that fails.

## Scores

Measured with the explicit step and with `n_acoustic=4`, and held by `tests/test_dycore_gates.py` and `tests/test_dycore_acoustic_gates.py`. The explicit scores, beside the prototype's, are in [the vertical slice](vertical_slice.md), section 4. All rows are non-hydrostatic; the step is in brackets. They were measured without a limiter. With the default one the front of the density current is at 15 239 m in cells of 400 m and at 15 282 m in cells of 200 m, with either kind of step.

| case | score | explicit | 4 sub-steps |
|---|---|---|---|
| waves, 10 layers | rms error over rms value of T′, u, w | 0.091, 0.129, 0.275 (1.46 s) | 0.088, 0.124, 0.268 (6 s) |
| waves, 20 layers | | 0.027, 0.048, 0.137 (0.73 s) | 0.026, 0.050, 0.132 (3 s) |
| waves, 40 layers | | 0.0072, 0.0134, 0.0380 (0.37 s) | 0.0081, 0.0148, 0.0400 (0.75 s) |
| air at rest over a 1000 m hill, 10 layers | largest false wind after 1 and 3 hours | 0.50, 0.54 m/s (1.3 s) | 0.50, 0.53 m/s (6 s) |
| density current, 400 m | front after 900 s | 15 406 m (0.55 s) | 15 408 m (2.4 s) |
| density current, 200 m | | 15 474 m (0.27 s) | 15 474 m (1.2 s) |
| warm bubble, 250 m | largest w after 300 s | 8.738 m/s (0.35 s) | 8.741 m/s (1.5 s) |
| bubble with prescribed rain, 250 m | largest w after 600 s | 21.82 m/s (0.35 s) | 21.82 m/s (1.5 s) |

- **Waves** under the lid are scored against a linear solution. With the explicit step the error of T′ falls 3.4 to 4.0 times per halving of the grid. Most of it with 10 layers is that the waves travel too slowly, by about (m Δz)²/12 for a vertical wavenumber m.
- **Air at rest over the hill** moves more in the hydrostatic model: 0.82 and 0.65 m/s after 1 and 3 hours.
- **Density current** (Straka et al. 1993): the published models put the front between 14 533 and 17 070 m, as quoted by later papers.
- **Energy with prescribed condensation**, explicit: what no process stated is −1.75 J/m² of 3.7×10⁶ with rain, and falls 4.5 times at half the step. The sources are held over a step, so at short steps it halves with the step. With the sub-steps see [above](#what-is-not-conserved).

## Gradients

`jax.grad` through `run` works with the explicit step and agrees with a finite difference (`tests/test_dycore_model_jax.py`), but the backward pass compiles much more slowly than the forward run: that test takes about 20 minutes, nearly all of it compiling.

**With `n_acoustic`, differentiate a loop over `step`, not `run`.** `run` compiles its loop, and `jax.grad` of a compiled run of 2 steps had not finished compiling after 15 minutes of processor time. Without `jax.jit` the gradient of 2 steps of a small box took about 90 s and agreed with a finite difference to 5×10⁻¹¹
(`tests/test_dycore_acoustic_jax.py`). The cause of the slow compilation has not been looked for in either case. The forward step compiles in well under a minute.

## Running the example

    python examples/density_current.py --spacing 200 --plot
    python examples/density_current.py --spacing 200 --substeps 4 --plot

The second runs the same current with four acoustic sub-steps, in steps between four and five times longer.
