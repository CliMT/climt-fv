# Shallow water on the sphere

`climt_fv.shallow_water.sphere` is one layer of water on a rotating sphere with ground. It is the last test of the horizontal scheme before three dimensions: its operators,
[`climt_fv.angular_momentum`](../climt_fv/angular_momentum.py), take any mass per cell and any number of layers, so the 3-D model can call them unchanged. Why the scheme looks as it does is in
[`sphere_gate.md`](sphere_gate.md); the choices are in the [design](superpowers/specs/2026-12-25-shallow-water-sphere-design.md).

**The idea.** The eastward wind changes only when angular momentum moves from cell to cell or when something pushes. So the model carries the angular momentum itself, a = R(u + ΩR) with R = r cos φ
the distance from the axis:

    ∂h/∂t       = −∇·(h u⃗)
    ∂(h a)/∂t   = −∇·(h a u⃗) − g h ∂(h + b)/∂λ
    ∂v/∂t       = −u⃗·∇v − (u² tan φ)/r − 2Ω u sin φ − (g/r) ∂(h + b)/∂φ

h is the depth and b the height of the ground. Summed over the globe the fluxes cancel, and so does the pressure on the water itself. Only the push on the ground is left. To put it another way, no
numerical error can speed up or slow down the planet's jets as a whole.

## A run

A case brings a configuration (shape and schemes, static), a planet, the ground and a state. Here a westerly flow meets a mountain at a coarse 11°:

```python
import numpy as np

from climt_fv.shallow_water import cases
from climt_fv.shallow_water.sphere import energy, max_stable_dt, run, tendency, total_angular_momentum, winds

config, planet, ground, state = cases.mountain(16)
dt = max_stable_dt(state, config, planet)
steps = int(np.ceil(cases.DAY / dt))
end = run(state, config, planet, dt, steps, ground=ground).state
u, v = winds(end, config, planet)
assert 15 < abs(u).max() < 60 and abs(v).max() > 1
```

To run on JAX, give it a state of JAX arrays: `SphereState(*map(jnp.asarray, state))`. Your own state comes from `from_winds(h, u, v, config, planet)`, with h at `latitudes` × `longitudes`, u half a cell
further west, and v on the `latitude_edges` between the poles. Rows run from south to north.

## What is conserved, and what is not

In space, all of it to round-off, with the polar filter on:

```python
rates, flux = tendency(state, config, planet, ground)
area = planet.radius**2 * np.cos(config.latitudes)[:, None] * np.pi / config.rows * 2 * np.pi / config.columns
assert abs((area * rates.h).sum()) < 1e-13 * abs(area * rates.h).sum()              # volume
assert flux.removed.shape == state.h.shape                                          # the energy that is lost, by cell

level = cases.noise(16)                                                             # its ground is the same all around
turn = tendency(level.state, level.config, level.planet, level.ground)[0].angular_momentum * area
assert abs(turn.sum()) < 1e-13 * abs(turn).sum()                                    # angular momentum
```

- **Volume and angular momentum** also keep to round-off over a time step.
- **Energy** changes over a step at third order in Δt.
- **The upwind part removes kinetic energy, and it is lost.** Shallow water has no heat to put it in; `StepFlux.removed` says how much, cell by cell. The 3-D model will return it as heat. `upwind=0` turns it off, and
  then grid-scale noise fills the flow. How much of it climate runs need is not known.
- **Potential enstrophy** is not conserved.

## Scores

`tests/test_sphere_gates.py`, with third-order upwind faces. "†" marks bars that were set from runs of the prototype, so they only guard against getting worse.

| Case | Rows | Result | Bar |
|---|---|---|---|
| Williamson test 2 over the poles of a planet at rest, 5 days: rms error of h | 32 → 64 | 6.7×10⁻⁵ → 1.6×10⁻⁵ | second order |
| the same, largest error | 32 → 64 | 1.8×10⁻⁴ → 5.5×10⁻⁵ | falls |
| Test 2 along the equator, 5 days | 32 | round-off | 10⁻¹³ |
| Galewsky's jet without its bump, 5 days: rms error of h | 64 | 3.6×10⁻⁴ | 4×10⁻⁴ † |
| The jet with its bump, 6 days: share of short waves in u | 64 | 2×10⁻⁶ | 10⁻⁴ † |
| the same, largest vorticity | 64 | 13.4×10⁻⁵ s⁻¹ | none; 13.9 in Thuburn et al. (2014) |
| Test 5, the mountain, 15 days: rms difference between the two | 32, 64 | 9.7×10⁻³ | 1.1×10⁻² † |
| the same | 64, 128 | 3.2×10⁻³ | 3.7×10⁻³ † |
| Test 6, the Rossby–Haurwitz wave, 14 days: angular momentum; share in wavenumbers 4, 8, … | 64 | round-off; 1.0000 | 10⁻¹²; 0.999 |
| Noise, 100 days: share of short waves | 32 | 3×10⁻⁷ | 10⁻³ † |

Test 2 along the equator is exact by construction, so it shows no accuracy; the flow over the poles does. Energy lost, over the initial kinetic energy: 4.1 % in 6 days of the unstable jet, 1.1 % in 15 days of the mountain and 2.6 % in 14 days of the wave, all at 64 rows, and 31 % in 100 days of noise at 32.

**The mountain case converges:** each doubling of the rows cuts the difference to the next grid by 3.0 in rms and 3.1 at the largest, between first and second
order. The energy lost falls from 5.7 % of the kinetic energy at 32 rows to 1.1 % at 64 and 0.16 % at 128.

## Limits

- The planet turns about the axis of the grid, so the published cases with a tilted axis can't run.
- Rows of equal width only ("dh"), at least 4 of them. `Rows.of` refuses others.
- **The time step falls as the square of the spacing** when wind blows over a pole at speed W: r Δφ Δλ √3/(2W). The filter tames gravity waves there, but must let the broad flow pass. `max_stable_dt` includes it.
- **Layers that nearly empty.** The balance of v² next to a pole divides by a sum around it, which stays well above zero until depths there differ about a hundredfold. A cell without water stops the run.
- Winds of 1500 m/s, as on hot Jupiters: 2 of 5 runs of the prototype failed, for a reason not known (`sphere_gate.md`, section 4).
- In general flow the error of ∂u/∂t in the row at the pole stays bounded and does not shrink (`sphere_gate.md`, section 8).
