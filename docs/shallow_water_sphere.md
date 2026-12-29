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
  then grid-scale noise fills the flow. For climates a quarter of it is enough on 64 rows (next section).
- **Potential enstrophy** is not conserved.

**The polar filter S acts twice.** Rows near a pole have narrow cells, so S damps the short waves along them, more so the nearer the pole. The mass m of the cells is carried by S(m S(u)), and the acceleration f enters as S(m S(f)) / m:

- *The inner S* takes the short waves out of the wind.
- *The outer S* takes them out of the product as well. A uniform wind over a depth with short waves also moves those waves. Until version 0.4.1 nothing held them, and cells next to a pole could run dry (issue 33).
- *Both have the same form* because S and the product with m are symmetric: the work of the pressure on the wind, u · S(m S(f)), equals f · S(m S(u)), what the flux brings to the depth. So the energy closes.
- *The ground* pushes on the filtered depth, so near the poles the torque of a mountain is that of a smoothed depth.

## How much upwinding a climate needs

The water is drawn towards the unstable jet of Galewsky et al. (80 m/s) with a time scale of 10 or 30 days, so that eddies grow for ever. Averages leave out the first 100 days and cover 300 days (200 on 128 rows). "Eddies" is their kinetic energy over the sphere, "waves 8–31" the variance of the winds in these zonal wavenumbers between 25 and 65° N, both in m²/s². *Measured*:

| rows | `upwind` | eddies, 10 days | eddies, 30 days | waves 8–31, 10 days | waves 8–31, 30 days | lost a day, 10 / 30 days |
|---|---|---|---|---|---|---|
| 128 | 1 | 16.6 | 14.0 | 2.9 | 1.6 | 0.21 / 0.14 % |
| 128 | 0.25 | 17.3 | 16.2 | 4.0 | 3.2 | 0.07 / 0.05 % |
| 64 | 1 | 13.4 | 9.2 | 2.4 | 0.8 | 1.00 / 0.56 % |
| 64 | 0.5 | 15.4 | 11.6 | 3.3 | 1.8 | 0.66 / 0.40 % |
| 64 | 0.25 | 16.3 | 13.7 | 3.9 | 2.8 | 0.43 / 0.27 % |
| 64 | 0.125 | 17.6 | 15.0 | 6.5 | 4.1 | 0.27 / 0.18 % |
| 64 | 0.0625 | 17.3 | 15.6 | 8.6 | 6.0 | 0.18 / 0.12 % |
| 64 | 0 | 18.3 | 15.3 | 14.6 | 51.7 | 0 |
| 32 | 1 | 3.8 | 1.6 | 0.4 | 0.1 | 2.7 / 1.2 % |
| 32 | 0.25 | 9.4 | 5.9 | 5.6 | 1.4 | 1.8 / 0.9 % |
| 32 | 0 | 14.4 | 15.5 | 43.5 | 70.6 | 0 |

- **On 64 rows use `upwind=.25`.** It gives the small waves of the 128-row run with the same share to 15 %, and its eddies are 6 % (10 days) and 15 % (30 days) weaker. An eighth brings the eddies closer in the slow case (7 %), but makes the small waves 30 to 60 % too strong.
- **The full share, the default, is too much on 64 rows:** the eddies are 23 and 43 % weaker. The weaker the forcing, the more it matters.
- **None is too little:** variance piles up in the short waves, and with 30 days the jet falls from about 50 to 45 m/s.
- **32 rows are too coarse** for this jet: no share gives both the eddies and the small waves.

*Does not show:* that 128 rows are converged, since there too the full share weakens the eddies by 4 and 14 %; nor what the 3-D model needs, where the energy comes back as heat and the scheme is another.
These runs are from before the polar filter acted twice. Runs: `upwind_climate.py` and `results/upwinding-climates.txt` in `docs/superpowers/specs/evidence/2026-12-27-waiting-simulations/`.

## Tracers

`state.tracers` holds any number of passive tracers, one array (tracer, row, column) of ratio × depth, in m. The water's own fluxes carry them in each stage of a step, so a uniform ratio stays uniform:

```python
from climt_fv.shallow_water.sphere import tracer_totals

ratio = np.zeros((2, *state.h.shape))
ratio[0] = 1.                                           # uniform
ratio[1, 8:] = 1.                                       # a tag of the northern half
marked = state._replace(tracers=ratio * state.h)
end = run(marked, config, planet, dt, 5, ground=ground).state
assert abs(end.tracers[0] / end.h - 1).max() < 1e-12
assert np.allclose(tracer_totals(end, config, planet), tracer_totals(marked, config, planet), rtol=1e-13)
```

- **`SphereConfig(..., tracers=...)`** says how they are carried, a `climt_fv.Transport`, or a tuple with one for each tracer, with a scheme, a limiter ("monotone", the default, "colella_sekora" or None) and `positive` ([the old names](dycore_box.md)). A tag and the rest add up with "monotone"; three or more tags need None, because a limiter treats each tracer by itself.
- **`positive=True`** takes no more out of a cell in a step than was there. Where the water is shallow and fast, more than a cell's own depth can pass through it in one step, and then even a uniform tracer is cut. At 10 m depth and
  40 m/s over the poles the largest share was 1.32 per step. The cut treats each tracer by itself
  too: in a random flow a tag and the rest were off by up to 0.03.
- Tracers need an even number of columns, and `max_stable_dt` is shorter for some schemes when there are tracers.

## Scores

`tests/test_sphere_gates.py`, with third-order upwind faces. "†" marks bars that were set from runs of the prototype, so they only guard against getting worse.

| Case | Rows | Result | Bar |
|---|---|---|---|
| Williamson test 2 over the poles of a planet at rest, 5 days: rms error of h | 32 → 64 | 6.7×10⁻⁵ → 1.6×10⁻⁵ | second order |
| the same, largest error | 32 → 64 | 2.3×10⁻⁴ → 6.4×10⁻⁵ | falls |
| Test 2 along the equator, 5 days | 32 | round-off | 10⁻¹³ |
| Galewsky's jet without its bump, 5 days: rms error of h | 64 | 3.6×10⁻⁴ | 4×10⁻⁴ † |
| The jet with its bump, 6 days: share of short waves in u | 64 | 2×10⁻⁶ | 10⁻⁴ † |
| the same, largest vorticity | 64 | 13.4×10⁻⁵ s⁻¹ | none; 13.9 in Thuburn et al. (2014) |
| Test 5, the mountain, 15 days: rms difference between the two | 32, 64 | 9.7×10⁻³ | 1.1×10⁻² † |
| the same | 64, 128 | 3.2×10⁻³ | 3.7×10⁻³ † |
| Test 6, the Rossby–Haurwitz wave, 14 days: angular momentum; share in wavenumbers 4, 8, … | 64 | round-off; 1.0000 | 10⁻¹²; 0.999 |
| Noise, 100 days: share of short waves | 32 | 4×10⁻⁹ | 10⁻³ † |
| Eddies of 1500 m/s on a hot Jupiter, 2 days: lowest depth over the mean | 36 | above 0.1 | runs; dry on day 0.58 with the filter on the winds alone |

Test 2 along the equator is exact by construction, so it shows no accuracy; the flow over the poles does. Energy lost, over the initial kinetic energy: 4.1 % in 6 days of the unstable jet, 1.1 % in 15 days of the mountain and 2.6 % in 14 days of the wave, all at 64 rows, and 31 % in 100 days of noise at 32.

**The mountain case converges:** each doubling of the rows cuts the difference to the next grid by 3.0 in rms and 3.1 at the largest, between first and second
order. The energy lost falls from 5.7 % of the kinetic energy at 32 rows to 1.1 % at 64 and 0.16 % at 128.

## Limits

- The planet turns about the axis of the grid, so the published cases with a tilted axis can't run.
- Rows of equal width only ("dh"), at least 4 of them. `Rows.of` refuses others.
- **The time step falls as the square of the spacing** when wind blows over a pole at speed W: r Δφ Δλ √3/(2W). The filter tames gravity waves there, but must let the broad flow pass. `max_stable_dt` includes it.
- **Layers that empty.** A cell without water stops the run.
- **Winds of 1500 m/s,** as on hot Jupiters: 2 of 5 runs of the prototype failed next to a pole (`sphere_gate.md`, section 4). With the filter on the fluxes too, seeds 0, 2 and 3 run for 10 days at 36 rows and seed 2 also at 72. With a quarter of the upwind part seed 2 still fails, on day 1.6 and at 67.5° S, not beside a pole.
- The second filter raises the largest error of a smooth flow over the poles by 10 to 26 % (16 to 64 rows). The mean and rms errors stay the same within 1 %.
- In general flow the error of ∂u/∂t in the row at the pole stays bounded and does not shrink (`sphere_gate.md`, section 8).
