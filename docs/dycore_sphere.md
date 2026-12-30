# The hydrostatic model on the sphere

`climt_fv.dycore.sphere` (experimental) solves the equations of a shallow, hydrostatic atmosphere, dry or moist, on a rotating sphere with ground, on NumPy or JAX. The choices are in the
[design](superpowers/specs/2026-12-25-hydrostatic-sphere-design.md), the scheme along the ground in [`shallow_water_sphere.md`](shallow_water_sphere.md), the thermodynamics in [`dycore_box.md`](dycore_box.md).

**The idea.** The model is one layer of shallow water per level, coupled by pressure and by the exchange of mass between layers. Two things are carried so that they cannot drift. The eastward wind is carried as angular momentum,
which changes only when it moves from cell to cell or when the ground pushes. And whatever kinetic energy the numerics take out of the winds goes back to the same air as heat. This can be formalised as

    ∂m/∂t       = −∇·(m u⃗) − δṁ
    ∂(m A)/∂t   = −∇·(m A u⃗) − δ(ṁ A) − m α ∂p/∂λ − m g ∂z/∂λ,      A = a cos φ (u + Ω a cos φ)
    ∂v/∂t       = −u⃗·∇v − (ṁ/m) δv − (u² tan φ)/a − 2Ω u sin φ − (α ∂p/∂φ + g ∂z/∂φ)/a
    ∂(m σ)/∂t   = −∇·(m σ u⃗) − δ(ṁ σ) + heat/T

m is the mass of a layer per unit area, a the planet's radius, σ = c_p ln(T/T₀) − R ln(p/p₀), ṁ the mass that sinks through the interfaces and δ the difference between the lower and the upper interface of a layer. Waters move like σ, without the heat.
To put it another way, u changes only by what is carried and by what pushes, and after all layers are summed the only push left is that of the ground. Pressure, temperature and height follow from m, σ and the waters without iteration.

## A run

A case returns `(config, planet, column, state)`: shapes and schemes (static), the constants, what the layers lie in, and the state. Here Held and Suarez's forcing starts to act on air at rest, on a coarse 15° grid:

```python
import numpy as np

from climt_fv.dycore.cases import sphere as cases
from climt_fv.dycore.sphere import air, from_winds, max_stable_dt, rows_of, run, tendency, totals, winds

config, planet, column, state = cases.held_suarez(12, 10)
dt = max_stable_dt(state, config, planet, column)
end = run(state, config, planet, column, dt, 20, forcing=cases.held_suarez_forcing).state
u, v = winds(end, config, planet)                       # on the west faces, and on the row edges between the poles
T = air(end, planet, column).T                          # with p, the pressure of the interfaces and their heights
assert T[-1, 6].mean() > T[-1, 0].mean() + 2            # the tropics are warmer near the ground
```

- **On JAX,** give `run` a state of JAX arrays: `jax.tree.map(jnp.asarray, state)`.
- **Your own state** comes from `from_winds(mass, u, v, T, water, config, planet, column)`. Arrays are (level, row, column), level 0 at the top and row 0 in the south. All is at `latitudes` × `longitudes`, but u is half a cell further west and v
  on the `latitude_edges`. `water` is `()`, `(vapour,)` or `(vapour, *condensates)`, in kg/m².
- **`SphereColumn`** holds the pressure at the lid, each layer's share of a change of the column's mass (δB of hybrid levels) and the height of the ground.
- **A forcing** is a function `(state, dt, config, planet, column) → state` that acts after each step. It may change anything, and what it adds is in no budget.
- **Processes** bring rates of mass, water, momentum and energy into the step itself, and their budgets close: see [below](#evaporation-and-rain).
- **The other cases** are `baroclinic_wave`, `mountain` and `tropical_cyclone`; the last one runs with `climt_fv.dycore.cases.simple_physics.forcing()`.

## What is conserved, and what is not

In space all of it closes to round-off, with the polar filter and any limiter on and over any ground:

```python
config, planet, column, state = cases.tropical_cyclone(12, 10)
rates, report = tendency(state, config, planet, column)
area = rows_of(config, planet).area
for rate in (rates.mass, *rates.water):
    assert abs((rate * area).sum()) < 1e-13 * abs(rate * area).sum()
turn = rates.angular_momentum * area
assert abs(turn.sum() - report.torque) < 1e-13 * abs(turn).sum()        # all but the push of the ground

new = run(state, config, planet, column, 600., 3).state
before, after = totals(state, config, planet, column), totals(new, config, planet, column)
assert abs(after.mass / before.mass - 1) < 1e-13 and abs(after.water[0] / before.water[0] - 1) < 1e-13
assert abs(after.kinetic + after.rest - before.kinetic - before.rest) < 1e-11 * before.rest
```

- **Mass, water and angular momentum** also keep over a time step.
- **Energy** changes over a step by the error of RK3: over a fixed time, half the step leaves about a seventh. `Report.heat` says how much heat was returned, and `Report.removed` which part of it the upwind faces took from the winds.
- **Water never becomes negative** with `positive=True` in `config.water`, which is the default: the flows out of a cell are scaled down until they take no more than was there at the start of the step. A `water` of your own needs `positive=True` too:
  `water=BOUNDED` alone lets it fall a little below zero. `replace(config.water, scheme="upwind5")` keeps what was there.
- **Not conserved:** potential vorticity, entropy, and what the two test forcings do. Held and Suarez's drag loses its energy, and the simple physics keeps the mass of a layer when vapour leaves it, both as published.

## Evaporation and rain

Vapour is part of the air's mass, so rain makes the air lighter. A process therefore says what it brings, per area and second: mass, waters, momentum and energy, never a heating. The model finds the warming, and the exchange between the layers that keeps their shares. This can be formalised as

    heat of a layer = energy brought − energy that this mass and water have in the layer as it is − work done on the winds

To put it another way, whatever a process brings, the energy of the air changes by the energy it states. `run` calls `processes(state, t, config, planet, column)` once per step, and once more before the first to check `dt`; `climt_fv.dycore.sphere_sources` makes what it returns:

```python
from climt_fv.dycore import sphere_sources

config, planet, column, state = cases.tropical_cyclone(12, 10)
into_rain = 1e-5 * (np.arange(10) > 4)[:, None, None]                           # kg/m2/s in each layer


def processes(state, t, config, planet, column):
    rain, fallen = sphere_sources.raining_out(into_rain, state, config, planet, column)
    vapour = sphere_sources.from_ground(3e-5, 300., state, config, planet, column)
    return sphere_sources.add(rain, vapour)


new = run(state, config, planet, column, 600., 3, processes=processes).state
got = sphere_sources.brought(processes(state, 0., config, planet, column), config, planet)
before, after = totals(state, config, planet, column), totals(new, config, planet, column)
assert abs(after.mass - before.mass - 3 * 600 * got.mass) < 1e-13 * before.mass     # these rates do not change
```

- **Makers:** `from_ground` (vapour at the ground's temperature, turning with the planet), `raining_out` and `falling` (rain takes the enthalpy, wind and kinetic energy of the layer it leaves; they also return what reaches the ground), `condensation` and
  `conversion` (cloud that stays), `leaving` (condensate that is just gone), `from_tendencies` (dT/dt and dq/dt of physics that counts on layers of fixed mass, as climt's does), `add` and `zero`.
- **Mass, water and angular momentum** change by exactly the step times what was stated. **Energy** follows to second order in the step, because the heat is computed at every stage: with rain of 500 mm/day at its peak, an hour leaves 3×10⁻⁴ W/m² at 600 s and
  7×10⁻⁵ at 300 s. Computed once per step, it left 1.6 W/m².
- **`from_tendencies` is slow near pure vapour.** The layer gets lighter as its vapour goes, so its share q changes by (1 − q) of the dq asked for. In air rich in vapour, solve for the mass that condenses and use `raining_out`.
- **The polar filter does not act on what sources do to the winds.** Rain that alternates from cell to cell left noise in the winds beside the poles, but the same without that push, and as much near the equator: it comes from the uneven heating.
- **Not checked:** a source that takes more water than there is leaves negative water. `run` checks `dt` against the sources of the first step only; `max_stable_dt(..., sources=...)` does it for any.
- **Dew and frost are not negative evaporation.** `from_ground` brings vapour that is at rest on the ground. Vapour that settles has the wind of the air, so give it to `leaving` in the lowest layer, and cut the rate of a bulk formula at 0 for `from_ground`.
- **The ground is yours.** `run` does not hand on what reaches it. A model with an ocean calls `step(..., sources=...)` itself.

## Tracers

A state carries any number of passive tracers in `state.tracers`, one array (tracer, level, row, column) in kg/m², mixing ratio × mass of the layer. The air's own mass fluxes carry them in each stage of a step, so a uniform ratio stays uniform. They act on nothing.

```python
ratio = np.zeros((2, *state.mass.shape))
ratio[0] = 1.                                           # uniform
ratio[1, :, 6:] = 1.                                    # a tag of the northern half
marked = state._replace(tracers=ratio * state.mass)
end = run(marked, config, planet, column, 600., 3).state
assert abs(end.tracers[0] / end.mass - 1).max() < 1e-12
assert np.allclose(totals(end, config, planet, column).tracers, totals(marked, config, planet, column).tracers, rtol=1e-13)
```

- **`SphereConfig(..., tracers=...)`**, a `climt_fv.Transport` ([all fields and their old names](dycore_box.md)), is one for all tracers, or a tuple with one for each. Its limiter is "monotone" by default, "colella_sekora" or None.
- **`positive=True`** in it takes no more out of a cell in a step than was there, so that no tracer falls below 0. `run` then refuses a negative one.
- **In the end layers a limiter must guess,** because nothing beyond the lid or the ground shows whether a layer is an extreme. With "monotone" these layers keep the slope of a smooth profile and lose it where the profile turns or is flat. In a
  smooth overturning flow, with a tracer that decays upwards, the error of the lowest layer after a day is then nearly that without a limiter: 0.021 against 0.020 on 10 levels, 0.007 on 20
  ([script](superpowers/specs/evidence/2026-12-26-tracers/sphere_ends.py)). The price is paid at sharp edges: next to the lid and the ground a random pattern of 0 and 1 left its range by up to 0.13.
- **Tags that must add up:** a tag and the rest do so with "monotone", but three or more tags need `tracers=UNLIMITED`, because a limiter treats each tracer by itself. So does the cut of `positive=True`: with it a tag and the rest were off by up
  to 0.07 in the same test.
- **Compiling** one step under JAX took 38 s without tracers, 67 s with one and 73 s with 50, on a busy laptop.

## Two polar filters

Near the poles the cells are narrow, and two things cross them quickly: gravity waves, and wind that blows over the pole. `SphereConfig(polar_filter=...)` says what the filter smooths along the rows poleward of `lat_cut`.

- **"winds"**, the default, smooths the winds that carry the mass and the pressure force. That slows the waves. But a broad wind over a pole is smooth already and passes, so it still carries every lump of mass, entropy or water across the narrow cells.
- **"fluxes"** smooths what is carried. This can be formalised as, with S the filter and c = 1, σ, a water or a tracer per mass,

        flux of c = S(m u⃗ · face value of S(c)),        d(m A, m v)/dt = S(all that accelerates the winds)

  To put it another way, a lump that is narrower than a cell at `lat_cut` hardly moves along the row, whatever carries it. A uniform c stays uniform, because then the flux is c times that of the mass.

```python
fast = {name: [] for name in ("winds", "fluxes")}
for name in fast:
    for rows in (48, 96):
        config, planet, column, state = cases.held_suarez(rows, 4, polar_filter=name)
        lat, lon = config.latitudes[:, None], config.longitudes[None]
        u = np.broadcast_to(-60 * np.sin(lat) * np.cos(lon), config.shape)          # 60 m/s over the poles
        v = np.broadcast_to(60 * np.sin(lon), (4, rows - 1, config.columns))
        windy = from_winds(state.mass, u, v, air(state, planet, column).T, (), config, planet, column)
        fast[name].append(max_stable_dt(windy, config, planet, column, safety=1.))
assert fast["winds"][0] > 3 * fast["winds"][1]              # as the square of the spacing
assert 1.9 < fast["fluxes"][0] / fast["fluxes"][1] < 2.1    # as the spacing
assert fast["fluxes"][1] > 2.5 * fast["winds"][1]
```

**The longest step with 60 m/s over the poles**, from the fastest eigenvalue of the prototype, with vapour: 383 s with "winds" and 710 s with "fluxes" at 48 rows, 117 and 344 s at 96. Air at rest gains nothing.

**The budgets close as before.** A row keeps its sums under S, so mass, water and angular momentum do too. The work that S withholds from the winds goes back as heat, spread over the row by mass. Left in the cells beside, it would shorten the step again.

**What to know before choosing "fluxes":**

- **Tracers can leave their range in the filtered rows,** because S does not know the limiter. With 60 m/s over the poles on 48 rows and tracers between 0 and 1, a cap with a sharp edge went down to −0.085 and a smooth ring, 14° wide, to −0.04 when they
  crossed a pole; on 24 rows to −0.13 and −0.05, and it did not go on growing: in four days the largest ratio was 1.04. With "winds" they kept their range. `positive=True` keeps them at or above 0, and a tag and the rest still add up without it. Waters with `positive=True` never become negative.
- **The bound that keeps water positive is looser there.** Several cells' worth of air may pass a narrow cell in a step, so a bound for each cell would cut flows that are right. In the filtered rows it holds for the row, and a flow along the row mends the
  cells that would end below 0, at the expense of the others.
- **It costs more transforms:** three for each water and tracer in each stage.
- **Narrow features near the poles are smoothed as they move.** At climate resolution on Earth the storms do not notice: in 10 days of the moist wave at 96 rows the least pressure was 931.85 hPa with both. It has not been tried on polar vortices such as those of Mars or Titan.

The numbers are from the [prototype](https://github.com/CliMT/climt-fv/tree/design/hexagonal-sphere/docs/superpowers/specs/evidence/2026-12-27-which-grid), whose rates the library reproduces to 10⁻¹²; [`sphere_gate.md`](sphere_gate.md), section 3, has the reasons.

## How long a step may be

`max_stable_dt` gives 0.8 of the estimated limit, `safety=1.` the limit itself. The spacing, the speed of sound and the wind over the poles set it: for air at rest at 280 K it gives 744 s at 32 rows, 373 s at 64 and 133 s at 180. On a planet that turns so fast that 2Ω is more than the frequency of the shortest sound waves, its turning sets it. The thickness of the layers matters only where
air rushes through a thin one, because no more than the mass of the lighter layer beside may pass an interface in a step. In the wave and the cyclone at 32 rows this takes off less than 2 %. **A wind W over a pole alone allows only √3 a Δφ Δλ/(2W),** which falls as the
square of the spacing, unless `polar_filter="fluxes"`. So a climate run takes its step from the winds to come. `run` refuses a step beyond the estimate for its first state, also when a long run is restarted. For wind over a pole the estimate is cautious: the prototype's climate at 64 rows stayed stable at 306 s where it fell to 236 s. For air at rest it is not: at 1.2 times the limit the run blows up.

## Scores

From `tests/test_dycore_sphere_gates.py`, on 26 levels unless stated. "†" marks bars set from runs of the prototype or, for the rain, of the library, so they only guard against getting worse. "Prototype" means that the numbers are those of the
[prototype's runs](superpowers/specs/evidence/2026-12-25-hydrostatic-sphere/), whose rates the library reproduces to 10⁻¹², and that the library has not repeated the run.

| Case | Rows | Result | Bar | Run by |
|---|---|---|---|---|
| Balanced jets, 5 days: rms error of surface pressure | 32 | 0.30 hPa | 0.5 (Jablonowski and Williamson 2006) | library |
| Air at rest over a mountain of 2000 m, 2 days: largest wind | 32 | 0.46 m/s | 0.6 † | library |
| Baroclinic wave: rms of surface pressure against a spectral core, days 7 and 9 | 32 | 0.83, 3.00 hPa | | library |
| the same | 48 | 0.63, 2.55 | falls | prototype |
| the same | 64 | 0.46, 1.94 | 0.55, 2.2 † | library |
| the same | 180 | 0.11, 0.48 | 0.11, 0.53 (CAM-FV at 1°, from its own references) | library |
| the same, energy over 10 days | 64, 180 | −5×10⁻⁷, −8×10⁻⁸ W/m² | 0.01 | library |
| Held and Suarez, 20 levels, mean of days 120 to 240: jets, against the core's 46° S and 43° N | 64 | 44° S, 44° N | 3° | library |
| the same, rms of the zonal-mean wind by mass | 64 | 2.0 m/s | 3 † | library |
| Cyclone with simple physics, 2 days: lowest vapour | 64 | 10⁻⁸ g/kg | ≥ 0 | library |
| the same, 10 days: lowest pressure on days 4 to 10, every 6 hours | 360 | 966 to 981 hPa | 950 to 990 in the published 50 km models | library |
| the same: strongest ring-mean wind at 1 km, daily | 360 | 39 to 48 m/s | 25 to 55 in the same models | library |
| Rain that takes mass, 10 levels, 2 days, vapour 1 % of the mass: energy not accounted for | 32 | −1.0×10⁻⁴ W/m² | 2×10⁻⁴ † | library |
| the same, 30 hPa of dry air and vapour up to 21 % | 32 | −4×10⁻⁵ W/m² | 8×10⁻⁵ † | library |

The core is climt's spectral GFS core, one run each and not shown to be converged. The wave is late and too weak at 32 to 64 rows, and both errors shrink as the grid gets finer: on day 9 it is about 5° of longitude behind the core at 64 rows and 1° at 180, where the lowest pressure is 941.7 hPa against the core's 942.5 on the same grid.
The run at 180 rows is not among the tests ([script and output](superpowers/specs/evidence/2026-12-27-waiting-simulations/)). Its bar was read off a figure to about 15 %, so the 0.106 hPa of day 7 is level with CAM-FV and not better. CAM-FV's references differ among themselves by 0.12 and 0.41 hPa, as much as is left here. The cyclone at 64 rows tests the code and not the storm, because the vortex is as wide as a cell. The run at 360 rows, not among the tests either, gives a storm like those of the published models ([Willson et al. 2024](https://gmd.copernicus.org/articles/17/2493/2024/); section 6.3 of the [design](superpowers/specs/2026-12-25-hydrostatic-sphere-design.md)).
The climate gate takes hours and runs only with `CLIMT_FV_LONG_RUNS=1`. The southern jet passes it narrowly: it is 2.8° from the core's, which is one row. The run was made in pieces of 10 days, because storms over a pole shorten the longest step: from day 60 on it was what `max_stable_dt` gives at the start of each piece, 195 to 282 s.

## Limits

- **32 rows are too coarse for a climate.** The storms are too weak there, and the jets stay at 31° instead of 44°.
- **Over a mountain the levels set the error, not the rows.** The false push on air at rest is 7×10⁻⁵ m/s² on 26 levels for 32 rows and for 128. On 52 levels it is 2×10⁻⁵ at 32 rows.
- **The cyclone at 0.5° is not converged:** in published models it deepens by about 30 hPa from 50 to 25 km.
- Steps are explicit, so fine grids are slow. There is no vertical wind w, and the planet turns about the axis of the grid.
- Rows have equal width, and columns are even in number, because beyond a pole a row goes on half way around the globe. **Flow over a pole is less accurate:** transport there is of order 1.5, not 2. In balanced jets that blow over the
  poles the false accelerations fall by 1.8 to 2.4 when the spacing is halved from 32 to 64 rows, and by 4 in jets that do not.
