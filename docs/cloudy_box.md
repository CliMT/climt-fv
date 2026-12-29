# Clouds and rain in the compressible box

The box of [`climt_fv.benard`](benard_hierarchy.md) with `kind="cloudy"` (experimental) holds three waters: **vapour**, **cloud**, which moves with the air
it formed in, and **rain**, which falls. It is made to produce training data for convection schemes. What such a scheme has to learn is how a cloud mixes with the
dry air around it: the cloud's water evaporates there, and the mixture cools and may sink. With `kind="full"` everything that condenses is rain at once, so that
box cannot show it.

**The idea.** Cloud physics is not part of climt-fv. You hand the box two functions that say *how much* water changes and *how fast* rain falls. They never say what
this does to the air. The box finds the new temperature itself, from one requirement: the layer keeps its energy. So the budgets of mass, water, momentum and energy
close for any cloud physics, also for a wrong one. What wrong physics can spoil is the rain.

## The two functions

```python
from climt_fv.benard import box, cases, earth_rain
from climt_fv.benard.physics import Cloud, saturation_pressure
from climt_fv.dycore import namespace, thermo


def condense(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params):
    """Vapour (kg/m2) that must condense for saturation; below 0 the cloud that evaporates. By halving an interval."""
    xp = namespace(mass, vapour, cloud, rain, T, p, depth)
    water = vapour, cloud, rain
    low, high = -xp.maximum(cloud, 0.), xp.maximum(vapour, 0.)
    for _ in range(50):
        x = .5 * (low + high)
        warm = thermo.temperature_after(x, mass, water, T, hydrostatic, params.planet)
        left = (vapour - x, cloud + x, rain)
        gas = thermo.mixture(mass, left, params.planet)[0]
        pressure = p if hydrostatic else gas * mass * warm / depth
        vapours = left[0] / mass * params.planet.r_vap / gas * pressure
        above = vapours > saturation_pressure(warm, "cloudy", params)
        low, high = xp.where(above, x, low), xp.where(above, high, x)
    return .5 * (low + high)


def rates(vapour, cloud, rain, T, p, density, params):
    """(cloud that turns into rain, rain that evaporates, both kg/m3/s, fall speed of the rain, m/s)"""
    xp = namespace(vapour, cloud, rain, T, p, density)
    merging, threshold = params.cloud                                       # 1/s, and kg of cloud per kg of air
    r_vap, e_s = params.planet.r_vap, saturation_pressure(T, "cloudy", params)
    dry = xp.clip(1 - vapour * r_vap * T / e_s, 0., 1.)                     # 1 less the relative humidity
    evaporating = dry * earth_rain.evaporation_rate(rain, density, T, p, e_s, r_vap)
    return merging * xp.maximum(cloud - threshold * density, 0.), evaporating, earth_rain.fall_speed(rain, density)
```

| | gets | returns |
| --- | --- | --- |
| `condense` | masses per layer in kg/m², T, p, the layers' depth in m | vapour that condenses, kg/m²; below 0 cloud that evaporates |
| `rates` | contents and density of the air in kg/m³, T, p | cloud to rain and rain to vapour in kg/m³/s, fall speed in m/s |

Both also get the box's `BoxParams`. Take the planet and `e_ref` from there, not from a copy of your own: a copy stays behind, without an error, when you change the box's.
Parameters that the box does not have go into its field `cloud`. Under JAX they are compiled, so write them over `namespace(...)` as above. This `condense` is short, not fast.
climt is to provide both, for water and for other condensibles ([climt issue 257](https://github.com/CliMT/climt/issues/257)).

## A run

```python
import numpy as np

given = dict(cells=(12, 1, 16), width=8e3, depth=6e3, humidity=1., noise=1., limiter=(None, "monotone"))
config, params, column, start = cases.compressible_box("cloudy", cloud=Cloud(condense, rates), cloud_params=(1e-3, 1e-3), **given)
steps = int(np.ceil(300. / box.max_stable_dt(start, config, params, column)))
end = box.run(start, config, params, column, 300. / steps, steps).state     # five minutes
gaps = box.budget(start, end, config, params, column, 300.)

vapour, cloud, rain = (water.sum(axis=0).mean() for water in end.air.water)
print(f"vapour {vapour:.1f}, cloud {cloud:.2f}, rain in the air {rain:.3f}, on the ground {end.ledger.rain:.4f} kg/m2")
print(f"the energy budget misses {gaps['energy']:.3f} W/m2")
assert cloud > 0 and abs(gaps["mass"]) < 1e-9 and abs(gaps["water"]) < 1e-9
```

## What happens in a step

1. The rates are taken at the start of the step, and with them what rain brings to each layer that it leaves and enters: mass, momentum, enthalpy and height energy.
2. The dycore moves the air with its three waters for one step.
3. Vapour and cloud come to saturation at once: vapour condenses, or cloud evaporates, until the air is saturated or the cloud is gone.

So wherever there is cloud the air is exactly saturated, after every step and at the start of a run, and no condensation time `tau` limits the step. Rain falls at most one
layer in a step and evaporates bit by bit on its way. These processes give no more than there is: at most all the cloud turns into rain, and evaporation and fall together
take at most all the rain of a layer, both cut in the same proportion.

**Use a limiter for the water,** `limiter=(None, "monotone")` of the case or `water=BOUNDED` of the dycore's configuration, for training data. The motion of step 2 can bring cloud and rain below zero without one: in ten minutes of a case with
16 × 24 cells to −0.83 g/kg of cloud, where the most was 3.1, and −0.24 g/kg of rain. With it the lowest cloud was −6×10⁻⁹ g/kg and no rain was below zero.

**Without hydrostatic balance** a layer keeps its volume and its internal energy when water condenses in it; **with it** its pressure and its enthalpy.

**The entropy budget.** "cloud to rain" makes no entropy, since both are the same liquid at the same temperature. "condensation" is the difference of the entropy of the air across step 3,
where the other entries are rates at the start of the step. It is never negative if `condense` stops at saturation and the saturation pressure belongs to the latent heat of the `Planet`, which is linear in temperature
(`benard.physics.saturation_pressure` does). If yours is negative, look there first: an empirical fit of the saturation pressure has a slightly different latent heat.

## A published case

`cases.moist_bubble` is the benchmark of Bryan and Fritsch (2002, *Mon. Wea. Rev.* 130, 2917–2928): a buoyant bubble rises through cloud in a neutral atmosphere, without rain.
In their paper, models that leave out terms of the energy or of the pressure have a bubble whose top is 0.8 to 2.6 km lower.

After 1000 s at their spacing of 100 m, with `upwind5`, 4 acoustic sub-steps and steps of 0.50 s:

| | published | this box | allowed, fixed before the first run |
| --- | --- | --- | --- |
| largest w, m/s | 15.71 | 15.86 | 5 % |
| least w, m/s | −9.93 | −10.01 | 10 % |
| largest θe − 320 K, K | 4.10 | 4.10 | 10 % |
| least θe − 320 K, K | −0.31 | −0.26 | above −0.6 |
| height of the 0.5 K contour, km | about 8.4 | 8.46 | 0.2 km |

Mass and water are kept to round-off, and the energy budget misses 0.03 W/m². The published numbers are those in figure 2 of the authors' conference paper on the same runs
([paper 7B.5](https://ams.confex.com/ams/pdfpapers/46889.pdf)); the height is read off the figure. Two things differ from their run: the lid here is a pressure and not a wall,
and the saturation pressure belongs to the constants of the `Planet` instead of being Bolton's fit.

The case tests condensation, evaporation of cloud and the weight of water. It has no rain. The test is `tests/test_benard_cloudy_gates.py`, 9 minutes on two efficiency cores of a busy laptop.

## What the data will not teach

- **How much cloud there must be before rain forms** is a number that the cloud physics sets, here 1 g/kg. A scheme trained on this box learns mixing and evaporation, not that number.
- **How fast clouds thin out below the grid.** The box has no model of it: cloud that enters a cell evaporates in the whole cell. Before a run is used for training, the same cloud
  at two or three spacings must show that the mixing does not follow the grid.
- **Ice** ([issue 68](https://github.com/CliMT/climt-fv/issues/68)): water stays liquid at any temperature.
- **With acoustic sub-steps the box loses a little energy:** 0.14 W/m² after 10 minutes in a slice of 400 m cells whose updraft reached 38 m/s ([why](dycore_box.md#what-is-not-conserved)). It gained 3.1 W/m² there until the order inside the sub-step was changed
  ([issue 125](https://github.com/CliMT/climt-fv/issues/125)). Watch `box.budget` at the spacing and step you use.
