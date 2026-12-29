# Radiative-convective equilibrium: the case of Pauluis and Held

Radiation cools the air, the ground warms and moistens it, and convection carries the heat up. After some weeks the two balance. Pauluis and Held
(2002, *J. Atmos. Sci.* 59, 125–139) asked where the entropy that convection must produce comes from. Their answer: in dry air it is friction, as in
a heat engine. In moist air it is mostly water, which evaporates into dry air and mixes with it, so little is left to drive winds.

`climt_fv.benard.cases.pauluis_held` is that case for [the compressible box](benard_hierarchy.md#7-the-compressible-box). We ran it dry for 40 days
and moist for 60, each with and without hydrostatic balance. Three results:

1. **The box repeats their main finding.** Moistening makes 66 % of the entropy in moist air (60 % in theirs). In dry air friction makes 73 %.
2. **A two-dimensional moist run needs its mean wind held.** Left free, the wind runs away to 20 m/s and the air never gets into balance.
3. **Hydrostatic balance hardly matters at this spacing of 2 km**, neither for the heat fluxes nor for the total entropy production.

Each run was made once. The numbers belong to this grid and to two dimensions.

## The set-up

| | here | Pauluis and Held |
|---|---|---|
| slice | 256 km wide, 18 km deep | 640 km wide, 32 km deep |
| cells | 128 columns, 2 km apart; 40 layers | 320 columns, 2 km apart; 78 layers |
| ground | held at 298.15 K; transfer velocity 0.01 m/s | held at 298 K; Monin–Obukhov drag |
| cooling | towards 200 K over 40 days | the same |
| water | vapour and rain, both with weight; rain falls and evaporates | vapour, cloud, rain and snow |
| friction in the air | none but that of the scheme, `upwind3` | a closure for the eddies below the grid |
| mean wind | free, or held (`imposed_wind=True`) | held: 0.001 s⁻¹ times the height up to 5 km, 5 m/s above |
| waves near the top | not damped | damped in the top 10 km |
| heat of friction | given back to the air | left out, so their air loses 4.8 (dry) and 1.7 W/m² (moist) |

What takes the place of their closure is the face scheme. It takes kinetic energy out of the flow, and the box gives it back as heat, the *returned
heat*. It also mixes vapour, and the box counts the entropy that this makes.

All tables are in W/m². Entropy productions are multiplied by a temperature, as in the paper: 298.15 K for dry air, 281.3 K for moist air.

## Moist air: the mean wind decides whether there is a balance

With the wind left free, ground and radiation balance to within 6 W/m² from day 15 to day 40. Then the ground falls short by about 11 W/m², and the
air goes on cooling. The energy budget closes to 0.004 W/m², so this is real cooling and not a leak. Ground minus radiation, hydrostatic runs, means of 5 days:

| days | 20–25 | 25–30 | 30–35 | 35–40 | 40–45 | 45–50 | 50–55 | 55–60 |
|---|---|---|---|---|---|---|---|---|
| wind free | 1.6 | −6.0 | 5.5 | 2.6 | −10.8 | −15.4 | −6.9 | −10.8 |
| wind held | −3.6 | −1.9 | −0.7 | −5.7 | −0.7 | −0.9 | −0.5 | −0.7 |

By day 60 the free run has made itself a strong mean wind, although nothing pushes the air:

| height (km) | 0.2 | 1.6 | 2.9 | 4.3 | 5.6 | 7.0 | 8.3 | 10.9 | 17.5 |
|---|---|---|---|---|---|---|---|---|---|
| mean wind (m/s) | 0 | −18 | −24 | −16 | −5 | 4 | 11 | 16 | 22 |

Pauluis and Held hold the mean wind for this reason. In two dimensions, they write, it would otherwise oscillate as the wind of the tropical
stratosphere does, because gravity waves are absorbed aloft; they refer to Held et al. (1993). With `imposed_wind=True` the box pulls the mean wind of
each layer to their profile within an hour, by the same acceleration in all columns. That alone restores the balance, so in this set-up the runaway
wind was the cause. The missing damping layer at the top is not needed for the balance. The force does next to no work, −0.02 W/m².

Means of days 40 to 60, hydrostatic:

| | wind held | wind free | Pauluis and Held |
|---|---|---|---|
| sensible heat | 21.2 | 21.8 | 16.5 |
| latent heat | 137.9 | 123.1 | 143.3 |
| radiation | −159.9 | −155.9 | −157.4 |
| ground minus radiation | **−0.7** | **−11.0** | 2.4, of which their model lost 1.7 |
| production by moistening | 9.0 | 7.8 | 8.3 |
| production by falling rain | 2.9 | 2.2 | 3.7 |
| production by winds slowed down | 1.6 | 1.9 | 1.0 |
| production by diffusion of heat | not counted separately | not counted separately | 0.6 |
| production in all | 13.6 | 12.0 | 13.8 |

Moistening is evaporation at the ground and from rain, condensation, and the mixing of vapour by the scheme. "Winds slowed down" is the returned heat
and the friction of the ground; in the paper it is the dissipation of their closure. The total here also holds 0.1 from the ground warming the air.

- With the wind held, sensible and latent heat add up to 159.2, against 159.8 in the paper. The split differs by about 5 W/m² each way.
  We did not look into why; the drag at the ground is one difference.
- **Not explained:** how the shear lowers the evaporation. The transfer velocity is fixed, so the wind at the ground does not enter directly. The lowest
  air must hold more vapour. Why it does was not looked at.

## Dry air

The dry runs keep their wind free. It stays below 3 m/s, so there is no runaway. Means of days 20 to 40, hydrostatic:

| | here | Pauluis and Held |
|---|---|---|
| sensible heat | 108.5 | 111.7 |
| radiation | −111.4 | −106.9, and −4.8 lost by their model |
| production by winds slowed down | 9.3 | 8.0, of which 3.2 drawn from the mean wind they hold |
| production by the ground warming the air | 3.5 | – |
| production by diffusion of heat | not counted separately | 3.0 |
| production in all | 12.8 | not given as one number |

The air still loses 1.9 W/m² over days 35 to 40, and the gap is closing slowly. The productions do not match one to one: their flow draws on a mean
wind, and their closure diffuses heat where here the scheme does both jobs.

## What hydrostatic balance changes

The hydrostatic model leaves out the vertical acceleration of the air. It should fail where updraughts are about as narrow as they are deep. At 2 km
these are not resolved, and the two models agree.

**Moist, wind held, days 20 to 60.** The last column is the standard error of the difference, from eight 5-day means per run:

| | not hydrostatic | hydrostatic | difference | ± |
|---|---|---|---|---|
| sensible heat | 20.9 | 21.1 | −0.2 | 0.2 |
| latent heat | 137.6 | 137.3 | 0.3 | 0.7 |
| radiation | −160.3 | −160.2 | 0.0 | 0.2 |
| ground minus radiation | −1.7 | −1.8 | 0.1 | 0.8 |
| production by moistening | 8.86 | 8.94 | −0.09 | 0.07 |
| – condensation alone | 0.20 | 0.24 | **−0.04** | 0.01 |
| production by falling rain | 2.76 | 2.88 | −0.12 | 0.08 |
| returned heat | 1.60 | 1.49 | **0.11** | 0.03 |
| production in all | 13.4 | 13.5 | −0.1 | 0.2 |

**Dry, days 20 to 40.** Both runs drift in the same way, so the error is that of the difference between matching 5-day means (four pairs):

| | not hydrostatic | hydrostatic | difference | ± |
|---|---|---|---|---|
| sensible heat | 108.4 | 108.5 | −0.16 | 0.06 |
| radiation | −111.3 | −111.4 | 0.08 | 0.01 |
| returned heat | 8.87 | 9.05 | **−0.19** | 0.04 |
| friction of the ground | 0.39 | 0.26 | **0.13** | 0.03 |
| those two together | 9.26 | 9.31 | −0.05 | 0.03 |
| production in all | 12.70 | 12.77 | −0.06 | 0.03 |

- **Heat fluxes and total production** differ by less than 1 %. In moist air no difference stands out from the noise.
- **Some small terms do differ,** those in bold. In dry air friction moves from the scheme to the ground, and the sum hardly changes. The largest
  horizontal wind is also 10 % higher, 14.1 against 12.8 m/s.
- **These small differences cannot be put down to hydrostatic balance alone.** The runs without it also take acoustic sub-steps.

## How to run it

The first quarter of an hour of the moist case with the wind held, in a narrow box, with the budgets of energy and entropy:

```python
from climt_fv.benard import box, cases

config, params, column, start = cases.pauluis_held("full", columns=16, imposed_wind=True)
dt = box.max_stable_dt(start, config, params, column)
end = box.run(start, config, params, column, dt, 200).state
gap = box.budget(start, end, config, params, column, 200 * dt)
assert abs(gap["energy"]) < .02 and abs(281.3 * gap["entropy"]) < .006       # W/m2
```

The runs of this page:

```bash
PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py full --days 60 \
    --water-limiter monotone --imposed-wind --out debug_data/benard/equilibrium/full-hydrostatic-imposed-wind
PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py full --days 60 --non-hydrostatic --n-acoustic 4 \
    --water-limiter monotone --imposed-wind --out debug_data/benard/equilibrium/full-imposed-wind
PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py dry --days 40 \
    --out debug_data/benard/equilibrium/dry-hydrostatic
PYTHONPATH=$PWD python scripts/experiments/benard_equilibrium.py dry --days 40 --non-hydrostatic --n-acoustic 4 \
    --out debug_data/benard/equilibrium/dry
```

The same command goes on from where a run stopped. `--table 40-60` prints the means of those days. The runs with the wind free leave out `--imposed-wind`.

| run | step (s) | computing time |
|---|---|---|
| moist, wind held, hydrostatic | 3.3 | 43 min |
| moist, wind held, not hydrostatic | 3.3 | 87 min |
| dry, hydrostatic | 3.3 | 23 min |
| dry, not hydrostatic | 9.0 | 17 min |

These are times on the performance cores of a laptop. The free moist run without hydrostatic balance took 11 h on the efficiency cores, beside other work.

- **Moist runs need `--water-limiter monotone`.** Without it rain was negative in 68 % of the cells after one day, and the entropy budget then rests on
  an arbitrary floor.
- **Sub-steps pay in dry air, not in moist air.** They free the step from sound. In moist air condensation, which takes 20 s, then holds it at 3.5 s or
  less, where sound would allow about 11 s.

**The budgets close.** In every block of 6 hours of every run, energy closes to 0.02 W/m², entropy times temperature to 0.006 W/m², and mass to rounding.
No run had to restart with a shorter step.

## What is not shown

- **Finer grids.** With cells of a few hundred metres updraughts are resolved, and there hydrostatic balance may matter.
- **The strength of updraughts.** The hydrostatic run does not record w. Without hydrostatic balance the largest w is 6 m/s on average and 15 m/s at
  most in moist air, 11 and 15 m/s in dry air (snapshots every hour, after day 20).
- **Three dimensions,** where the mean wind may behave differently.
- **Chance.** Each run was made once. The standard errors measure the noise within a run and not the spread between runs.
- **Whether sub-steps change the means.** No long run was made without them.
- **Whether the free wind oscillates or only grows.** The moist runs with the free wind saved it only at the end.

The lines of all six runs and the script that makes the tables are in
[the evidence folder](superpowers/specs/evidence/2026-12-29-pauluis-held/README.md); the runs were discussed in
[issue 63](https://github.com/CliMT/climt-fv/issues/63).
