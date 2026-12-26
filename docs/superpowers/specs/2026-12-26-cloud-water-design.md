# Cloud water that stays in the air: design

Status: written on 26 December 2026 for Joy's approval; reviewed by the two other sessions, whose findings are in it. The condensation step exists as a prototype; nothing is built in the
library. Issue 67.

## Why

The compressible Bénard box is to give training data for convection schemes. What such a scheme has to learn is how a cloud
mixes with the dry air around it: the cloud's water evaporates there, and the mixture cools and may sink. The box cannot
show this, because everything that condenses is rain at once. It needs water that stays with the air it condensed in.

**Goals.** Cloud that moves with the air and is always in balance with its vapour; rain that forms from it. Budgets of mass,
energy and entropy as closed as now. NumPy and JAX.

**Not goals.** Ice (issue 68). Numbers of droplets. A model of the mixing below the grid. More waters on the sphere's cases,
though its equations will accept them.

**What the data will not teach.** How much cloud there must be before rain forms is a number that we set. A scheme trained
on this box learns mixing and evaporation, not that number, which climt's Emanuel scheme also has.

## Approaches

- **A. Cloud and rain as two waters (chosen by Joy).** Cloud moves with the air, rain falls. The dycore must accept a third
  water.
- **B. One condensate, split by a formula.** No change to the dycore, but small amounts count as cloud wherever they are, so
  thinned-out cloud and light rain are the same thing. That is where the mixing happens.
- **C. Droplet numbers too.** The onset of rain would follow from droplet growth. More fields and more uncertain constants.
- **D. Vapour and cloud as one water, split inside the thermodynamics.** No condensation step and no error from moving them
  apart. But pressure would need an iteration everywhere in the dycore, and the speed of sound jumps at saturation.

## Condensation: straight to saturation, after each step

Today vapour above saturation condenses over a time tau = 20 s. The lag is not small. A warm bubble of 2 K, 200 m cells,
8 minutes (`in_box.py bubble`):

| | largest updraft | humidity inside cloud | cloud | its top |
| --- | --- | --- | --- | --- |
| tau = 20 s (today) | 35.1 m/s | 51 to 122 % | 4.10 kg/m² | 6760 m |
| tau = 5 s | 37.5 m/s | 61 to 106 % | 4.42 kg/m² | 6960 m |
| straight to saturation | 38.0 m/s | 100 % | 4.51 kg/m² | 7160 m |
| the same, half the step | 38.2 m/s | 100 % | 4.52 kg/m² | 7160 m |

A shorter tau is no way out: with tau = 1 s and steps of 0.77 s the run blew up, probably because condensing warms the air, which can then
hold more, so the excess goes 1 + G times faster than tau says, G = (L/c) dq_s/dT, and
steps must stay below about tau/(1 + G).

So the box no longer holds condensation over a step. After the step each layer condenses an amount x, or evaporates cloud,
until

    vapour pressure (vapour − x, T(x)) = saturation pressure (T(x))      or the cloud is gone.

- **What stays.** Mass, total water, wind. Without hydrostatic balance the heights too, so each layer keeps its volume and its
  *internal energy*. With it the pressure, so each layer keeps its *enthalpy*, and the heights are balanced again.
- **T(x) needs no iteration.** Liquid has the enthalpy cp_cond T − L₀, L₀ the latent heat continued to 0 K. So
  T(x) = (C T + L₀ x)/(C + ΔC x), C the layer's heat capacity and ΔC its change per kg condensed.
- **x needs seven Newton steps.** The difference D(x) of the two pressures falls with x and is concave. So the first step lands beyond
  the solution, and the others come down to it without passing it again. Largest error over random layers like the box's: 3×10⁻³ g/kg
  after 3 steps, 7×10⁻⁷ after 4, round-off after 5. Far outside that range, with 30 g/kg of cloud in dry air at 50 hPa, 5 steps leave
  10⁻⁴ g/kg and 7 leave round-off. The library takes 7.
- **Why D is concave.** At fixed volume the vapour pressure is concave in x, since T rises while the vapour falls. T itself is concave
  too, which works against the convexity of the saturation pressure e_s, but weakly. With c the vapour's heat capacity at fixed volume,
  e_s(T(x)) is convex if (e_s″/e_s′)(L₀ − (cp_cond − c) T) > 2 (cp_cond − c), and from 150 to 340 K the left side is at least 15 times
  the right. At fixed pressure c is that at fixed pressure and the margin 20; one more term works against it there, by estimate 40
  times smaller. D falls as long as the air does not boil and, at fixed
  volume, is not supersaturated about 18 times, also an estimate.
- **It makes entropy, never destroys it.** In those layers −4×10⁻¹³ to 7 J/kg/K, energy to 3×10⁻¹⁰ J/kg. This needs the
  saturation pressure that belongs to the dycore's latent heat, which the box has.
- **Cloud below zero counts as none.** It cannot evaporate, and it does not condense vapour either.
- **It does not feed sound.** In saturated air at rest with 1 g/kg of cloud, noise of 0.8 mm/s in w fell to 0.3 to 0.4 mm/s in
  400 steps, as in clear air, with and without acoustic sub-steps. Without noise nothing moves (10⁻⁹ mm/s).

## Rain

Rain keeps what it has: fall speed and evaporation from single drops. Two rates turn cloud into rain:

    cloud drops merging:            k₁ (q_cloud − q₀)₊                 k₁ = 10⁻³ s⁻¹,  q₀ = 1 g/kg
    falling rain sweeps cloud up:   3.48 ρ^−0.38 r^0.94 q_cloud        r the rain and ρ the air, kg/m³; in s⁻¹

The first is Kessler's (1969) with the numbers of the Kessler routine of DCMIP 2016, which cites equations 2.13a, b of Klemp and
Wilhelmson (1978); the paper is still to be read before they are coded. The second follows from the box's own drops (`sweep.py`):
the fit of the fall speed fixes how fast a drop of each size falls, and each drop takes all the cloud on its way. It agrees with
Klemp and Wilhelmson's 2.2 q_rain^0.875 within 8 % at 1 g/kg near the ground, and is 20 to 40 % slower at 0.5 kg/m³.

q₀, k₁ and the share of cloud that a drop catches (1) are parameters. Both rates are held over a step and together take no more than
cloud/dt. This alone does not keep cloud above zero, because the wind takes cloud from the same cell. Measured with both rates on under
10 g/kg of rain (`sinks.py`), the lowest cloud was −2.3×10⁻⁸ g/kg, against −2.1×10⁻⁸ without them. Cloud and rain are the same
liquid at the same temperature, so turning one into the other changes neither energy nor entropy.

Rain evaporates only where the air is below saturation, so not inside cloud. What it brings to a layer is part of that layer
before the condensation step.

## One step of the box

0. Once, at the start of a run: vapour and cloud of the initial state come to saturation, as in 3.
1. Rates at the start: radiation, surface, cloud to rain, rain that falls and evaporates.
2. The dycore's step with these rates held, three waters and the tracers.
3. Condensation or evaporation of cloud, straight to saturation.

The state after a step, and the one a run starts from, is saturated wherever it has cloud. The bound "tau" on the step stays: rain
still evaporates at up to rain/tau, held over the step.

**Budgets.** Step 3 exchanges nothing with the outside. Its entropy is the difference of `entropy.total` across it and is
booked as "condensation"; it must not be negative. The page says that this entry is a
difference over the step, while the others are rates at its start.

The condensation step itself keeps energy, to below 10⁻⁷ W/m². What the budget misses is the error of the dycore's step, as now. In
a coarser bubble of 400 m and 6 minutes (`energy.py`) the air gains 0.39 W/m² with 4 acoustic sub-steps and steps of 1.5 s, 0.17
with half of that, and −0.001 with explicit sound and steps of 0.19 s. With condensation held over 20 s it gains as much there, 0.43.
In the bubble of the table above it does not: straight to saturation gains 1.06 W/m² (0.51 with half the step), held condensation loses
0.12. So the flow that this condensation makes can cost the dycore's step more. The gain halves with the length of a sub-step and comes
late, with the strong updraft. Its cause is open; the session that owns the sub-steps files it as an issue. Until it is understood, runs
for training data watch the energy budget at their own spacing and step.

## What a user sees

`BoxConfig(kind="cloudy")`, beside "dry", "dilute" and "full". Its waters are (vapour, cloud, rain). The other kinds keep their
results bit for bit. `BoxParams` gets `rain_from` (q₀), `rain_rate` (k₁) and `catch` (the share caught). `tau` stays for the
others and limits how fast rain evaporates.

## What changes in the code

| where | what |
| --- | --- |
| `dycore/thermo.py`, `energy.py`, `motion.py`, `acoustic.py` | a state may hold (vapour, *condensates); all condensates are the same liquid and enter p, T and the energy by their sum |
| `dycore/sources.py` | `condensation` and `falling` are told which condensate |
| `dycore/model.py`, `dycore/sphere.py` | the checks for at most two waters go |
| `benard/cloud.py` (new) | the condensation step, from the prototype |
| `benard/{physics,box,entropy,cases}.py` | the new kind |

**The danger is silence.** Three things would go wrong without an error, so they come first, before the new kind exists:

1. *Kinds by name.* The box asks `kind == "full"` where it means "water has weight" or "rain falls": in the slab's energy, the entropy
   exchange of rain and evaporation, the bound on the step, the mass budget and the initial state. A "cloudy" box would take the wrong
   branch in each. One property per question replaces the name.
2. *Waters by number.* The box reads rain as `water[1]`, for its fall, its evaporation and the bound on the step. With (vapour, cloud,
   rain) cloud would fall and rain hang in the air. The box finds each water by its name in the kind's list, everywhere, and
   `entropy.total` no longer takes one water to mean dilute air.
3. *Loops that pair waters with slopes* would drop a third water: in `thermo.pressure_slopes`, `energy.total_energy` and `slopes`,
   `motion` (three), `acoustic` (one), `entropy` (two) and `dycore/sphere.py` (three). The functions that give the slopes always return
   two, also for dry air, so `strict` alone would refuse dry air: first cut to the number of waters, then pair strictly.

Then slopes repeat for each condensate, and only then the checks for at most two waters go.

## Tests

| what | bar |
| --- | --- |
| Condensate split in any way between two waters, no limiter: the run of one condensate | round-off |
| Every kind that exists now | bit for bit |
| Dry air and vapour alone still run; three waters are refused until the last step | |
| A layer after condensation: saturated or without cloud; energy kept; entropy not destroyed | 10⁻¹², 10⁻¹² relative, −10⁻¹² J/kg/K |
| Cloud without rain: no fall speed, no rain at the ground, no bound on the step from it. Rain without cloud: as in "full" | exact |
| Cloud turning into rain makes no entropy and no energy | round-off |
| Budgets of mass, water and entropy of a cloudy box | as for "full" now |
| Its energy budget with explicit sound | as for "full" now; with sub-steps it halves with the step |
| Saturated air at rest with noise, 0 and 4 sub-steps | noise does not grow |
| Half the step in the bubble | updraft within 1 % |
| NumPy and JAX; gradient against a difference, and finite without water | 10⁻¹²; 10⁻⁶ |
| Gate: the moist bubble of Bryan and Fritsch (2002), without rain | their published extremes; the numbers and the bar are taken from the paper before the code is run |
| Negative control: a saturation pressure of another latent heat | destroys entropy |

## Before any training data: does the grid do the mixing?

The box has no model of mixing below the grid. The faces of the scheme mix, and cloud evaporates in the whole cell that it
enters. So how fast clouds thin out may say more about the grid than about air. The design's last part is an experiment and not a
feature (with issue 64): the same bubble and the same field of clouds at 400, 200 and 100 m, with two schemes, and with a tracer that
marks cloudy air. If the mixing changes by more from one spacing to the next than it does between dry and moist surroundings, the
data would teach the grid. The first prototype of the box showed such a dependence even in dry air, but its numbers are in doubt.
These runs take hours, so they wait for Joy's word and a free machine.

## Order

After pull request 116 (the box) and after tracers in the box, since both touch the same files.

1. The dycore accepts several condensates. Reviewed by the session that owns the box's dycore.
2. The condensation step and `kind="cloudy"`, from the prototype.
3. The gate, the docs page, the mixing experiment.

## Decided here, open to correction

- The name "cloudy", and a new kind instead of changing "full", so that the published table of the box stays reproducible.
- q₀ = 1 g/kg, that of Klemp and Wilhelmson and close to the 1.1 g/kg of climt's Emanuel scheme.
- Condensation once per step and not in each of its three stages: halving the step changes the updraft by 0.6 %.
- No bound that keeps cloud exactly above zero. With the "monotone" limiter the lowest in any run was −1.4×10⁻⁵ g/kg. A bound with sub-steps
  is issue 45.
- Liquid water at any temperature, also far below freezing.

## Limits of what was measured

One bubble in a slice, without rain; the table is at one spacing. The table shows the size of the lag, not that 38 m/s
is right. The prototype and its output are in `evidence/2026-12-26-cloud-water/`; `cloud.py` is meant to move into the library.
