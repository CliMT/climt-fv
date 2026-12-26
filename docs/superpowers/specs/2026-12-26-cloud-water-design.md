# Cloud water that stays in the air: design

Status: approved by Joy on 26 December 2026, after two reviews by other sessions and after Joy asked why microphysics should lie in a
dycore library; hence the split below. Plan: `docs/superpowers/plans/2026-12-26-cloud-water.md`. Issue 67.

## Why

The compressible Bénard box is to give training data for convection schemes. What such a scheme has to learn is how a cloud
mixes with the dry air around it: the cloud's water evaporates there, and the mixture cools and may sink. The box cannot
show this, because everything that condenses is rain at once. It needs water that stays with the air it condensed in.

**Goals.** Cloud that moves with the air and is always in balance with its vapour; rain that forms from it. Budgets of mass,
energy and entropy as closed as now, whatever the cloud physics returns. Any condensible that climt knows. NumPy and JAX.

**Not goals.** Ice (issue 68). Numbers of droplets. A model of the mixing below the grid. More waters on the sphere's cases,
though its equations will accept them.

**What the data will not teach.** How much cloud there must be before rain forms is a number that we set. A scheme trained
on this box learns mixing and evaporation, not that number, which climt's Emanuel scheme also has.

## Who does what

    climt      how much condenses or evaporates; how fast cloud turns into rain, how fast rain falls and evaporates
    climt-fv   what that does to the air: weight, pressure, temperature, transport, falling from layer to layer, every budget

climt returns amounts and speeds and never a temperature. The dycore finds the new temperature from the energy that a layer must keep.
So the budgets of energy, mass, water and momentum close as well as now for any cloud physics, also a wrong one. climt has the condensibles, their
constants and their saturation curves already, and its other models can use the same rain.

climt-fv never imports climt. The box takes the cloud physics as an argument, two functions of arrays:

    condense(mass, vapour, cloud, rain, T, p, depth, hydrostatic, params)      -> kg/m2 that condense; below 0, cloud that evaporates
    rates(vapour, cloud, rain, T, p, density, params)                -> (cloud to rain, rain to vapour, kg/m3/s; fall speed, m/s)

`params` is the box's whole `BoxParams`, so that the planet and the saturation pressure exist once; a review found that a copy in the cloud
physics' own parameters stays behind without an error when the box's are changed. Its field `cloud` holds what the box does not have. climt
need not know these names: whoever builds the `Cloud` wraps climt's functions and hands them the constants from `params`.

This is a function argument, not a second kind of plug-in beside climt's components, which climt's rules forbid. climt keeps these
formulas in its core, and a component wraps the same ones for climt's column models when one needs them.

## Approaches

These are the ways to hold the water; where the code lies is settled above.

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

So a cloudy box does not hold condensation over a step. After the step each layer condenses an amount x, or evaporates cloud,
until

    vapour pressure (vapour − x, T(x)) = saturation pressure (T(x))      or the cloud is gone.

- **What stays.** Mass, total water, wind. Without hydrostatic balance the heights too, so each layer keeps its volume and its
  *internal energy*. With it the pressure, so each layer keeps its *enthalpy*, and the heights are balanced again.
- **T(x) needs no iteration,** and both packages use the same formula: climt to find x, the dycore to apply it. Liquid has the enthalpy cp_cond T − L₀, L₀ the latent heat continued to 0 K. So
  T(x) = (C T + L₀ x)/(C + ΔC x), C the layer's heat capacity and ΔC its change per kg condensed.
- **x needs seven Newton steps.** The difference D(x) of the two pressures falls with x and is concave. So the first step lands beyond
  the solution, and the others come down to it without passing it again. Largest error over random layers like the box's: 3×10⁻³ g/kg
  after 3 steps, 7×10⁻⁷ after 4, round-off after 5. Far outside that range, with 30 g/kg of cloud in dry air at 50 hPa, 5 steps leave
  10⁻⁴ g/kg and 7 leave round-off. climt takes 7.
- **Why D is concave.** At fixed volume the vapour pressure is concave in x, since T rises while the vapour falls. T itself is concave
  too, which works against the convexity of the saturation pressure e_s, but weakly. With c the vapour's heat capacity at fixed volume,
  e_s(T(x)) is convex if (e_s″/e_s′)(L₀ − (cp_cond − c) T) > 2 (cp_cond − c), and from 150 to 340 K the left side is at least 15 times
  the right. At fixed pressure c is that at fixed pressure and the margin 20; one more term works against it there, by estimate 40
  times smaller. D falls as long as the air does not boil and, at fixed
  volume, is not supersaturated about 18 times, also an estimate.
- **It makes entropy, never destroys it.** In those layers −4×10⁻¹³ to 7 J/kg/K, energy to 3×10⁻¹⁰ J/kg. This needs the
  saturation pressure that belongs to the dycore's latent heat, linear in T. climt has it for any condensible (Rankine-Kirchhoff). Its
  empirical fits for water have a slightly different latent heat, so the cloudy box takes the Rankine-Kirchhoff curve for water too.
- **Cloud below zero counts as none.** It cannot evaporate, and it does not condense vapour either.
- **It does not feed sound.** In saturated air at rest with 1 g/kg of cloud, noise of 0.8 mm/s in w fell to 0.3 to 0.4 mm/s in
  400 steps, as in clear air, with and without acoustic sub-steps. Without noise nothing moves (10⁻⁹ mm/s).

## Rain, for any condensible

Rain has a field of its own in every layer and falls at a finite speed. In each step, in each layer:

    rain that leaves through the bottom    = rain content x fall speed, into the layer below
    rain that evaporates                   = (1 - relative humidity) x a rate from the drops

What falls takes its mass, momentum, enthalpy and height energy along, so the budget of every layer has it, and rain evaporates bit by
bit on its way. Nothing falls more than one layer in a step. The box does this already for "full" air. One approximation stays: rain
has the temperature of the layer it is in.

**Where the numbers come from.** Weight and drag of single drops balance (Loftus and Wordsworth 2021, in climt's
`scripts/experiments/rain_evaporation_physics.py`), and the drops are summed over a Marshall-Palmer spectrum. This needs a root for every
drop size, too slow for every cell and step. So climt does it once, when the scheme is built for a planet and condensible, and fits
A content^B density^C. `drops.py` tries it for water on Earth and methane on Titan:

| | Earth, water | Titan, methane |
| --- | --- | --- |
| fall speed, m/s | 21.9 content^0.19 density^−0.38, within 8 % | 5.0 content^0.11 density^−0.48, within 13 % |
| evaporation × (F_k + F_d), kg/m³/s | 4420 content^0.67 density^0.19, within 3 % | 2960 content^0.68 density^0.22, within 3 % |
| share of cloud swept up, 1/s | 4.0 content^0.96 density^−0.36, within 8 % | 0.89 content^0.88 density^−0.46, within 12 % |

Content and density are in kg/m³. F_k and F_d are the resistances by heat and by diffusion, taken at each cell's T and p. The first two
rows for Earth are the box's present fits. The third takes each drop to catch all the cloud on its way. The simpler
`emanuel_fall_speeds` of climt gives one speed per planet, which is not enough here.

**Cloud turns into rain in two ways:** rain sweeps it up, at the rate above, and cloud drops merge at k₁ (q_cloud − q₀)₊. The second is
Kessler's (1969), with k₁ = 10⁻³ s⁻¹ and q₀ = 1 g/kg from the Kessler routine of DCMIP 2016, which cites equations 2.13a, b of Klemp and
Wilhelmson (1978); the paper is still to be read before they are coded.

**Not known off Earth:** the number of drops in the spectrum (N₀, here scaled with the capillary length to the power −4), k₁ and q₀.
They are parameters of the scheme, with Earth's values as defaults, and the page says that they are guesses elsewhere.

**The box limits what the scheme asks for.** Cloud to rain takes at most cloud/dt, and evaporation and fall together at most rain/dt, both
cut in the same proportion. This alone does not keep them above zero, because the wind takes water from the same cell. Measured for
cloud, with strong rates under 10 g/kg of rain (`sinks.py`), the lowest was −2.3×10⁻⁸ g/kg, against −2.1×10⁻⁸ without them. Cloud and rain
are the same liquid at the same temperature, so turning one into the other changes neither energy nor entropy. Rain evaporates only
below saturation, so not inside cloud.

## One step of the box

0. Once, at the start of a run: vapour and cloud of the initial state come to saturation, as in 3.
1. Rates at the start: radiation, surface, cloud to rain, rain that falls and evaporates.
2. The dycore's step with these rates held, three waters and the tracers.
3. Condensation or evaporation of cloud, straight to saturation.

The state after a step, and the one a run starts from, is saturated wherever it has cloud. Of the bounds on the step, that by the fall
of rain stays; the one by tau is not needed, since a cloudy box has no tau.

**Budgets.** Step 3 exchanges nothing with the outside. Its entropy is the difference of `entropy.total` across it and is
booked as "condensation". It must not be negative; if it is, the scheme's saturation curve does not belong to the
planet's latent heat. The page says that this entry is a
difference over the step, while the others are rates at its start.

The condensation step itself keeps energy, to below 10⁻⁷ W/m². What the budget misses is the error of the dycore's step, as now. In
a coarser bubble of 400 m and 6 minutes (`energy.py`) the air gains 0.39 W/m² with 4 acoustic sub-steps and steps of 1.5 s, 0.17
with half of that, and −0.001 with explicit sound and steps of 0.19 s. With condensation held over 20 s it gains as much there, 0.43.
In the bubble of the table above it does not: straight to saturation gains 1.06 W/m² (0.51 with half the step), held condensation loses
0.12. So the flow that this condensation makes can cost the dycore's step more. The gain halves with the length of a sub-step and comes
late, with the strong updraft.

The cause (issue 125, found by the session that reviewed the dycore part) is the order inside a sub-step, not the condensation. A sub-step
pushes the winds with the old pressure and then moves mass with the new winds. Such a step keeps not the energy but the energy plus half a
sub-step times the work of the pressure force on the horizontal winds. Condensation at once keeps the energy but makes that work jump, and
what each jump adds stays behind. In the 400 m bubble with `off_centring=0` this predicts 0.44 W/m² where 0.49 are gained, with nothing fitted
(`shadow.py`), and 0.43 where 0.39 are gained with the default damping. Condensation held over 20 s gains 0.47 there for another reason: the split takes 0.09, and holding the source over the step
adds 0.55 (`held.py`). So the two agree at 400 m by accident. In the 200 m bubble the
same prediction gives 1.06 W/m² where 1.06 are gained.

Half the push of the winds before the rest of the sub-step and half after it leaves −0.07 W/m² at 400 m and −0.02 at 200 m (`remedy.py`, a
prototype of the same session). In its linear analysis about isothermal air in a wind of 20 m/s that step grew more slowly than the present one
beyond the longest step; it costs roughly 5 to 15 % more. Not tested: JAX, stratified or sheared air, hills, a long run. It would change every run with
sub-steps, so it is not part of this work. Until then, runs for training data watch the energy budget at their own spacing and step.

## What a user sees

`BoxConfig(kind="cloudy", cloud=...)`, beside "dry", "dilute" and "full", with the two functions from climt, and parameters of their own in
`BoxParams.cloud`. Its waters are (vapour, cloud, rain). Without `cloud` this kind is refused, with a message that says where to get one. climt
also gives the box's `Planet` from its own constants, so that both sides have the same condensible. Dry and dilute air keep their results
bit for bit, "full" to round-off.

## What changes in the code

| where | what |
| --- | --- |
| climt-fv `dycore/thermo.py`, `energy.py`, `motion.py`, `acoustic.py` | a state may hold (vapour, *condensates); all condensates are the same liquid and enter p, T and the energy by their sum |
| `dycore/sources.py` | `condensation` and `falling` are told which condensate; new: the state after a given amount has condensed, its energy kept |
| `dycore/model.py`, `dycore/sphere.py` | the checks for at most two waters go |
| `benard/{physics,box,entropy,cases}.py` | the new kind, the calls to the cloud physics and their limits |
| climt, core | `condense` from the prototype, at fixed volume or pressure; the drops and their fits; `rates`; viscosity, conductivity and diffusion volumes of the gases; the `Planet` |

The climt side is CliMT/climt#257, for after climt's version 1: it is built on a branch `post-v1`, out of `develop`. Until it exists, climt-fv is tested with the prototype's
`condense` as a helper in `tests/`, and with a scheme that returns arbitrary amounts, which no budget may notice.

**What climt's AGENTS.md asks of the climt side.** Its plan is checked against that file before anything is built.

| Rule there | Here |
| --- | --- |
| one implementation per formula | The Rankine-Kirchhoff curve is in `climt/_core/condensibles.py`, chosen by `saturation_vapor_pressure`. `condense` calls it; no second curve. Drag and fall speed move out of `scripts/experiments/rain_evaporation_physics.py` into the core, and the script calls them |
| one value per constant, none as a literal or keyword | viscosity, thermal conductivity and diffusion volumes become constants of the registry, under sympl's name if it has one, and are read when the scheme is built |
| algorithmic parameters are keywords of a constructor, shared defaults in one `NamedTuple` | drops per volume, rate and threshold of merging |
| the condensible is sympl's, nothing is Earth's by default | all through the `*_phase` aliases; tried for water and methane |
| no plug-ins beside components | two plain functions in the core. A component for column models would be a `Stepper` that wraps them, and is not part of this work |
| one name per quantity | cloud and rain take the names in climt's registry if a component ever holds them |
| new behaviour is opt-in | water keeps its empirical curve unless Rankine-Kirchhoff is asked for |
| a JAX path has a parity test; what changes mass or energy a conservation test | NumPy against JAX; the box's budgets with climt's functions |

One departure, by Joy's word: work goes to the branch `post-v1` and not to `develop`.

"full" air has the fall speed and evaporation of rain on Earth built in. By the same argument they leave the box's machinery: at Joy's
word they become an argument too, and today's fits the numbers of the published case, so that its table can be reproduced (issue 126).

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
| Every kind that exists now | bit for bit; "full" to 10⁻¹² in a step, as its rain gets contents per volume |
| Dry air and vapour alone still run; three waters are refused until the last step | |
| A layer after condensation: saturated or without cloud; energy kept; entropy not destroyed | 10⁻¹², 10⁻¹² relative, −10⁻¹² J/kg/K |
| Cloud without rain: no fall speed, no rain at the ground, no bound on the step from it. Rain without cloud: as in "full" | exact |
| Cloud physics that returns random amounts and speeds: mass, water, momentum and energy of air and ground | as for "full" now |
| Cloud turning into rain makes no entropy and no energy | round-off |
| Rain that falls through dry air: less arrives at each layer below, and what is missing is in the vapour | round-off |
| Budgets of mass, water and entropy of a cloudy box | as for "full" now |
| Its energy budget with explicit sound | as for "full" now; with sub-steps it halves with the step |
| Saturated air at rest with noise, 0 and 4 sub-steps | noise does not grow |
| Half the step in the bubble | updraft within 1 % |
| NumPy and JAX; gradient against a difference, and finite without water | 10⁻¹²; 10⁻⁶ |
| climt: the fits against the summed drops, water and methane; its saturation curve against the box's; its rain on Earth against "full" | 15 %; 10⁻¹²; 10 % |
| Gate: the moist bubble of Bryan and Fritsch (2002), without rain | w between −9.93 and 15.71 m/s, temperature excess up to 4.10 K; bars in the plan, set before the first run |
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

1. climt-fv: names and strict pairings, then several condensates in the dycore. Another session reviews it.
2. climt-fv: `kind="cloudy"` with cloud physics as an argument, tested with the helper; the gate of Bryan and Fritsch, which has no rain.
3. climt, on the branch `post-v1`: `condense`, the drops and `rates`, tested together with the box there, since climt may import climt-fv.
4. The docs page and the mixing experiment, which needs no rain and can come before 3.

## Decided here, open to correction

- The name "cloudy", and a new kind instead of changing "full", so that the published table of the box stays reproducible.
- The names `condense`, `rates` and `cloud`, and what they are given.
- Both packages have the formula of the saturation curve: the box needs it for its ground and its entropy. A test in climt compares them.
- q₀ = 1 g/kg, that of Klemp and Wilhelmson and close to the 1.1 g/kg of climt's Emanuel scheme.
- Condensation once per step and not in each of its three stages: halving the step changes the updraft by 0.6 %.
- No bound that keeps cloud exactly above zero. With the "monotone" limiter the lowest in any run was −1.4×10⁻⁵ g/kg. A bound with sub-steps
  is issue 45.
- Liquid water at any temperature, also far below freezing.

## Limits of what was measured

One bubble in a slice, without rain; the table is at one spacing. The table shows the size of the lag, not that 38 m/s
is right. The prototype and its output are in `evidence/2026-12-26-cloud-water/`; `cloud.py` is meant to
move into climt.
