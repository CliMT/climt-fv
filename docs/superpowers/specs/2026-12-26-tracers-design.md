# Any number of tracers in every dycore: design

Status: approved by Joy on 26 December 2026, after two reviews.

## Why

Joy, 26 December 2026: all dycores should support an arbitrary number of tracers. Today none can carry a passive one:

| model | module | carries besides mass and wind |
| --- | --- | --- |
| compressible box | `dycore` | entropy; at most vapour and one condensate |
| hydrostatic sphere | `dycore.sphere` | entropy; at most vapour and one condensate |
| Boussinesq box | `benard` | buoyancy; one optional vapour |
| shallow water, plane | `shallow_water` | nothing |
| shallow water, sphere | `shallow_water.sphere` | nothing |

The first use is entrainment: a tracer set in the boundary layer shows how much of a cloud's air comes from there. The design
of cloud water (issue 67) needs that, so tracers come first.

**Not goals.** More waters (issue 67). Chemistry. Tracers that act on the flow. Tracers in `lcs`: it solves each vertical mode
by itself, but a tracer moves with the sum of all modes, so it needs another solver. A guaranteed upper bound.

## Approaches

- **A. Two slots (chosen).** `water` holds what weighs: it enters pressure, temperature and energy. `tracers` holds what is
  only carried. The thermodynamics and the energy budget never see a tracer.
- **B. One list with a table of properties** (gas constant, heat capacity, latent heat; zeros for a passive tracer). It would
  also cover ice, but it changes the interface of both compressible models, and every loop must ask which kind it has. Ice
  can get such a table inside `water` later.
- **C. Move the tracers after the step, with the step's flux.** It still builds every face value three times, so it saves
  little, and a tracer that starts equal to the vapour no longer follows it to round-off.

## What a user sees

Every state gets a last field `tracers`, empty by default:

```python
state = state._replace(tracers=np.stack([state.mass * smoke, state.mass * age]))    # (2, nz, ny, nx)
config = DycoreConfig(..., tracer_limiter="monotone", tracer_positive=True)
```

- **One stacked array,** the tracers along its first axis. A tuple of arrays makes JAX compile each tracer separately. For the
  transport of one stage, compile times were 2.0 s for 1 tracer and 9.1 s for 20 in a tuple, 2.2 s for 1 and 2.3 s for 50
  stacked (one run each, on a busy laptop).
- **What it holds.** The amount per area: mass × mixing ratio in the compressible models, depth × concentration in shallow
  water. In the Boussinesq box, whose density is constant, it is the concentration itself, as `b` and `q` are.
- **The mixing ratio is per total mass,** water included, because that is what the fluxes move. Rain and evaporation change it
  a little; they do not change the amount. `dycore.per_dry_air(state)` gives the ratio that rain leaves alone.
- **Two options, with the same names in every config,** for all tracers of a run:
  - `tracer_limiter`, one of the names the model already accepts, by default "monotone".
  - `tracer_positive`, by default False, keeps tracers from falling below 0. It is separate because an anomaly may be
    negative. With it, `run` refuses a tracer that is negative at the start.

  | | sharp edges | smooth peaks | tag + rest = 1 | a tag = the sum of its parts |
  | --- | --- | --- | --- | --- |
  | "monotone" (default) | false extremes below 0.002, up to 0.15 beside the lid and the ground | flattened | to round-off | no: off by 0.13 |
  | None | false extremes of 0.4 | best | to round-off | to round-off |
  | "monotone" and `tracer_positive` | the same, nothing below 0 | flattened | off by up to 0.15 beside the lid and the ground | no: off by 0.13 |
  | None and `tracer_positive` | nothing below 0, 0.3 above 1 | best | no: off by 0.35 | no: off by 0.25 |

  Measured in the box, from random fields of 0 and 1, the roughest there are. Whoever adds up more than two tags, as in an
  entrainment budget, should take `tracer_limiter=None` without the cut and accept the false extremes. The docs say so.
- **Scheme.** That of the model's scalars, `scalar_scheme`. The planar shallow-water model has none and gets one ("upwind3").
  The shallow-water sphere gets one as well, with the names that the hydrostatic sphere accepts. There the wind can set the
  step, and RK3 with these schemes allows less than the √3 that `max_stable_dt` assumes; with tracers present the scheme
  lowers the limit. The planar model's limit leaves the wind out, as its docs say, and stays so.

**Sources.** In the box, `Sources.tracers` (amount per area and second). Empty, the default, means that nothing arrives,
however many tracers the state has, so sources written without tracers still work. (For water the numbers must match.) On the hydrostatic sphere, physics
changes the state between steps, as now. In the planar model, `forcing(t)` returns a state and so can hold tracers. The
Boussinesq box and the shallow-water sphere have no sources of their own; there the caller changes the state between runs.

## How tracers move

In each stage of a step, a tracer moves with the mass fluxes that move the air in that stage, times a face value of its mixing
ratio c = amount/mass at that stage:

    d(mass × c)/dt = −div(mass flux × c at the face) + source

If c is 1 everywhere, this is the equation of the mass, so a uniform tracer stays uniform to round-off.

- **Hydrostatic sphere:** inside the tendency, beside water, without the energy terms.
- **Compressible box, explicit:** at the end of each stage, with the fluxes of that stage, through the hook described next. So
  the box has one path, and the cut knows the length of the stage. `tendency` still returns the tracers' rates, uncut.
- **Box with acoustic sub-steps:** once per stage, with the mean flux of the stage's sub-steps, the faces upwinded by that
  flux. That mean moved the mass exactly (relative error 2×10⁻¹⁶ to 4×10⁻¹⁶ in the prototype), and it costs three face values
  per tracer and step however many the sub-steps. The step splits the state into air and tracers and joins them at the end,
  so `acoustic.py` never sees a tracer. `ws_rk3` returns only the last stage's flux, so it gets an optional hook after each
  stage, with the stage's mean flux and length; without the hook nothing changes. The flux between layers follows from that across the faces and the column's shares,
  with the mass source if there is one.
- **Shallow water:** with the flux of h, but with an upwind face value of c. h itself uses centred faces, which would leave
  ripples in c. Where the planar model relaxes h (γ_h and the sponges), the water added or removed has the concentration of
  the cell, so that a uniform tracer stays uniform.
- **Boussinesq:** advected as q is, and diffused with the diffusivity of heat, without a flux through the plates.

**The layers beside the lid and the ground.** The box and the hydrostatic sphere extrapolate a field beyond both ends, so
the limiter sees no extreme there. For tracers "monotone" keeps the extrapolated slope of these two layers only as far as the
profile goes on in the same direction beside them: the deviation of the layer's edges from its mean is multiplied by

    min(1, max(0, 2 (step of the next pair of layers) / (step of the end pair)))

which is 1 in a smooth profile and 0 where the profile turns or is flat. (The design first took both layers as constant; this
was changed on 26 December 2026.) The planar and the Boussinesq model already drop to first order at a wall. Largest departure
from the range over 60 steps of the box with sub-steps, monotone, without the cut, tracers of 0 and 1 (`ends.py`,
`tapered_ends.py`), and the error (rms) of the lowest layer in smooth flows:

| end layers | out of range | tag + rest − 1 | box, decaying upward | box, wave | sphere, 10 levels | sphere, 20 levels |
| --- | --- | --- | --- | --- | --- | --- |
| no limiter, extrapolated | | | 0.061 | 0.056 | 0.020 | 0.007 |
| extrapolated | 0.29 | 2×10⁻¹⁵ | 0.077 | 0.076 | 0.021 | 0.007 |
| kept above 0, as water is (`positive_ends`) | 0.28 | 0.3 | | | | |
| tapered (chosen) | 0.15 | 2×10⁻¹⁵ | 0.088 | 0.088 | 0.021 | 0.007 |
| tapered with 1 instead of 2 | 0.10 | 2×10⁻¹⁵ | 0.095 | 0.092 | 0.038 | 0.014 |
| constant | 0.002 | 3×10⁻¹⁵ | 0.110 | 0.101 | 0.060 | 0.035 |

The first two columns are the worst of slice, squares and hexagons. "colella_sekora" keeps the extrapolated ends, as None does.

The price is the first column: beside a sharp edge at the ground or the lid a tracer can leave its range by up to 0.15 of it.
`tracer_positive` still keeps it at or above 0, but what it cuts there is missing in the sum of a tag and its rest, which is
then off by up to 0.15 (0.006 with constant layers). Two or more layers inside nothing changes. Constant layers would keep the range, but what leaves them is then of first
order: the lowest layer hands up its mean where the value at its upper edge is lower, so a tracer released there leaves the
ground too fast. That is the interface that matters for entrainment, and on the sphere it made the error three to five times
as large.

**Keeping tracers at or above 0.** A limiter does not suffice: several faces of a cell together can take more than it holds.
So, with `tracer_positive`, no cell may lose more than it held at the start of the step: its outflows are scaled down
(Skamarock 2006; `climt_fv.positivity` on plain grids, `_no_more_than` on the sphere). In the prototype nothing fell below 0,
with either limiter, on slice, squares and hexagons; without the cut the smallest was −1.6×10⁻³ with "monotone" and −0.42
without a limiter.

- **Sources are never cut,** so that what a process has booked stays true. The flows may take what the cell held less what
  sinks take. The promise therefore needs sinks that take no more than the cell held; a test takes exactly that. The damping
  of h in the planar model is not such a source: it takes water with the ratio it finds, also tracer that arrived during the
  step, so an empty cell could end below 0. It shares the cut with the flows.
- **A cell can lose more than its whole mass in a step,** and then even a uniform tracer is cut. This happens at ordinary steps
  in shallow, fast water: with 40 m/s over the poles on 32 rows and safety 0.8, the largest share is 0.63 at 8000 m depth,
  0.97 at 1000 m and 1.22 at 100 m. The docs say so.
- **The gradient** of the cut is finite at 0, but not where an amount is about 10⁻³⁰⁰, which the tail of a long run can reach.
  The cut needs a guard there.

## Promises, one test each, for every model

The tests are written once, as functions in `tests/tracer_promises.py` that take a model's state and step.

1. **Uniform stays uniform,** to 1e-12, without sources of mass, and with the cut as long as no cell loses more than its mass.
2. **The total is kept,** to 1e-12 relative; with sources, it changes by what they bring.
3. **The air does not notice.** With tracers it is bit for bit that without them in NumPy, and to 1e-12 in JAX, where another
   program is compiled (3.6×10⁻¹⁴ after one step was seen). In JAX over 5 steps, since a rough flow makes differences grow.
4. **Alone or in company:** a tracer gives the same result beside others, with the same two bars.
5. **Never below 0** with `tracer_positive`, from sharp edges in a rough wind.
6. **NumPy and JAX agree** to 1e-12 over 5 steps, and the gradient by a tracer is finite, with everything else NumPy, at 0 and
   at 10⁻³⁰⁰.
7. **A bad value is caught:** a NaN in one tracer stops `run` with a message that names the tracers.
8. **The limiter holds everywhere:** with "monotone", false extremes stay below 0.01 in every layer; in the box and on the hydrostatic
   sphere, whose end layers are tapered, below 0.2 in the two layers next to the lid and to the ground; and a tag and its rest add up to 1 within 1e-12.

Besides these: in the box without sub-steps and on the hydrostatic sphere, a tracer that starts equal to the vapour follows it
to round-off in air without sources, if neither has a limiter. (With one, water treats the end layers differently, and on the
sphere it is always cut.) In the box, a tracer in rain keeps its amount. Compile time with 50 tracers is measured once per
model and written in its docs; it is not a test.

## What changes for existing code

- Building a state without tracers works as before.
- **Unpacking a state into a fixed number of names breaks,** for example `u, v, h = state`. In the library that is
  `shallow_water/model.py`, `lcs/driver.py` and `benard/boussinesq.py`; among the tests, `test_sw_gyres.py`. They will read
  the fields by name, and HISTORY says so for users.
- Code that maps over the fields, `SWState(*(jnp.asarray(x) for x in state))`, turns the empty default `()` into an array of
  length 0. Both mean "no tracers", but a JAX scan takes them for different things. So `run` first makes one kind of them, and
  float64 of all tracers; and a function that meets length 0 returns what it was given.
- `jnp.isfinite(())` raises an error, so the health checks that loop over all fields must skip the empty default.
- The shallow-water sphere accepts an odd number of columns, but a face across a pole needs the cell half way around. With
  tracers it refuses odd numbers.
- Every place that builds rates or states by position must pass the tracers on: a forgotten one would drop them. Test 2 finds
  that. `simple_physics` mixes the columns, so it must mix tracers as it mixes vapour, without a flux at the ground. Its
  `columns` must return the exchange of heat for that. It leaves the condensate unmixed today; part 2 mends this too.
- `totals`, the checks of shapes and the health checks of all models include tracers.

## Parts and order

| part | what | files |
| --- | --- | --- |
| 0, first | the options and their check, "no tracers", one function over all tracers (`vmap` in JAX, a loop in NumPy), the tapered end layers in `level_value`, `per_dry_air`, `tests/tracer_promises.py` | `climt_fv/tracers.py` (new), `dycore/config.py` (`level_value` only) |
| 1 | the box, with and without sub-steps; `Sources.tracers`; the cut on both lattices; the hook in `ws_rk3` | `dycore/{state,config,model,motion,sources,budgets}.py`, `integrate.py` |
| 2 | both spheres; their shared faces and cut in a new core module; `simple_physics` | `latlon_transport.py` (new), `dycore/sphere.py`, `shallow_water/sphere.py`, `dycore/cases/` |
| 3 | the Boussinesq and the compressible Bénard box; planar shallow water; `lcs` reads fields by name | `benard/{boussinesq,config,box,entropy}.py`, `shallow_water/{model,params}.py`, `lcs/driver.py` |

Part 0 is merged first. Then 1, 2 and 3 share only `HISTORY.rst` and `AGENTS.md` and can be built at the same time, each on its
own branch and as its own pull request, with its page in `docs/`. Part 1 leaves the names and behaviour of `level_value`,
`_edges` and `_upwind` as they are, because part 2 uses them. Parts 1 and 3 start from a `main` that has pull request 116. The
compressible Bénard box (`benard/box.py`) runs on the dycore's box, so that piece of part 3 comes after part 1: its checks list
the fields by name and would not see a bad tracer, and `entropy.py` must not move tracers a second time. Cloud water starts
after part 1.

## Decided here, open to correction

- "monotone" as the default of `tracer_limiter`, and tapered end layers with it: second order in smooth profiles, at the
  price of some false extremes beside the lid and the ground.
- One limiter and one positive switch for all tracers of a run.
- Diffusion like heat in the Boussinesq box.
- The concentration of relaxed water in the planar model.

## Set aside; each becomes an issue when this design is approved

- A limiter and a positive switch per tracer. The transport core has the former already.
- A guaranteed upper bound.
- A limiter under which several tags add up.
- Tracers in `lcs`.
- The same cut for vapour with sub-steps, with the energy returned (belongs to issue 45).

## Sources of the numbers

The prototype of the box with sub-steps, the scripts of the reviews and of the end layers, and what they printed:
`evidence/2026-12-26-tracers/`. Throwaway code, not for the library. The shares of water that leave a cell were measured in the
review of the spheres, without a script kept.
