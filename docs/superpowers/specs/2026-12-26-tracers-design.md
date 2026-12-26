# Any number of tracers in every dycore: design

Status: written on 26 December 2026 for Joy's approval. Nothing is built.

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
- **Two options, with the same names in every config.** `tracer_limiter`, one of the names the model already accepts, by
  default "monotone". `tracer_positive`, by default False, keeps tracers from falling below 0. It is separate, because an
  anomaly may be negative, and the cut treats a negative amount as nothing to give. Both hold for all tracers of a run.
- **Scheme.** That of the model's scalars, `scalar_scheme`. The planar shallow-water model has none and gets one ("upwind3").
  The shallow-water sphere gets one as well, with the names that the hydrostatic sphere accepts.

**Sources.** In the box, `Sources.tracers` (amount per area and second, empty by default). On the hydrostatic sphere, physics
changes the state between steps, as now. In the planar model, `forcing(t)` returns a state and so can hold tracers. The
Boussinesq box and the shallow-water sphere have no sources of their own; there the caller changes the state between runs.

## How tracers move

In each stage of a step, a tracer moves with the mass fluxes that move the air in that stage, times a face value of its mixing
ratio c = amount/mass at that stage:

    d(mass × c)/dt = −div(mass flux × c at the face) + source

If c is 1 everywhere, this is the equation of the mass, so a uniform tracer stays uniform to round-off.

- **Compressible box, explicit, and the hydrostatic sphere:** inside the tendency, beside water, without the energy terms.
- **Box with acoustic sub-steps:** once per stage, with the mean flux of the stage's sub-steps, the faces upwinded by that
  flux. That mean moved the mass exactly (relative error 2×10⁻¹⁶ to 4×10⁻¹⁶ in the prototype), and it costs three face values
  per tracer and step however many the sub-steps. The step splits the state into air and tracers and joins them at the end,
  so `acoustic.py` never sees a tracer. The flux between layers follows from that across the faces and the column's shares,
  with the mass source if there is one.
- **Shallow water:** with the flux of h, but with an upwind face value of c. h itself uses centred faces, which would leave
  ripples in c. Where the planar model relaxes h (γ_h and the sponges), the water added or removed has the concentration of
  the cell, so that a uniform tracer stays uniform.
- **Boussinesq:** advected as q is, and diffused with the diffusivity of heat, without a flux through the plates.

**Keeping tracers at or above 0.** A limiter does not suffice: several faces of a cell together can take more than it holds.
So, with `tracer_positive`, no cell may lose more than it held at the start of the step: its outflows are scaled down
(Skamarock 2006; `climt_fv.positivity` on plain grids, `_no_more_than` on the sphere). A source that removes tracer shares
that same allowance. Smallest ratio over 60 steps in the prototype of the box with sub-steps, tracers of 0 and 1 with sharp
edges:

| | no limiter | monotone | with the cut, either |
| --- | --- | --- | --- |
| slice | −0.37 | −1.0×10⁻⁴ | 0 |
| squares | −0.42 | −1.5×10⁻³ | 0 |
| hexagons | −0.36 | −1.6×10⁻³ | 0 |

Two limits. There is no such guarantee above: on squares the ratio reached 1.23, with and without the cut, probably in the
end layers. And where a cell would lose more than its whole mass in a step, even a uniform tracer is cut.

## Promises, one test each, for every model

The tests are written once, as functions in `tests/tracer_promises.py` that take a model's state and step.

1. **Uniform stays uniform,** to 1e-12, without sources of mass; the positive cut is on in one case.
2. **The total is kept,** to 1e-12 relative; with sources, it changes by what they bring.
3. **The air does not notice.** With tracers it is bit for bit that without them in NumPy, and to 1e-12 in JAX, where another
   program is compiled (3.6×10⁻¹⁴ was seen).
4. **Alone or in company:** a tracer gives the same result beside others, with the same two bars.
5. **Never below 0** with `tracer_positive`, from sharp edges in a rough wind.
6. **NumPy and JAX agree** to 1e-12, and a gradient with respect to a tracer is finite.
7. **A bad value is caught:** a NaN in one tracer stops `run` with a message that names the tracers.

Besides these: in the box without sub-steps and on the hydrostatic sphere, a tracer that starts equal to the vapour follows it
to round-off in air without sources, with the limiters set alike and without the cut. In the box, a tracer in rain keeps its
amount. Compile time with 50 tracers is measured once per model and written in its docs; it is not a test.

## What changes for existing code

- Building a state without tracers works as before.
- **Unpacking a state into a fixed number of names breaks,** for example `u, v, h = state`. In the library that is
  `shallow_water/model.py`, `lcs/driver.py` and `benard/boussinesq.py`; among the tests, `test_sw_gyres.py`. They will read
  the fields by name, and HISTORY says so for users.
- Code that maps over the fields, `SWState(*(jnp.asarray(x) for x in state))`, turns the empty default `()` into an array of
  length 0. So "no tracers" means length 0, whichever of the two it is, and both must run.
- Every place that builds rates or states by position must pass the tracers on: a forgotten one would drop them. Test 2 finds
  that. `simple_physics` mixes the columns, so it must mix tracers as it mixes vapour, without a flux at the ground.
- `totals`, the checks of shapes and the health checks of all models include tracers.

## Parts and order

| part | what | files |
| --- | --- | --- |
| 0, first | the options and their check, "no tracers", one function over all tracers (`vmap` in JAX, a loop in NumPy), `tests/tracer_promises.py` | `climt_fv/tracers.py`, new |
| 1 | the box, with and without sub-steps; `Sources.tracers`; the cut on both lattices; `per_dry_air` | `dycore/{state,config,model,motion,sources,budgets}.py` |
| 2 | both spheres; their shared faces and cut move to the core; `simple_physics` | `dycore/sphere.py`, `shallow_water/sphere.py`, `dycore/cases/` |
| 3 | Boussinesq and planar shallow water; `lcs` reads fields by name | `benard/{boussinesq,config}.py`, `shallow_water/{model,params}.py`, `lcs/driver.py` |

Part 0 is merged first. Then 1, 2 and 3 share no file but `HISTORY.rst` and can be built at the same time, each on its own
branch and as its own pull request. Parts 1 and 3 start from a `main` that has pull request 116, which changes
`benard/boussinesq.py` and the exports of `dycore`. Cloud water starts after part 1.

## Decided here, open to correction

- "monotone" as the default of `tracer_limiter`. It flattens smooth peaks, but makes no false extremes inside the domain.
- One limiter and one positive switch for all tracers of a run.
- Diffusion like heat in the Boussinesq box.
- The concentration of relaxed water in the planar model.

## Set aside; each becomes an issue when this design is approved

- A limiter and a positive switch per tracer. The transport core has the former already.
- An upper bound, and the overshoot in the end layers.
- Tracers in `lcs`.
- The same cut for vapour with sub-steps, with the energy returned (belongs to issue 45).

## Sources of the numbers

The prototype of the box with sub-steps and its output: `evidence/2026-12-26-tracers/`. Throwaway code, not for the library.
