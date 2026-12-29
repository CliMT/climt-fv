# One description of how a field is carried: design

Status: approved by Joy on 28 December 2026. Not built yet; nothing in the library has changed.

## Why

The library has nine reconstructions, three limiters, a cut that keeps cells above 0, and soon a limiter for the vertical only.
A user can reach few of their combinations, and has to know which one suits which field.

- **The names differ from model to model.** `scalar_scheme`, `momentum_scheme`, `limiter` (a pair whose order matters),
  `tracer_limiter` and `tracer_positive` in the models; `scheme` and `limiter` in `split_sweeps`.
- **All tracers of a run share one choice** (issue 120).
- **The vertical cannot differ from the horizontal.** This costs the most accuracy, see below.

**Goals.** Say per field how it is carried, in one vocabulary for all models. Offer ready-made choices named by purpose. Add a
limiter later without touching every configuration.

**Not goals.** New defaults: every run gives the same bits as before until someone asks for something else. The advection of
momentum on the sphere, which has its own form (`upwind`). Names of tracers: climt-fv counts them, climt names them.

## What was measured

All with the models' own time stepping (`ws_rk3`) and face values (`face_y`, `level_value`). "lin" is the constraint of Lin
(2004, Mon. Wea. Rev. 132, 2293), eqs. B5 and B6, which CAM-FV uses in the vertical. Scripts and output:
`evidence/2026-12-28-transport-api/`.

**DCMIP test 1-2, 1°, 60 levels,** a latitude-height slice, steps of 600 s:

| horizontal | vertical | l1 | l2 | l∞ |
| --- | --- | --- | --- | --- |
| `upwind3`, `monotone` | the same (today's default for tracers) | 0.105 | 0.134 | 0.367 |
| `upwind3`, `monotone` | `centred6`, `monotone` | 0.077 | 0.102 | 0.315 |
| `upwind3`, `monotone` | `centred6`, `colella_sekora` | 0.055 | 0.068 | 0.185 |
| `upwind3`, `monotone` | `centred6`, `lin` | 0.046 | 0.057 | 0.149 |
| `upwind3`, `monotone` | `centred6`, `lin`, cut above 0 | 0.045 | 0.056 | 0.149 |
| `upwind5`, `monotone` | `centred6`, `lin`, cut above 0 | 0.035 | 0.044 | 0.116 |
| `upwind5`, `colella_sekora` | `centred6`, `lin`, cut above 0 | 0.028 | 0.036 | 0.109 |
| CAM-FV (Kent et al. 2014) | | 0.041 | 0.054 | 0.158 |

Steps of 300 s change these by less than 0.001. With 30 levels the l2 errors are 2 to 4.5 times larger: 0.277 for today's default, 0.171
with `centred6` and `lin` in the vertical.

**False rain.** A column of 30 uneven levels is lifted by 1 km and brought back; the exact solution reaches 99.5 % of saturation
and never rains. The columns hold 11 to 35 mm of water, the one with the most false rain 17.6 mm. Largest false rain of any column:

| vertical | false rain, mm |
| --- | --- |
| `upwind3`, `monotone` | 0.016 |
| `centred6`, `colella_sekora` | 0.046 |
| `centred6`, `lin` | 0.084 |
| `centred6`, no limiter | 0.28 |

Where it should rain (3.2 to 3.4 mm), `centred6` with `lin` falls short by 0.009 mm for a layer with a 500 m thick top and by
0.21 mm for a sharp one; `upwind3` with `monotone` by 0.14 and 0.29 mm.

**Sums.** With `lin` a tracer and its complement add up to 1 to round-off, as with `monotone`. Forcing its parabolas above 0 breaks
that, so `lin` does not do it; `positive` does the work instead. No limiter here keeps the sum of three tracers.

**Not measured.** A whole model with `lin`, its cost, momentum or entropy with it, and the horizontal with it.

## Approaches

- **A. One small object per field (chosen).**
- **B. More options in each configuration** (`vertical_scheme`, `vertical_limiter`, `water_positive`, ...). Least work now, but five
  configurations grow with every addition, and choices per tracer need tuples that must match in length.
- **C. Purpose names only** (`water="vapour"`). Easiest to use, but nobody could try a combination without changing the library.

## What a user sees

```python
@dataclass(frozen=True)
class Transport:
    scheme: str = "upwind3"         # a name of reconstruct.SCHEMES
    limiter: str | None = "monotone"
    vertical: tuple | None = None   # (scheme, limiter) between the levels; None: as in the horizontal
    positive: bool = False          # no cell loses more in a step than it held
    share: str | None = None        # stage 4: tracers with the same label are cut by the same factor
```

It is frozen, so it hashes and stays static under `jit`. Ready-made ones, in `climt_fv.transport` and at the top level:

| name | for | setting |
| --- | --- | --- |
| `BOUNDED` | tags, sharp edges, a tracer and its complement | `Transport()`: today's default for tracers |
| `SMOOTH` | entropy, long-lived gases | `Transport("upwind3", "colella_sekora")` |
| `UNLIMITED` | anomalies, momentum, studies of waves | `Transport("upwind3", None)` |
| `VAPOUR` | water vapour | `Transport("upwind5", "monotone", vertical=("centred6", "lin"), positive=True)` |
| `CHEMISTRY` | three or more species that share elements | stage 4, issue 157 |

```python
DycoreConfig(shape, spacing, entropy=SMOOTH, water=VAPOUR, momentum=UNLIMITED, tracers=(SMOOTH, BOUNDED))
SphereConfig(levels, rows, water=VAPOUR, tracers=replace(BOUNDED, positive=True))       # one for all tracers
split_sweeps(mass, q, grid, courant_x=cx, courant_y=cy, transport=VAPOUR)
```

- **Fields of each configuration.** Box: `entropy`, `water`, `momentum`, `tracers`. Hydrostatic sphere: `entropy`, `water`,
  `tracers`. Boussinesq box: `b`, `q`, `momentum`, `tracers`. Both shallow-water models: `tracers`. Shallow water has no
  vertical and ignores `vertical`, so that a ready-made choice works everywhere.
- **`tracers`** is one `Transport` for all or a tuple with one for each, in the order of `state.tracers`. `run` refuses a tuple of
  the wrong length.
- **Stays outside:** what belongs to a boundary or a model and not to a field, such as `extrapolate`, `polar_filter`, `upwind`.
- **`edge_pairs` and `apply_limiter` keep taking names.** `lin` becomes a name there too, for experiments.

**Refused when the object or configuration is made,** each with a message that says what to use instead: unknown names; `lin` in the
horizontal, where it is untested; `positive` on entropy, buoyancy or momentum, which can have either sign; the limiter "positive" on
those; `weno5js`, which needs an `eps`; an old option together with a new one.

## Old names

They work for one release, with a `DeprecationWarning` that prints the new line, and become `Transport` objects inside:

| old | new |
| --- | --- |
| `scalar_scheme=s, limiter=(a, b)` | `entropy=Transport(s, a), water=Transport(s, b)` |
| `momentum_scheme=s` | `momentum=Transport(s, None)` |
| `scalar_scheme=s, tracer_limiter=a, tracer_positive=p` | `tracers=Transport(s, a, positive=p)` |

One difference between the models has to survive the translation. On the sphere a limiter for the waters also switches on the cut
above 0; in the box it only shrinks the parabolas beside the lid and the ground. So on the sphere the translation sets
`positive=True` for a limited water, and in the box it does not.

**As built in stages 1 and 2,** in two points otherwise than above:

1. An old option beside a new one is refused only if some but not all of the new fields are given. `dataclasses.replace(config,
   limiter=None)` gives the constructor all fields of the old configuration and `limiter`, so refusing every mixture would break it.
   There the old option changes what the configuration holds, as it did before. Old names can no longer be read.
2. The step limit counts the strictest scheme in use since stage 1, because entropy, water and tracers can differ from then on.

`vertical`, `share`, `VAPOUR`, `CHEMISTRY` and `lin` do not exist yet.

## Inside

- **Face values.** `_transport`, `tracer_rates`, `carry` and `moved` take a `Transport` in place of `scheme, limiter`. The
  horizontal reads `scheme` and `limiter`, the vertical reads `vertical`.
- **Several tracers.** `tracers.each` runs one function over all of them under `vmap`. With different choices the tracers are
  sorted into groups with equal `Transport` when the configuration is made, each group goes through `each`, and the results return
  to their order, as `limiters._apply_each` does. One group is today's code path.
- **The ends of a column.** Tracers under "monotone" keep `tapered_ends`, and `lin` takes the extrapolated ends of the other
  limiters. How far a tracer leaves its range beside the ground with `lin` has to be measured in stage 3.
- **`max_stable_dt`** takes the smallest limit of all schemes in use, from `latlon_transport.COURANT`; the vertical's scheme acts on the
  term for air that passes between layers. `centred6` allows 1.09 where `upwind3` allows 1.62.
- **`positive` for water in the box** does not exist yet. The cut has to come before the energy that the fluxes carry is counted,
  as on the sphere, and with acoustic sub-steps the bound is not guaranteed (issue 45). Until stage 3 has it, the box refuses it.

## Stages

Each one is a pull request that can be merged alone.

1. **`Transport`, `BOUNDED`, `SMOOTH`, `UNLIMITED`, and the old names on top.** No new physics.
2. **A choice for each tracer** (closes issue 120).
3. **`vertical`, `lin` and `VAPOUR`,** in the models and in `split_sweeps`, and `positive` for water in the box.
4. **`share` and `CHEMISTRY`** (issues 157 and 121).

climt then maps its names to these: `{"specific_humidity": "vapour", "ozone": "smooth"}`. That is an issue there, labelled post-v1.

## Tests

- **Stage 1:** for each model, every old option and its translation give the same bits, in NumPy and in JAX. Each refusal is tested.
- **Stage 2:** a run with different tracers gives each exactly what it gets when all share its choice. The compile time for 20
  tracers of two kinds stays below twice that for one.
- **Stage 3:** `lin` against a cell-by-cell copy of eqs. B5 and B6; a tracer and its complement add up to 1 to round-off; test 1-2 in
  the slice above with l2 below 0.05 for `VAPOUR`; no water below 0; the budgets of mass, water and energy close as before; gradients
  are finite.
- **Before `VAPOUR` is recommended or becomes a default:** a moist run of a whole model beside today's choice, comparing rain,
  humidity and cost. Such a run is queued only with Joy's word.

## My choices, which Joy saw before approving

1. `VAPOUR` takes `upwind5` in the horizontal. It lowers l2 from 0.056 to 0.044 beside `upwind3`, but this is one flow.
2. The object is called `Transport`, although there is a module `climt_fv.transport`.
3. The old names go after one release.
4. Entropy keeps its scheme in the vertical, because changing it touches gravity waves and has not been tried.
