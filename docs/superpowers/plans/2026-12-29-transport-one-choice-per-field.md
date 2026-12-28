# Transport: one choice per field, then one per tracer. Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every climt-fv model takes one small object per field, `Transport`, that says how the field is carried, and every tracer may have its own.

**Architecture:** `Transport` is a frozen dataclass in the core module `climt_fv.transport`. The five configurations hold one per field. The old option names are `InitVar`s that edit these objects when the configuration is made, so nothing below the configurations knows them. Tracers with equal choices are grouped and each group goes through today's code.

**Tech Stack:** Python ≥ 3.10, NumPy, optional JAX, pytest.

**Spec:** `docs/superpowers/specs/2026-12-28-transport-api-design.md`. This plan builds its stages 1 and 2, each as one pull request. Stages 3 and 4 get plans of their own.

## Where this plan departs from the design

1. **An old option beside a new one is refused only where that can be known.** `dataclasses.replace(config, limiter=None)`, which scripts and tests use widely, calls the constructor with *all* fields of the old configuration plus `limiter`. Refusing every mixture would break it. So an old option edits what is there, exactly as it did before, and it is refused only if some but not all of the new fields are given, which `replace` never does. The warning prints the resulting line.
2. **The step limit has to change in stage 1, not later.** As soon as entropy, water and tracers can have different schemes, the longest stable step is that of the strictest one in use.

## Global Constraints

- Every configuration that can be written today gives the same bits as before, in NumPy and in JAX, until someone uses a new name.
- Old names work for one release, with a `DeprecationWarning` that prints the new line. Their error messages stay as they are.
- The library, its cases and its scripts never raise that warning themselves.
- What each model accepts as scheme and limiter stays as it is, with one addition: the Boussinesq box takes "colella_sekora", so that `SMOOTH` works there.
- Refused with a message that says what to use instead: unknown names; "weno5js"; `positive=True` on entropy, b, momentum, and on water in the box and q in the Boussinesq box (until stage 3); the limiter "positive" on b; any limiter on momentum.
- `vertical`, "lin", `VAPOUR`, `share` and `CHEMISTRY` do not exist yet: `Transport` gets no field that does nothing.
- `climt_fv/dycore/sources.py` is not touched, and `climt_fv/dycore/sphere.py` is the last model in each stage, because branch `feature/sphere-sources` changes both.
- Lines ≤ 120 characters; public names in `HISTORY.rst` under "Unreleased"; imports point down (`AGENTS.md`).
- Whole suites run on GitHub, new tests locally one by one.

## Review Focus

- `replace(config, scalar_scheme=...)` on a configuration made with new names must change the scheme of entropy, water and tracers and keep their limiters and `positive`. (Task 2)
- `replace(config, hydrostatic=True)`, with no transport option, must not warn and must keep every choice. (Task 2)
- A limited water on the sphere that was made with old names keeps the cut above 0, and `replace(config, limiter=None)` switches it off again. (Task 5)
- Code that still reads `config.limiter` or `config.scalar_scheme` must fail loudly or show what to read, not get a wrong value in silence. (Task 1)
- One tracer that may be negative beside one with `positive=True`: `run` checks the start of the second only, and the first is never cut. (Task 7)

---

## Stage 1, first pull request: one `Transport` per field

### Task 0: Fixtures from the code as it is

**Files:**
- Create: `tests/golden/make_transport.py`, `tests/golden/transport.npz`, `tests/test_transport_golden.py`

**Interfaces:**
- Produces: `CASES: dict[str, Callable[[], dict[str, np.ndarray]]]` in `make_transport.py`, each one state after three steps of a model, configured with **old names**.

- [ ] **Step 1:** Write `make_transport.py` in the manner of `make_air_column.py`. Three tracers (a sharp 0/1 field, its complement, random numbers) in every case: the box with `limiter=None`, `"monotone"` and the default, with `tracer_positive` off and on, explicit and with `n_acoustic=4`; the Boussinesq box, moist, with limiter None, "monotone" and "positive"; `SWParams` nonlinear with both `tracer_positive`; the shallow-water sphere likewise; the hydrostatic sphere with two waters, limiter None, the default and `"colella_sekora"`, and both `polar_filter`s. Use the smallest shapes of the existing `random_state` helpers. It never overwrites a file.
- [ ] **Step 2:** Generate the fixture at the branch's present commit, before any other edit. Expected: below 1 MB.
- [ ] **Step 3:** Write `test_transport_golden.py`: every case within 1e-12 of the maximum of each field. Run it: PASS.
- [ ] **Step 4:** In the same run save the outputs to a scratch folder for `np.array_equal` comparisons on this machine in Tasks 2 to 5.
- [ ] **Step 5:** Commit: `test(golden): three steps of every model with tracers and limiters`.

### Task 1: `Transport` and the handling of old names

**Files:**
- Modify: `climt_fv/transport.py`, `climt_fv/__init__.py`, `tests/test_layers.py` (new core module), `AGENTS.md` (core list; "One of each": how a field is carried → `climt_fv.transport.Transport`)
- Create: `climt_fv/_transport_options.py`, `tests/test_transport_options.py`

**Interfaces:**
- Produces, in `climt_fv.transport` and at the top level:

```python
@dataclass(frozen=True)
class Transport:
    scheme: str = "upwind3"
    limiter: str | None = "monotone"
    positive: bool = field(default=False, kw_only=True)     # keyword only, because `vertical` will come before it

BOUNDED = Transport()
SMOOTH = Transport("upwind3", "colella_sekora")
UNLIMITED = Transport("upwind3", None)
```

- Produces, in `climt_fv._transport_options`:

```python
NOT_GIVEN       # default of every old option; repr says "old name: read config.entropy, .water, .tracers";
                # bool(), iter() and == raise TypeError with the same words
def settle(config, defaults: dict[str, Transport], allowed: dict[str, Allowed], old: dict[str, tuple], stacklevel=4)
    # old[name] = (value, edit), edit(fields: dict[str, Transport], value) -> dict[str, Transport]
class Allowed(NamedTuple):
    schemes: tuple
    limiters: tuple
    positive: bool
    instead: str        # what to use where positive is refused
```

`settle` takes the fields of `config` named in `defaults` (None is "not given"), refuses the mixture described above, fills in defaults, applies the edits of the old options that are given in the order of `old`, warns once, checks every field against `allowed`, and sets the fields. It is the only place that does any of this.

- [ ] **Step 1: Write the failing tests** `tests/test_transport_options.py`, with a toy configuration of two fields:

```python
def test_a_transport_is_hashable_and_names_what_it_refuses():
    assert hash(Transport()) == hash(BOUNDED) and Transport() == BOUNDED
    for wrong, words in ((dict(scheme="upwind7"), "scheme must be one of"), (dict(scheme="weno5js"), "eps.*weno5z"),
                         (dict(limiter="lin"), "limiter must be one of"), (dict(positive=1), "positive must be True or False")):
        with pytest.raises(ValueError, match=words):
            Transport(**wrong)

def test_an_old_name_edits_and_warns_with_the_new_line():
    with pytest.warns(DeprecationWarning, match=r"entropy=Transport\('upwind5', 'colella_sekora'\)"):
        old = Toy(scheme="upwind5")
    assert old == Toy(entropy=Transport("upwind5", "colella_sekora"), water=Transport("upwind5"))

def test_replace_with_an_old_name_keeps_the_rest():
    config = Toy(entropy=UNLIMITED, water=Transport("upwind5", positive=True))
    with pytest.warns(DeprecationWarning):
        assert replace(config, scheme="centred2").water == Transport("centred2", positive=True)

def test_an_old_name_beside_a_new_one_is_refused():
    with pytest.raises(ValueError, match="scheme.*water"):
        Toy(water=BOUNDED, scheme="upwind5")

def test_reading_an_old_name_does_not_pass_for_a_value():
    with pytest.raises(TypeError, match="config.entropy"):
        Toy().limiter == "monotone"
```

- [ ] **Step 2:** Run them: FAIL, no `Transport`.
- [ ] **Step 3:** Implement. `Transport.__repr__` prints the shortest call that makes it, `Transport('upwind5', None)`, because the warning shows it.
- [ ] **Step 4:** Run them and `tests/test_layers.py`: PASS.
- [ ] **Step 5:** Commit: `feat(transport): one object that says how a field is carried`.

### Task 2: The compressible box

**Files:**
- Modify: `climt_fv/dycore/config.py`, `climt_fv/dycore/motion.py`, `climt_fv/dycore/model.py`, `climt_fv/benard/box.py`, `climt_fv/benard/cases.py`, `scripts/experiments/benard_equilibrium.py`, `scripts/experiments/dycore_schemes.py`
- Test: `tests/test_transport_options.py`; the lines of `test_dycore_lattice.py`, `test_dycore_motion.py`, `test_benard_box_cases.py` and `test_benard_equilibrium_script.py` that read old names

**Interfaces:**
- Consumes: Task 1.
- Produces: `DycoreConfig.entropy=SMOOTH`, `.water=BOUNDED`, `.momentum=UNLIMITED`, `.tracers=BOUNDED`, appended after today's fields. `scalar_scheme`, `momentum_scheme`, `limiter`, `tracer_limiter`, `tracer_positive` become `InitVar`s **in their present positions**, since `DycoreConfig(shape, spacing, "squares", True, "centred2", "centred2")` is in use. `config.limiters` is removed.
- Produces: `motion._transport(total, mass, fluxes, config, transport, depth=None, *, positive_ends=False)`.

- [ ] **Step 1: Write the failing tests:**

```python
@pytest.mark.parametrize("old, new", [
    (dict(scalar_scheme="upwind5"), dict(entropy=Transport("upwind5", "colella_sekora"), water=Transport("upwind5"),
                                         tracers=Transport("upwind5"))),
    (dict(momentum_scheme="centred2"), dict(momentum=Transport("centred2", None))),
    (dict(limiter=None), dict(entropy=UNLIMITED, water=UNLIMITED)),
    (dict(limiter=[None, "monotone"]), dict(entropy=UNLIMITED)),
    (dict(tracer_limiter=None, tracer_positive=True), dict(tracers=Transport("upwind3", None, positive=True)))])
def test_old_names_of_the_box_are_the_new_ones(old, new):
    with pytest.warns(DeprecationWarning):
        assert DycoreConfig((6, 1, 8), 1e3, **old) == DycoreConfig((6, 1, 8), 1e3, **new)
```

and: `positive=True` is refused for `entropy`, `water` ("the box cannot cut water yet") and `momentum`; `momentum=BOUNDED` is refused; `replace(config, hydrostatic=True)` neither warns nor changes a choice; entropy, water and tracers with three different schemes each get the rate that a run with that scheme for all gives them.

- [ ] **Step 2:** Run them: FAIL.
- [ ] **Step 3:** Implement. `cases.compressible_box`, `thin_layer`, `moist_bubble` and `pauluis_held` keep their `scheme` and `limiter` arguments and build `Transport` objects. `max_stable_dt` stays: the box's limit is set by sound, or by sound over the sub-steps, and does not depend on the scheme.
- [ ] **Step 4:** Run the new tests, `test_transport_golden.py`, `test_golden.py` and the four edited files: PASS. Compare with Task 0's scratch outputs: `np.array_equal` everywhere.
- [ ] **Step 5:** Commit: `feat(dycore): the box takes a Transport for each field`.

### Task 3: The Boussinesq box

**Files:**
- Modify: `climt_fv/benard/config.py`, `climt_fv/benard/boussinesq.py`, `climt_fv/benard/cases.py`, `scripts/experiments/benard_stress_test.py`
- Test: `tests/test_transport_options.py`, `tests/test_benard_tracers.py`

**Interfaces:**
- Produces: `BoussinesqConfig.b=UNLIMITED`, `.q=UNLIMITED`, `.momentum=UNLIMITED`, `.tracers=BOUNDED`; old names as in Task 2. The old `limiter="positive"` becomes `b=Transport(s, None), q=Transport(s, "positive")`, which is what it did.

- [ ] **Step 1: Write the failing tests:** old names against new ones as in Task 2, with the row for `limiter="positive"`; `b=Transport("upwind3", "positive")` is refused; tracers with `SMOOTH` keep their total to 1e-12 and a uniform one stays uniform over 5 steps; `max_stable_dt` with `tracers=Transport("centred6")` and all else "upwind3" equals that with "centred6" for all.
- [ ] **Step 2:** Run them: FAIL.
- [ ] **Step 3:** Implement. `_step_limits` takes the smallest limit over b, momentum, tracers and, if `moist`, q.
- [ ] **Step 4:** Run the new tests, `test_transport_golden.py`, and `test_benard_dry.py`, `test_benard_moist.py`, `test_benard_walls.py` without their slow ones: PASS. `np.array_equal` with Task 0.
- [ ] **Step 5:** Commit: `feat(benard): the Boussinesq box takes a Transport for each field`.

### Task 4: Both shallow-water models

**Files:**
- Modify: `climt_fv/shallow_water/params.py`, `climt_fv/shallow_water/model.py`, `climt_fv/shallow_water/sphere.py`
- Test: `tests/test_transport_options.py`

**Interfaces:**
- Produces: `SWParams.tracers=BOUNDED` and `shallow_water.sphere.SphereConfig.tracers=BOUNDED`. With one field a mixture of old and new cannot be told from `replace`, so there the old option edits it.

- [ ] **Step 1: Write the failing tests:** old names against new ones; the sphere's `max_stable_dt` follows `config.tracers.scheme` and only if the state has tracers.
- [ ] **Step 2:** Run them: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the new tests, `test_transport_golden.py`, `test_sw_tracers.py`: PASS. `np.array_equal` with Task 0.
- [ ] **Step 5:** Commit: `feat(shallow_water): both models take a Transport for their tracers`.

### Task 5: The hydrostatic sphere

**Files:**
- Modify: `climt_fv/dycore/sphere.py`
- Test: `tests/test_transport_options.py`; the lines of `test_dycore_sphere.py` and `test_dycore_sphere_cases.py` that read old names

**Interfaces:**
- Produces: `SphereConfig.entropy=UNLIMITED`, `.water=replace(BOUNDED, positive=True)`, `.tracers=BOUNDED`. The old `limiter=(a, b)` sets `water.positive = b is not None`. The cut of `tendency` and the rounding of `step` depend on `config.water.positive` and no longer on the limiter.

- [ ] **Step 1: Write the failing tests:** old names against new ones, including `limiter="monotone"` → `water=Transport(positive=True)` and `replace(SphereConfig(4, 8), limiter=None).water == UNLIMITED`; `water=Transport("upwind3", None, positive=True)` keeps two waters with dry cells at or above 0 over 20 steps in the wind of `random_state`, for both `polar_filter`s, and the energy of `tendency` still closes to the bound of the present test; `max_stable_dt` takes the smallest `COURANT` of entropy, of water if there is any, and of tracers if there are any.
- [ ] **Step 2:** Run them: FAIL.
- [ ] **Step 3:** Implement. First `git fetch` and look whether `feature/sphere-sources` is in main; if so, merge main. With its sources, `room` and `tracer_room` stay lowered by what the sources take, `room + min(source, 0)`, for every field that is cut, and `test_sources_that_take_everything_leave_nothing_below_zero` in `tests/test_dycore_sphere_sources.py` moves to the new names.
- [ ] **Step 4:** Run the new tests, `test_transport_golden.py`, `test_dycore_sphere.py` without its slow ones: PASS. `np.array_equal` with Task 0.
- [ ] **Step 5:** Commit: `feat(dycore): the hydrostatic sphere takes a Transport for each field`.

### Task 6: Documents and the first pull request

**Files:**
- Modify: `HISTORY.rst`, `docs/dycore_box.md`, `docs/dycore_sphere.md`, `docs/shallow_water_sphere.md`, `docs/benard_hierarchy.md`, docstrings of the five configurations
- Test: `tests/test_transport_options.py`

- [ ] **Step 1: Write the test** `test_the_library_uses_no_old_names`: with `warnings.simplefilter("error", DeprecationWarning)` every function of the four `cases` modules makes its configuration, and `make` of the two scripts' configurations does too.
- [ ] **Step 2:** Documents: the table of old and new names, once, in `docs/dycore_box.md`; the other pages link to it. `HISTORY.rst`: Added, `Transport` and the ready-made ones; Deprecated, the old names, that they can be given but no longer read, and that `config.limiters` is gone.
- [ ] **Step 3:** Run every code block of the edited pages, flake8, and the new tests: PASS.
- [ ] **Step 4:** Commit, push, start all tests on GitHub (`gh workflow run tests.yml --ref feature/transport-options`), fix what fails, ask Joy about the pull request.

---

## Stage 2, second pull request: a choice for each tracer (closes issue 120)

### Task 7: Groups of tracers

**Files:**
- Modify: `climt_fv/tracers.py`, `climt_fv/_transport_options.py`, the five configurations, `dycore/motion.py`, `dycore/model.py`, `benard/boussinesq.py`, `shallow_water/model.py`, `shallow_water/sphere.py`, `dycore/sphere.py` (last)
- Test: `tests/test_tracers.py`, `tests/tracer_promises.py` and the five modules that use it

**Interfaces:**
- Produces, in `climt_fv.tracers`:

```python
def by_choice(function, transports, tracers, *more):
    """``function(transport, group, *partners)`` for every group of tracers with equal ``transports``; the arrays, or
    tuples of arrays, that it returns are put back in the order of ``tracers``. One ``Transport``, or a tuple of equal
    ones, is one call with ``tracers`` itself. No tracers: ``tracers`` comes back."""

def prepared(tracers, shape, *, positive=False)     # positive: one bool for all, or a tuple with one for each
```

- `config.tracers` is a `Transport` or a tuple with one for each tracer (a list becomes a tuple). A tuple of another length than the number of tracers is a ValueError in `run`, `step` and `tendency`. An old tracer option edits every entry.

- [ ] **Step 1: Write the failing tests.** In `tracer_promises.py`, and called for all five models in NumPy and in JAX:

```python
def each_as_alone(model, choices=(SMOOTH, BOUNDED, SMOOTH, UNLIMITED, replace(BOUNDED, positive=True)), steps=5):
    """Tracers with different choices each get what they get when all share it."""
    # exact in NumPy, TOLERANCE in JAX, as ``_same`` does
```

In `test_tracers.py`: `by_choice` returns the order of the input for the choices `a b a c`; one choice and a tuple of equal ones give the same bits; a wrong length names both numbers. For each model: a tracer that starts below 0 is refused only if its own `Transport` has `positive=True`; the one without it is not cut. Compile cost: the jaxpr of one step with 20 tracers of two kinds has less than twice the equations of that with one (counted, since timing on shared machines is not reliable).

- [ ] **Step 2:** Run them: FAIL.
- [ ] **Step 3:** Implement. `by_choice` goes around the existing `each` or stacked calls. The cut and `without_rounding` go through `by_choice` too and do nothing for a group without `positive`; `room` is passed whenever any tracer has it. On the hydrostatic sphere this includes the rounding at the end of a `step` with sources, which acts on all tracers in `feature/sphere-sources`. The step limits of the Boussinesq box and of both spheres take the smallest over the tuple.
- [ ] **Step 4:** Run the new tests of each model and `test_transport_golden.py`: PASS. `np.array_equal` with Task 0.
- [ ] **Step 5:** Commit after each model, the hydrostatic sphere last.

### Task 8: Documents and the second pull request

- [ ] **Step 1:** `HISTORY.rst`; in `docs/dycore_box.md` an example with an anomaly (`UNLIMITED`) and a tag (`BOUNDED`) in one run; in the design, the two departures above.
- [ ] **Step 2:** Run the code blocks, flake8, push, all tests on GitHub, then ask Joy about the pull request, "Closes #120".

## What comes after

- **Stage 3** needs measurements before its plan: "lin" at the ends of a column beside the ground, and the order of the cut and the energy count for water in the box with sub-steps (issue 45).
- **Stage 4** needs a short design first (issues 157 and 121).
- Removing the old names, and moving the tests off them, is one more pull request after the next release: open an issue when stage 1 is merged.
