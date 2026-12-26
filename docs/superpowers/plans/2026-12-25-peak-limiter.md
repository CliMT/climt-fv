# A limiter for each tracer: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `limiter="colella_sekora"`, which spares smooth peaks, and a limiter chosen for each tracer, in the transport and in the dycore.

**Architecture:** One new element-wise function and a branch for tuples in `climt_fv/limiters.py`; `transport.py` only checks the shapes. The dycore passes one name for entropy and one for water. The validation suite and a dycore script can run with another limiter and scheme.

**Tech stack:** NumPy, optional JAX, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-peak-limiter-design.md`. Prototype: `docs/superpowers/specs/evidence/2026-12-25-peak-limiter/limiters_tried.py`.

## Global constraints

- No default changes. Present names give bit for bit what they gave.
- `import climt_fv` imports NumPy only. Kernels use `namespace(...)` and "safe" `where`: both branches finite.
- Validation: pass marks do not change, failures stay red, no `xfail`.
- Long runs (validation beyond `validation_quick`, the dycore study beyond one minute) start only when Joy says that the machine is free.
- flake8, 120 characters: `climt_fv validation tests examples scripts`. Public changes go in `HISTORY.rst`.
- Work reaches `main` by pull request. Tasks 1 to 3 are one, tasks 4 and 5 another.

## Review focus

1. A tuple with a `q` that has no tracer axis: `ValueError`, not one limiter for each row. Task 2.
2. A tuple as long as the number of rows or levels by chance: still refused. Task 2.
3. A list in place of a tuple, as read from JSON: works in `transport`, and becomes a tuple in `DycoreConfig`, which must stay hashable. Tasks 2 and 4.
4. Constant rows and rows of zeros under `jax.grad` with the new limiter: finite. Task 1.
5. Records of two limiters in one results file: the report must not mix them. Task 3.

---

### Task 1: the new limiter

**Files:** modify `climt_fv/limiters.py`; tests `tests/test_limiters.py`, `tests/test_limiters_jax.py`, `tests/test_walls.py`; reference `tests/reference/limiters.py`.

**Interfaces:** produces `limiters.COLELLA_SEKORA_C = 1.25`; `limiters.colella_sekora(q, qL, qR, *, axis=-1) -> (qL, qR)`, `q` padded by `HALO`; `apply_limiter(..., "colella_sekora")`.

- [ ] **Step 1: failing tests.** In `tests/reference/limiters.py` write `colella_sekora_ref(q, qL, qR)` for one row as a loop over cells with `if`, from the three steps of the spec's "The new limiter" and not from the prototype. In `tests/test_limiters.py`:

```python
def _limited(q, scheme="centred4"):
    return L.apply_limiter(q, *edge_pairs(q, scheme), "colella_sekora")

def test_colella_sekora_matches_reference():      # noise, blocks of 4 equal cells and a sine; each row 40 + 2 HALO
    for q in rows:
        for a, b in zip(L.colella_sekora(q, *edge_pairs(q, "centred4")), R.colella_sekora_ref(q, *edge_pairs(q, "centred4"))):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)

def test_colella_sekora_leaves_a_smooth_peak_alone():       # q = cos(2 pi x / 32), 32 cells, periodic halo
    np.testing.assert_allclose(_limited(q), edge_pairs(q, "centred4"), rtol=0, atol=1e-15)
    assert not np.allclose(L.apply_limiter(q, *edge_pairs(q, "centred4"), "monotone"), edge_pairs(q, "centred4"), atol=1e-3)

def test_colella_sekora_treats_linear_functions_alike():    # noise
    np.testing.assert_allclose(_limited(3 - 2 * q), 3 - 2 * np.stack(_limited(q)), rtol=0, atol=1e-13)

def test_colella_sekora_beside_a_jump():                    # 8 zeros, 8 ones, and the mirror image
    qL, qR = _limited(q)
    assert np.array_equal(qL, q[HALO:-HALO]) and np.array_equal(qR, q[HALO:-HALO])

def test_colella_sekora_is_third_order_at_a_peak():
    # cell means of sin, once around at Courant number 0.5 through swept_flux_courant, 32, 64 and 128 cells
    assert np.log2(error[0] / error[1]) > 2.8 and np.log2(error[1] / error[2]) > 2.8     # measured 3.12, 3.06
```

  Add `"colella_sekora"` to the parameters of `test_parity_apply` and `test_grad_finite_adversarial` (with a constant row of 0.3 as a third case), and to the limiters of `test_a_straight_line_is_exact_on_every_face` in `tests/test_walls.py`.
- [ ] **Step 2:** `pytest tests/test_limiters.py tests/test_limiters_jax.py tests/test_walls.py -q`. Expected: the new cases fail with "unknown limiter" or a missing attribute.
- [ ] **Step 3: implement**, following `colella_sekora` and `_smallest` of the prototype with `xp` in place of `np`. The docstring gives the source (arXiv:0903.4200, eqs. 27, 56 to 62, 69 to 75) and the spec's "What a user must know".
- [ ] **Step 4:** the same command passes. If the cosine peak or the straight line needs a looser tolerance, report the measured value; do not loosen it silently.
- [ ] **Step 5: commit** `feat(limiters): colella_sekora spares smooth peaks`.

### Task 2: a limiter for each tracer

**Files:** modify `climt_fv/limiters.py`, `climt_fv/transport.py`, `HISTORY.rst`; test `tests/test_limiter_per_tracer.py`, `tests/test_limiter_per_tracer_jax.py`.

**Interfaces:** `apply_limiter(q, qL, qR, limiter, *, axis=-1)` also takes a tuple or list of names, one for each index of `q`'s first axis. Every `limiter=` of `face_value`, `mol_tendency`, `mol_step`, `ffsl_sweep`, `vertical_ffsl` and `split_sweeps` passes it on.

- [ ] **Step 1: failing tests.** `NAMES = ("monotone", None, "colella_sekora", "positive", "monotone")`, five random tracers in [0, 1]:

```python
def test_each_tracer_gets_its_own_limiter(call):   # call: split_sweeps on a small LatLonGrid without and with a vertical
    q_all = call(q, limiter=NAMES)                 # flux, vertical_ffsl, face_value, mol_step with one, two and three axes
    for i, name in enumerate(NAMES):
        np.testing.assert_array_equal(q_all[i], call(q[i], limiter=name))

def test_one_name_repeated_is_that_name(call):
    np.testing.assert_array_equal(call(q, limiter=("monotone",) * 5), call(q, limiter="monotone"))

def test_a_list_works(call):
    np.testing.assert_array_equal(call(q, limiter=list(NAMES)), call(q, limiter=NAMES))

def test_a_family_is_not_touched_by_its_neighbour():       # X, 1 - X with "monotone" and a third tracer, 20 split_sweeps
    np.testing.assert_array_equal(three[:2], split_sweeps_of(q[:2], limiter="monotone"))
    np.testing.assert_allclose(three[0] + three[1], 1, rtol=1e-12)

@pytest.mark.parametrize("limiter, q", [(NAMES[:4], five_tracers), (NAMES, field_without_tracer_axis),
                                        (("monotone",) * nlat, field_without_tracer_axis), ((), five_tracers)])
def test_a_tuple_that_does_not_fit_is_refused(limiter, q):
    with pytest.raises(ValueError, match="limiter.*one name for each tracer"): ...

def test_an_unknown_name_in_a_tuple_is_refused():          # ("monotone", "minmod", ...)
    with pytest.raises(ValueError, match="unknown limiter 'minmod'"): ...
```

  JAX file: `jit` with the tuple as a static argument agrees with NumPy to 1e-12, and `grad` of the sum of squares is finite.
- [ ] **Step 2:** `pytest tests/test_limiter_per_tracer*.py -q`. Expected: fail with "unknown limiter (".
- [ ] **Step 3: implement.** In `apply_limiter`: the indices of each distinct name, one call for each name on that part, `xp.concatenate` and one index array to restore the order. In `transport.py`: `_check_limiter(limiter, q, ndim)` raises for a tuple or list unless `q.ndim == ndim + 1` and the lengths agree. `ndim` is `mass.ndim` in `ffsl_sweep` and the flux's number of dimensions in `face_value` and `mol_tendency`, whose `mass` may be the number 1. The air mass keeps `"positive"`.
- [ ] **Step 4:** the same command passes, and `pytest -m "not slow" -q` in parallel parts by file.
- [ ] **Step 5:** docstrings (tracers whose sum matters must share `"monotone"` or `None`; the code cannot check this) and `HISTORY.rst`, "Added", for tasks 1 and 2. Commit `feat(transport): a limiter for each tracer`.

### Task 3: another limiter in the validation suite

**Files:** modify `validation/run.py`, `validation/run3d.py`, `validation/cases/terminator.py`, `validation/report.py`, `validation/README.md`, `tests/validation/conftest.py` and the three files with `append_result`; tests `tests/validation/test_run.py`, `tests/validation/test_report.py`.

**Interfaces:** `run.SETTING = {"scheme": "centred4", "sp": "monotone", "un": "positive"}` replaces `SCHEME` and `LIMITERS` everywhere; `run.choose(scheme=None, limiter=None)` checks the names against `SCHEMES` and `apply_limiter`'s, and changes `"scheme"` and `"sp"`; `run.setting() -> {"scheme": ..., "limiter": ...}`, merged into every record; `report.build_report(records, name="", scheme="centred4", limiter="monotone")`.

- [ ] **Step 1: failing tests.** `choose(limiter="colella_sekora")` changes the field of a 5.7° run of the cosine bells and `choose()` does not; an unknown name raises `ValueError`; a record holds both names. In the report: a file with records of two settings gives the numbers of the one asked for only; a record without the two keys counts as `centred4` and `monotone`; the header names the setting; no matching record raises `ValueError`.
- [ ] **Step 2:** `pytest tests/validation -q`: the new tests fail.
- [ ] **Step 3: implement**, with `pytest --ours-limiter NAME --ours-scheme NAME` (read in `pytest_configure`) and `python -m validation.report FILES --limiter NAME --scheme NAME`. Reports of another setting are written to `<sha>-<limiter>-<scheme>.md`.
- [ ] **Step 4:** `pytest tests/validation -q` passes. The committed report comes out the same: `python -m validation.report` on copies of the three results files, `diff` with `validation/results/8a7a4d9.md`.
- [ ] **Step 5:** one short check against the prototype: the bars of 1a at 1°, CN 1.2 with `--ours-limiter colella_sekora` give ℓ₂ 0.008097 and ℓ∞ 0.01555 (about a minute; remove its record). README: the two options. Commit, push, pull request.

### Task 4: entropy and water apart in the dycore

First tell the session that works on `climt_fv/dycore`, and wait if it has open changes to `config.py` or `motion.py`.

**Files:** modify `climt_fv/dycore/config.py`, `climt_fv/dycore/motion.py`, `docs/dycore_box.md`, `HISTORY.rst`; tests `tests/test_dycore_lattice.py`, `tests/test_dycore_motion.py`, `tests/test_dycore_model.py`.

**Interfaces:** `DycoreConfig.limiter` is `None`, `"monotone"`, `"colella_sekora"` or a pair of these, (entropy, water); `DycoreConfig.limiters -> (entropy, water)`; `motion._transport(total, mass, fluxes, config, limiter)`.

- [ ] **Step 1: failing tests.** `limiters` of a single name is that name twice; a list becomes a tuple and the configuration stays hashable; three names, `("positive", None)` and `(None, "minmod")` raise `ValueError` matching "limiter". With `("colella_sekora", "monotone")` the rate of entropy equals bit for bit that of `limiter="colella_sekora"` and the rate of water that of `limiter="monotone"`. Add that pair to the configurations of `tests/test_dycore_motion.py`, whose budgets must close to the same bars, and `(None, "monotone")` to `test_the_limiter_keeps_a_step_of_water_within_its_bounds` with the bar of `"monotone"`.
- [ ] **Step 2:** `pytest tests/test_dycore_lattice.py tests/test_dycore_motion.py tests/test_dycore_model.py -q`: the new cases fail.
- [ ] **Step 3: implement.** The default stays `None`: no limiter for either.
- [ ] **Step 4:** `pytest tests/test_dycore*.py -m "not slow" -q` passes, in parallel parts by file.
- [ ] **Step 5:** in `docs/dycore_box.md`, "Water can become slightly negative", say what the pair is for; `HISTORY.rst`. Commit `feat(dycore): a limiter for entropy and one for water`.

### Task 5: what the edges and limiters do in the dycore

**Files:** create `scripts/experiments/dycore_schemes.py`; test `tests/test_dycore_schemes_script.py`.

**Interfaces:** `score(case, scheme, limiter, quick=False) -> dict`; command line `--case {wave,hill,front,bubble,noise} --scheme NAME --limiter NAME[,NAME] [--quick]`, one line of JSON each; `--table FILES` prints a markdown table. `scheme` sets the scalar and the momentum scheme.

| case | from | scores |
| --- | --- | --- |
| wave | `cases.slice.wave(20)` | rms errors of T′, u and w against `tests/reference/linear_waves.py`, as in `test_waves_converge` |
| hill | `hill(20)`, 3 h | largest wind |
| front | `density_current(200.)` and `(100.)`, 900 s | `front`, lowest θ′, largest Δθ between neighbouring cells |
| bubble | `bubble(125., humidity=.01)`, 1000 s | largest θ′, largest Δθ between neighbours, lowest and highest water less their start, change of `total_energy` |
| noise | 10 layers, the lowest split into 4, lid at 200 hPa, cells of 1 km, random winds of 1e-3 m/s, 12 h | largest wind each hour |

- [ ] **Step 1: failing test.** `score(case, "upwind3", None, quick=True)` returns finite scores under the names above for all five cases (a few steps each), and `score("front", "upwind3", None)["front"]` is the 15 479 m that the gate pins (marked `slow`).
- [ ] **Step 2 and 3:** see it fail, implement, see it pass in under a minute.
- [ ] **Step 4: commit, push, pull request.** The study itself, `upwind3` and `upwind5` with limiters `None`, `monotone,monotone` and `colella_sekora,monotone`, is 36 runs (the front at two spacings) and waits for Joy. Give the measured time of one run when asking. The table then goes into `docs/vertical_slice.md`, and Joy decides on the default.

## After the plan, when the machine is free

1. The CAM-FV comparison with `--ours-limiter colella_sekora`, all 2-D bars and test 3; up to 0.75° also with `--ours-scheme centred6`.
2. The 3-D runs that are waiting, with both limiters.
3. The dycore study of task 5.
