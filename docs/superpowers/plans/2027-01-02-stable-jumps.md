# Stable Jumps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** What a layered ocean needs from climt-fv for fluxes that can only take energy: a high-order jump that keeps its sign, a scheme made of it, velocities that go upwind in films, and the share that is left of a flux that was cut.

**Architecture:** Four small additions to modules that exist. Nothing that exists changes its numbers. climt-aronnax uses them in its own plan (`2027-01-02-stable-transport.md` there).

**Tech Stack:** Python 3.11 to 3.15, NumPy, optional JAX.

**Spec:** the derivation is `B.md` ("The choices", "B2, the revision") in `/Users/joymonteiro/github/climt-aronnax-b-n-layers/docs/superpowers/specs/evidence/2027-01-01-transport-designs/`; the trial code is `design_b.py` there (`stable_jump`, `edge_pairs`).

## Global Constraints

- `AGENTS.md` holds. Core imports no model; one source for NumPy and JAX; `import climt_fv` loads NumPy only.
- Results of everything that exists stay the same to the last bit, NumPy and JAX.
- Lines up to 120 characters; docstrings in plain short sentences, with units; British spelling as in the repository.
- Gradients by JAX are finite wherever the values are, also where h or a flux is 0.
- Commits and texts name things in words, not by task numbers.

## Review Focus

- A scheme name that is new in `SCHEMES` reaches every model whose options list them all: each either works with it or refuses it with a clear error.
- A periodic axis of 1, 2 or 3 cells: the jump must not read beyond what is there, or must be refused as the other schemes are.
- A cell with closed faces on both sides, and a channel one cell wide.
- `thin` = 0 for a layer without any water: no 0/0, no NaN in the gradient.
- Single precision input is taken to float64 as `namespace` does elsewhere.

---

### Task 1: The jump, the scheme, the film and the share of a cut

**Files:** Modify `climt_fv/reconstruct.py`, `climt_fv/momentum.py`, `climt_fv/positivity.py`, `climt_fv/__init__.py`, `HISTORY.rst`, `README.md` (only if it lists the schemes). Test: `tests/test_momentum.py`, `tests/test_momentum_jax.py`, and the files that test `reconstruct` and `positivity`.

**Interfaces, produces:**
- `reconstruct.stable_jump(jump, is_open, *, axis)`, exported as `climt_fv.stable_jump`. `jump` has the plain differences x on the faces along `axis`, `is_open` (bool, may be traced, broadcasts to `jump`) which faces are open. Result `clip((6 x_0 − 4 (x_−1 + x_1) + x_−2 + x_2)/30, min(x_0, 0), max(x_0, 0))`. A difference at or beyond a closed face counts as the last one before it. On an axis with walls the end faces are closed, so wrapping round is harmless; say so.
- the scheme `"stable2"` in `reconstruct.SCHEMES`: upwind of a flux the value at a face is the mean of the two cells less half the stable jump, `½ (q_i + q_{i+1}) ∓ ½ J(Δq)`. Order 2 at most, dissipation of fifth order. With `open_cells` the jump treats closed faces as above. So `Transport("stable2", None)` is valid.
- `momentum_tendency(u, v, U, V, m, transport, *, h=None, dt=None, thin=None)`: `thin`, m, broadcasts to h and needs `h`. A cell whose h̄ is below `thin` takes its edge values towards its own velocity: what `value − own` is multiplied by is also multiplied by min(1, h̄/thin), that of the cell upwind. Where `thin` is 0 or less the factor is 1. `None` changes nothing.
- `positivity.outflow_shares(tracer_mass, fluxes, dt, *, axes, periodic)`: the factor on each face by which `renormalise_outflow` multiplies the flux, 1 where the flux is 0. The two share their code.

- [ ] **Step 1: failing tests**
  - `test_the_stable_jump_has_the_sign_of_the_plain_one_and_is_no_larger`: random fields, random closed faces, periodic and not: `J·x ≥ 0`, `|J| ≤ |x|`.
  - `test_the_stable_jump_is_of_fifth_order`: on a sine, the largest |J| where the clip is off falls by 2⁵ per halving, within 10 %; grid noise (±1) gives 16/30 of the plain jump.
  - `test_nothing_beyond_a_closed_face_counts`: changing values beyond it changes no open face's J or edge value.
  - `test_stable2_only_takes_kinetic_energy`: `Σ (u·rate_of(h̄u) − ½u²·rate_of(h̄))` over the faces, with `momentum_tendency(..., Transport("stable2", None))`, is ≤ 1e-14 of the sum of sizes, for random fluxes and velocities, with and without coasts, boxes and channels; and equals `−Σ ½|F̂| J(Δu)Δu` to 1e-13 on an open grid.
  - `test_in_a_film_the_velocity_goes_upwind`: `thin` huge gives the numbers of `"upwind1"`, `thin` = 0 and `None` the same as before bit for bit, in between the sign of the energy stays.
  - `test_the_shares_of_a_cut`: `flux * outflow_shares(...)` equals `renormalise_outflow(...)` bit for bit, with cells that are empty; 1 where the flux is 0.
  - JAX: all of it equals NumPy to 1e-13; `grad` by the field, h, `thin` and the fluxes finite, with h and fluxes of 0.
- [ ] **Step 2:** run them, see them fail for the right reason.
- [ ] **Step 3:** implement. Find every place that lists or loops over `SCHEMES` (`git grep -n SCHEMES`): a model either passes its tests with "stable2" or its list leaves it out, as the Review Focus says. Tell in the report what you found for each.
- [ ] **Step 4:** the whole fast suite in parallel (`/private/tmp/claude-501/s/736456188745/scratchpad/ptest.sh $PWD $PWD 4 -m "not slow" tests`, about 12 minutes, run it in the background) and flake8 as CI has it.
- [ ] **Step 5:** commit `feat: a stable jump, the scheme "stable2", and velocities that go upwind in films`.
