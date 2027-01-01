# Elliptic solve: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** solve a x − ∇·(c ∇x) = r on a Cartesian C grid with coasts, for the implicit free surface (a = 1) or rigid lid (a = 0) of an ocean.

**Architecture:** one module, `climt_fv/elliptic.py`, in the models layer on top of `cgrid`. Conjugate gradients, preconditioned by one multigrid V-cycle whose coarse cells are 2 × 2 blocks; under JAX inside `lax.custom_linear_solve`, so that a gradient costs one more solve.

**Tech Stack:** Python ≥ 3.11, NumPy, optional JAX, pytest.

**Spec:** climt-aronnax, `docs/superpowers/specs/2026-12-30-climt-aronnax-design.md`, §4.2, §5.2 ("Surface", "Solver"), §6 task 6.

**Why this preconditioner.** A prototype on random coasts and rough depths, conductance/a ≈ 50 in the middle, to a residual of 10⁻¹⁰:

| Cells | a | Jacobi | V(2,2) |
|---|---|---|---|
| 32 × 40 | 1 / 0 | 184 / 246 | 14 / 18 |
| 96 × 120, three basins | 1 / 0 | 241 / 735 | 11 / 21 |
| 192 × 240 | 1 / 0 | 256 / 1542 | 11 / 23 |

Halving the conductances on every coarser level matters: without that the iterations grow with the grid.

## Global Constraints

- `AGENTS.md` holds: imports point down only; `import climt_fv` loads NumPy only; no new dependency (no scipy); one source for NumPy and JAX, no in-place writes; no physical constants in a kernel.
- Cartesian metrics only; a grid with poles is refused.
- Land values never matter, and the result on land is 0.
- Nothing that exists changes.
- Lines at most 120 characters, flake8 clean. Public names go into `HISTORY.rst`, under Unreleased. The table "One of each" and the list of models modules in `AGENTS.md` get the new module.

## Review Focus

- A right-hand side of zeros: the answer is 0, not NaN (Task 1).
- Basins of one cell, and wet cells whose four conductances are all 0, with a = 0: 0 there, no NaN (Task 1).
- Odd numbers of cells, one row or one column, periodic or not (Task 1).
- a = 0 with a right-hand side whose sum over a basin is not 0: its mean is taken out, and the docstring says so (Task 1).
- Gradients where the right-hand side is 0, and with respect to c on closed faces: finite (Task 2).

---

### Task 1: The solver

**Files:** create `climt_fv/elliptic.py`, `tests/test_elliptic.py`; modify `HISTORY.rst`, `AGENTS.md`.

**Interfaces:**
- Consumes: `cgrid.CGridMetrics`, `close_faces`, `grad_to_faces`, `divergence`.
- Produces:
  - `basins(shape, m) -> labels`: an integer NumPy array (ny, nx), −1 on land and 0, 1, … for the cells that open faces connect, periodic axes included; `m` the metrics, with or without a mask.
  - `solve(r, a, cu, cv, m, *, basins=None, guess=None, tol=1e-10, max_iterations=200) -> Solution(x, iterations, residual)`. `r`, `x`, `guess` at centres (ny, nx); `cu`, `cv` ≥ 0 on the faces as in `cgrid`, whatever they hold on closed ones; `a` ≥ 0 a plain number, not traced. `residual` is |r − A x| over |r| in the 2-norm, after the mean of each basin is out of r if a = 0, and 0 for r = 0, also where no more than 1e-14 |r| is left without the means. It stops at `residual` ≤ `tol` or after `max_iterations`, and then does not raise: the caller sees `residual`.
  - With a = 0 the system has one free constant for each basin: `basins` is needed (ValueError without), the mean of r over each basin is taken out, and x has the mean 0 in each.

**The method.** In conductances, G_u = c_u dy/dx and G_v = c_v dx/dy, the system times the cell area is

    a·area x_i + Σ_faces G (x_i − x_neighbour) = area r_i

With the first face of an axis that is not periodic set to 0 and its last one left out, every axis can be treated as periodic with as many faces as cells. A coarse cell is a 2 × 2 block (the last one smaller for an odd number): its a·area is the sum of the four, and the conductance between two blocks is the sum over the faces between them, **divided by 2**. A periodic axis of one cell has a face with itself, which counts as 0. Coarsen until no axis has more than 2 cells.

V-cycle on a level, from 0: two sweeps of damped Jacobi (0.8), the residual summed over the blocks, the coarse level, its result added to every cell of the block, two sweeps. The coarsest level: 20 sweeps. The same number of sweeps before and after keeps the preconditioner symmetric, which conjugate gradients need. Where a diagonal is 0 the sweep gives 0. With a = 0 the mean of each basin is taken out of r and of every preconditioned residual.

The prototype, for the method only and not its style: `/private/tmp/claude-501/s/736456188745/scratchpad/prototype_multigrid.py`.

- [ ] **Step 1: Write the failing tests** in `tests/test_elliptic.py`. `system(shape, periodic, land, a, seed)` makes a random mask (`land` the share of land), c = 1e8·(1 + uniform(0, 1)) m² on spacings (1.5e4, 2e4) m, and a random r.
  - `test_it_solves_the_system_of_the_operators`: for shapes (16, 16), (13, 18), (7, 1), (1, 9), all four topologies, land 0 and 0.3, a = 1 and 0: |a x − `cgrid.divergence`(c·`grad_to_faces`(x)) − r| ≤ 1e-9 |r| at sea (r less its basin means for a = 0), x = 0 on land, `residual` ≤ 1e-10.
  - `test_it_agrees_with_a_dense_matrix`: 9 × 11, land 0.3, a = 1: `numpy.linalg.solve` of the matrix made column by column from `cgrid`, rtol 1e-8 of the maximum.
  - `test_a_manufactured_solution_at_second_order`: unit square with walls, x = cos πX cos 2πY, c = 1 + XY/2, a = 1, r from the continuous equation: errors on 32², 64², 128², ratios within 3.7 to 4.3.
  - `test_two_basins_under_a_lid`: land in one column cuts a box with walls in two; a = 0; r has the mean 1 in one basin and −2 in the other besides noise: each basin equals, to 1e-8, the solution of its half alone; mean of x in each below 1e-10 of its maximum.
  - `test_the_basins_of_a_mask`: a ring across the periodic edge is one basin; two cells that touch at a corner are two; a grid without a mask is one; land is −1.
  - `test_the_iterations_hardly_grow_with_the_grid`: 32², 64², 128², 256² with coasts from smoothed noise, 30 % land, and a conductance 50 times a·area: at most 20 iterations for a = 1 and 35 for a = 0. The noise gets round((n/24)²/0.4) 5-point means, so that the coasts keep their shape as the grid is refined.
  - `test_coasts_as_rough_as_the_grid_take_more`: the same with 4 means at every size: at most 40 and 80 (measured: up to 34 and 69 over ten seeds and 3 to 5 means). A W-cycle halves these but takes seven times as long.
  - `test_cases_without_anything_to_solve`: r = 0; a mask of isolated cells with a = 0; c = 0 with a = 1 (x = r) and with a = 0 (x = 0): warnings as errors.
  - `test_land_does_not_matter`: r, guess, and c on closed faces set to 1e9 on land: bit for bit the same.
  - `test_what_it_refuses`: wrong shapes, a < 0, a = 0 without `basins`, metrics with poles: ValueError that names the argument.
  - `test_a_good_guess_saves_iterations`: with the solution as the guess 0 iterations; the answer to 1e-9 the same.
- [ ] **Step 2: Run them; expected: FAIL (no module).**
- [ ] **Step 3: Implement.** `basins` without scipy: union–find over the open faces, or labels spread until nothing changes with pointer jumping; 256² cells in under a second. If a limit on the iterations is missed, report the numbers; do not raise the limit.
- [ ] **Step 4: Run `tests/test_elliptic.py`, `tests/test_import*`, `tests/test_cgrid.py`, flake8; expected: PASS. Commit** `feat: climt_fv.elliptic, a solve with coasts and variable coefficients`.

### Task 2: JAX and gradients

**Files:** modify `climt_fv/elliptic.py`; create `tests/test_elliptic_jax.py`.

**Interfaces:** the same `solve`, with a JAX array among r, cu, cv or guess. `iterations` and `residual` are returned under JAX too (`has_aux`) and have no gradient. The loop is `lax.while_loop` inside `lax.custom_linear_solve(..., symmetric=True)`.

- [ ] **Step 1: Write the failing tests**, marked `jax` as in `tests/test_cgrid_jax.py`:
  - `test_it_agrees_with_numpy`: the cases of `test_it_solves_the_system_of_the_operators` with land 0.3, rtol 1e-9 of the maximum, and the same number of iterations to within 1.
  - `test_the_gradient_matches_finite_differences`: of Σ w x² with random w, with respect to r, cu and cv, along one random direction each, a = 1 and 0, rel 1e-5 with tol 1e-13; `jax.jvp` the same.
  - `test_gradients_are_finite_where_nothing_flows`: r = 0, and c = 0 on some open faces.
  - `test_it_runs_under_jit_and_vmap`: over four right-hand sides, equal to one at a time, rtol 1e-9.
- [ ] **Step 2: Run them; expected: FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run both test files, `tests/test_import*`, flake8; expected: PASS. Commit** `feat: the elliptic solve under JAX`.
