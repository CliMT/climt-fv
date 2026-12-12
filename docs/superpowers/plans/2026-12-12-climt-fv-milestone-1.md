# climt-fv Milestone 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first release of `climt_fv`. It provides finite-volume reconstructions, limiters, method-of-lines and flux-form semi-Lagrangian (FFSL) transport, RK3 integrators, and Cartesian and latitude–longitude grids. Together these carry GFS tracers positively and conservatively, on NumPy and on JAX.

**Architecture:** Every operation is 1-D along one axis of a halo-padded array:
1. a reconstruction gives each cell an edge pair (q_L, q_R);
2. limiters adjust that pair;
3. a flux evaluator turns it into face fluxes: upwind × mass flux for method of lines, or a swept-region integral for FFSL;
4. updates are in flux form.

On the sphere, 1-D FFSL sweeps are combined by mass-consistent splitting (Easter 1993). Grid modules supply halos, closed-face tables and metrics. All code is written once against an array namespace `xp` (numpy or jax.numpy).

**Tech Stack:** Python ≥ 3.10, NumPy (only runtime dependency), optional JAX (x64), pytest, setuptools.

**Spec:** `docs/superpowers/specs/2026-12-12-climt-fv-design.md`. Executors read both documents. Section numbers below (§…) refer to the spec.

## Global Constraints

- **Dependencies:**
  - Runtime: NumPy only. No scipy, no compiled extension. The wheel is `py3-none-any`.
  - JAX is an optional extra, `climt-fv[jax]` with `jax>=0.5`. JAX paths require `jax_enable_x64` and raise `JaxPrecisionError` otherwise. The library carries its own `require_x64` and never imports climt.
  - `import climt_fv` must not import `jax`, `scipy` or `numba`.
- **Packaging:** Python ≥ 3.10; setuptools ≥ 77 via `pyproject.toml`; licence as the SPDX string `license = "BSD-3-Clause"` with `license-files = ["LICENSE"]` (the TOML-table form is deprecated in setuptools 80); flat layout (`climt_fv/` at the repo root, as climt does).
- **Running things** (the `climt` env has setuptools 80.9, enough for the `setuptools>=77` build requirement):
  - Repo `~/github/climt-fv`, branch `feature/milestone-1` from `main`.
  - Run every command from the repo root with `conda run -n climt …`. That env has numpy 2.2, jax 0.5.3 and pytest 9. Don't `pip install` into it: pytest finds the package through `pythonpath = ["."]`.
- **JAX test files** start with:
  ```python
  jax = pytest.importorskip("jax")
  pytestmark = pytest.mark.jax
  jax.config.update("jax_enable_x64", True)
  ```
  They are named `tests/test_<topic>_jax.py`.
- **`xp` rules (§5.10):**
  - **Allowed:** arithmetic, `where`, `maximum`, `minimum`, `abs`, `floor`, `sqrt`, `concatenate`, `stack`, `pad`, `roll`, `take`, `take_along_axis`, `cumsum`, `moveaxis`, `reshape`, `sum`.
  - **Forbidden:** in-place assignment; boolean-mask indexing; Python `if`/`while` on array values; data-dependent shapes; `np.add.at` and other NumPy-only functions; float32.
  - **Safe `where`:** both branches must be finite for every input. Guard divisions before the `where`.
  - **Loops:** Python loops only over small static counts.
  - **No `jit`** inside the library.
- **Faces:** face k lies between cell k−1 and cell k on every axis. A bounded axis has n+1 faces (0 … n), and in milestone 1 faces 0 and n are walls carrying exactly zero flux. A periodic axis has n faces, with face 0 between cell n−1 and cell 0. `HALO = 3`.
- **Signs and units:**
  - Positive flux and positive Courant number point toward increasing index. A cell's net outflow is F_{i+1} − F_i.
  - Air mass per cell m = δp·A (Pa m²).
  - FFSL fluxes are amounts per step. Method-of-lines mass fluxes are per second.
- **Thresholds** are those of spec §8. Where a test asserts an order or a bound, record the measured value in a comment next to the threshold.

## Review Focus

1. **All-zero or exactly uniform fields** (a dry column, a tracer not yet emitted). They make 0/0 in `positive_parabola`'s scale factor and in WENO weights. Expected: values unchanged, gradients finite. Pinned in Task 3 `test_zero_and_constant_fields_finite` and Task 5 `test_zero_cell_stays_zero`.
2. **Odd nlon** (s2fft GL and MW have 2L−1 longitudes). Periodic padding and prefix-sum gathers must not assume an even row. Pinned in Task 9 (reference match with N = 13) and Task 11 `test_odd_nlon_supported`.
3. **Row order.** climt and s2fft arrays are north-first. The meridional Courant number in index direction must flip sign so the same physical flow gives mirrored results. Pinned in Task 11 `test_row_order_mirrors` and Task 12 `test_row_order_independent`.
4. **Halo cells beyond a closed face.** Their values must not reach any result. Pinned in Task 4 `test_halo_values_do_not_leak`.
5. **Courant numbers or mass fluxes the kernels can't handle:** |c| ≥ n, a sweep that empties a cell (crossed departure points), or more whole cells than `max_whole_cells`. On the NumPy path `ffsl_sweep` runs the check functions itself and raises rather than let garbage through. Under JAX the caller runs them on the host. Pinned in Task 9 `test_check_courant_raises`, Task 10 `test_check_mass_flux_raises` and `test_sweep_checks_on_numpy`, and Task 13 `test_vertical_whole_cell_bound_checked`.

## File Structure

| Path | Responsibility |
|---|---|
| `pyproject.toml`, `LICENSE`, `README.md`, `.gitignore` | Packaging, BSD-3 licence, usage, ignores (`build/`, `dist/`, `__pycache__/`, `*.egg-info/`) |
| `climt_fv/__init__.py` | Version, public re-exports; imports NumPy only |
| `climt_fv/_xp.py` | `namespace`, `is_jax_array`, `require_x64`, `JaxPrecisionError`, `tree_map` |
| `climt_fv/stencil.py` | `OpenCells`, closed-face → open-cell counts, per-cell and per-face half-widths |
| `climt_fv/reconstruct.py` | `HALO`, `edge_pairs` for every scheme, including order reduction |
| `climt_fv/limiters.py` | Parabola minimum, positive scaling, edge clipping, PPM monotone, `apply_limiter` |
| `climt_fv/flux.py` | `upwind_flux`, `flux_divergence`, `parabola_mean`, `swept_flux_courant`, `swept_flux_mass`, `check_courant`, `check_mass_flux` |
| `climt_fv/positivity.py` | Skamarock (2006) outflow renormalisation |
| `climt_fv/integrate.py` | `ssp_rk3`, `ws_rk3`, each returning the step flux |
| `climt_fv/transport.py` | `mol_tendency`, `mol_step`, `two_field_update`, `ffsl_sweep`, `vertical_ffsl`, `split_sweeps` |
| `climt_fv/grids/base.py` | `Grid` protocol |
| `climt_fv/grids/cartesian.py` | `CartesianGrid` |
| `climt_fv/grids/latlon.py` | `LatLonGrid` |
| `tests/conftest.py`, `tests/helpers.py` | Markers, NumPy–JAX parity and vmap helpers, cell-mean helpers |
| `tests/reference/` | Scalar-loop oracle written from the spec's formulas; never imported by `climt_fv` |
| `examples/` | Solid-body rotation and deformational flow on a GL grid |

---

### Task 1: Package skeleton, array namespace, test scaffolding

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `README.md` (one paragraph plus a link to the spec), `.gitignore`, `climt_fv/__init__.py`, `climt_fv/_xp.py`, `tests/conftest.py`, `tests/helpers.py`, `tests/reference/__init__.py`
- Test: `tests/test_xp.py`, `tests/test_import_hygiene.py`, `tests/test_xp_jax.py`

**Interfaces:**
- Produces:
  - `climt_fv.__version__ = "0.1.0.dev0"`.
  - `_xp.namespace(*arrays) -> types.ModuleType`: `jax.numpy` if any argument is a `jax.Array`, else `numpy`. Checks `sys.modules.get("jax")` and never imports JAX. When it picks `jax.numpy` it calls `require_x64(*arrays)` first. That is safe under `jit` and `vmap`, because dtypes and the x64 flag are static. Every public kernel gets its namespace from this function, so every kernel enforces x64.
  - `_xp.is_jax_array(x) -> bool`.
  - `_xp.JaxPrecisionError(RuntimeError)`.
  - `_xp.require_x64(*arrays) -> None`. It raises if x64 is off or any floating JAX array isn't float64. The message contains `jax.config.update("jax_enable_x64", True)`. Same logic as `climt._core.jax_support.require_x64`.
  - `_xp.tree_map(fn, *trees)`: leaves are arrays or scalars; containers are tuple, list, dict and NamedTuple, with structure preserved.
  - `tests/helpers.py`:
    - `cell_means(F, edges) -> np.ndarray`: 12-point Gauss–Legendre mean of `F` over each cell.
    - `assert_tree_allclose(a, b, rtol=1e-12, atol_scale=1e-14)`, where atol = atol_scale × max|b|.
    - `numpy_vs_jax(fn, args, static_kwargs, rtol=1e-12)`: runs `fn` on NumPy args, then `jax.jit(functools.partial(fn, **static_kwargs))` on `jnp` copies, and compares.
    - `check_vmap(fn, args, static_kwargs, batch=3)`: stacks perturbed copies of `args` on a new axis 0 and compares `jax.vmap` with a Python loop.
- pytest config in `pyproject.toml`: `pythonpath = ["."]`, `testpaths = ["tests"]`, and markers `jax` and `slow`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_xp.py
def test_namespace_numpy():
    assert namespace(np.zeros(2)) is np and namespace() is np

def test_tree_map_preserves_structure():
    P = collections.namedtuple("P", "a b")
    out = tree_map(lambda x, y: x + y, {"k": (np.ones(2), P(1.0, np.zeros(1)))},
                   {"k": (np.ones(2), P(2.0, np.ones(1)))})
    assert isinstance(out["k"][1], P) and out["k"][1].a == 3.0

# tests/test_import_hygiene.py
def test_import_loads_no_jax_scipy_numba():
    out = subprocess.run([sys.executable, "-c", "import climt_fv, sys; "
          "print(sorted(m for m in ('jax','scipy','numba') if m in sys.modules))"],
          capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout.strip()
    assert out == "[]"

def test_wheel_is_pure_python(tmp_path):
    subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps",
                    "--no-build-isolation", "-w", str(tmp_path)], check=True, cwd=REPO_ROOT)
    assert [p.name for p in tmp_path.glob("climt_fv-*-py3-none-any.whl")]

# tests/test_xp_jax.py
def test_namespace_jax():           # namespace(jnp.zeros(2)) is jax.numpy
def test_require_x64_rejects_float32():   # jnp.zeros(2, dtype=jnp.float32) -> JaxPrecisionError
def test_require_x64_rejects_x64_off():   # toggle jax_enable_x64 False inside try/finally -> raises; restore
def test_namespace_enforces_x64():        # namespace(jnp.zeros(2, dtype=jnp.float32)) -> JaxPrecisionError
def test_numpy_vs_jax_helper_smoke():     # numpy_vs_jax(lambda x: x**2, (np.arange(3.),), {}) passes
```

- [ ] **Step 2: Run them and confirm they fail.** Run: `conda run -n climt python -m pytest tests -q`. Expected: ImportError for `climt_fv`.
- [ ] **Step 3: Implement the files listed above.** `pyproject.toml`:
  - build backend `setuptools.build_meta`, `requires = ["setuptools>=77"]`;
  - `name = "climt-fv"`, `version = "0.1.0.dev0"`, `requires-python = ">=3.10"`, `license = "BSD-3-Clause"`, `license-files = ["LICENSE"]`;
  - `dependencies = ["numpy>=1.22"]`, optional extras `jax = ["jax>=0.5"]` and `test = ["pytest>=7"]`;
  - packages found with `include = ["climt_fv", "climt_fv.*"]`.
- [ ] **Step 4: Run the tests again.** Run: `conda run -n climt python -m pytest tests -q`. Expected: all PASS.
- [ ] **Step 5: Commit.** `git add -A && git commit -m "feat: package skeleton, xp namespace, test scaffolding"`

### Task 2: Linear reconstructions (upwind 1/3/5, centred 2/4/6)

**Files:**
- Create: `climt_fv/reconstruct.py`, `tests/reference/recon.py`
- Test: `tests/test_reconstruct_linear.py`, `tests/test_reconstruct_linear_jax.py`

**Interfaces:**
- Consumes: `_xp.namespace`.
- Produces:
  - `reconstruct.HALO = 3`.
  - `reconstruct.edge_pairs(q, scheme, *, axis=-1, open_cells=None, eps=None, p=2) -> tuple[array, array]`.
    - Input: `q` padded by `HALO` on each side along `axis` (length n+6).
    - Output: `(qL, qR)` for the n interior cells.
    - `scheme` ∈ `"upwind1" | "upwind3" | "upwind5" | "centred2" | "centred4" | "centred6"`. Unknown names raise `ValueError`.
    - `open_cells` is used from Task 4 on; `eps` and `p` from Task 3 on.
  - Coefficients: the tables in spec §5.3. Upwind pairs come from a stencil centred on the cell. A centred face value at face k sets q_R[k−1] and q_L[k].
  - `tests/reference/recon.py::edge_pairs_ref(q1d, scheme, eps=None, p=2) -> (qL, qR)`: a scalar loop over cells, written from spec §5.3.

- [ ] **Step 1: Write the failing tests**

```python
LIN = {"upwind1": 1, "upwind3": 3, "upwind5": 5, "centred2": 2, "centred4": 4, "centred6": 6}

def test_matches_reference():        # random (4, 17+6) arrays, every scheme, axis=-1 and axis=0 (transposed): rtol 1e-13
def test_constant_field_reproduced(): # q ≡ 2.5 → qL == qR == 2.5 to 1e-15 relative, every scheme
def test_centred_edges_are_shared():  # centred*: qR[..., :-1] == qL[..., 1:] exactly
def test_unknown_scheme_raises():     # pytest.raises(ValueError)

@pytest.mark.parametrize("scheme,order", LIN.items())
def test_convergence_order(scheme, order):
    # exact means of sin(2πx) on periodic [0,1), N = 64, 128, 256, wrap-padded;
    # e_N = max(|qR - sin(2πx_{i+1})|, |qL - sin(2πx_i)|);
    # both log2(e_N / e_2N) >= order - 0.1   (measured: 1.0, 3.0, 5.0, 2.0, 4.0, 6.0)

def test_ws2002_identity():
    # random q; at every face, upwind5 value (qR[k-1] for M>0, qL[k] for M<0) equals
    # centred6 face ∓ (q[k+2]-5q[k+1]+10q[k]-10q[k-1]+5q[k-2]-q[k-3])/60, atol 1e-14*max|q|
```

JAX file: `test_parity` (`numpy_vs_jax` for each scheme); `test_vmap`; `test_float32_raises` (`edge_pairs` on a float32 `jnp` array → `JaxPrecisionError`); `test_grad_matches_fd`. The last one takes g(s) = Σ w·qR(q₀ + s·δ) with smooth q₀ and δ and seeded w. `jax.grad(g)(0.)` must match a central difference with h = 1e-6 to rtol 1e-6.

- [ ] **Step 2: Run and confirm failure.** Run: `conda run -n climt python -m pytest tests/test_reconstruct_linear.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement `edge_pairs` for the six linear schemes and `edge_pairs_ref`.** Move `axis` to the last position with `xp.moveaxis`, slice shifted views of the padded array, combine with the §5.3 coefficients, and move the axis back.
- [ ] **Step 4: Run the tests and the JAX file.** Run: `conda run -n climt python -m pytest tests/test_reconstruct_linear.py tests/test_reconstruct_linear_jax.py -q`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -am "feat: linear edge-pair reconstructions"`. Add new files first with `git add`.

### Task 3: WENO5-JS and WENO5-Z (with a WENO3 fallback)

**Files:**
- Modify: `climt_fv/reconstruct.py`, `tests/reference/recon.py`
- Test: `tests/test_reconstruct_weno.py`, `tests/test_reconstruct_weno_jax.py`

**Interfaces:**
- Consumes: `edge_pairs` (Task 2).
- Produces:
  - New schemes for `edge_pairs`:
    - `"weno5js"`: `eps` is required (units q²), and `ValueError` is raised if it is `None`.
    - `"weno5z"`: `eps` defaults to 1e-40, `p` ∈ {1, 2} with default 2.
    - Formulas from spec §5.3. q_L[i] is q_R's formula applied to the mirrored stencil (q̄_{i+2}, q̄_{i+1}, q̄_i, q̄_{i−1}, q̄_{i−2}).
    - For p = 2, compute (β₀ − β₂)²/(βₖ + ε)² directly rather than squaring |β₀ − β₂|; `abs` is used only for p = 1.
    - Divide the αₖ by their maximum before forming ωₖ = αₖ/Σα. This is algebraically identical to the spec, and keeps Σα, and its square in reverse-mode AD, from overflowing when a flat stencil (β = 0, ε = 1e-40) sits beside a jump in a large-magnitude field.
  - Internal `_weno3_pair(q, *, axis, kind, eps, p) -> (qL, qR)`, used as the fallback in Task 4:
    - candidates p₀ = (−q̄_{i−1} + 3q̄_i)/2 and p₁ = (q̄_i + q̄_{i+1})/2, linear weights d = (1/3, 2/3);
    - β₀ = (q̄_i − q̄_{i−1})², β₁ = (q̄_{i+1} − q̄_i)²;
    - JS: α = d/(ε+β)²; Z: τ₃ = |β₀ − β₁| and α = d·(1 + (τ₃/(β+ε))^p).
  - `edge_pairs_ref` covers both WENO kinds.

- [ ] **Step 1: Write the failing tests**

```python
def test_matches_reference():   # weno5js (eps=1e-6), weno5z p=1 and p=2: rtol 1e-13 vs edge_pairs_ref

@pytest.mark.parametrize("scheme,kw", [("weno5js", {"eps": 1e-6}), ("weno5z", {})])
def test_convergence_smooth(scheme, kw):
    # sin(2πx), N = 64, 128, 256: max-norm order >= 4.8 (measured 5.0, 5.0 for both)

def test_critical_point_order():
    # F(x) = sin(2πx - sin(2πx)/π) (Henrick et al. 2005, rescaled to period 1),
    # cell means by helpers.cell_means; N = 64, 128, 256:
    # weno5z (p=2) max-norm order >= 4.5 (measured 4.98, 5.00);
    # weno5js eps=1e-6 order printed, not asserted (measured 4.54, 4.66)

def test_equal_betas_reproduce_upwind5():  # linear ramp: weno5z == upwind5 to 1e-14*max|q|
def test_weno3_linear_weights_are_upwind3(): # _weno3_pair on a linear ramp == upwind3, 1e-14
def test_weno5z_is_scale_invariant():      # random step data q: edge_pairs(1e-5*q) == 1e-5*edge_pairs(q), rtol 1e-12
def test_weno5js_requires_eps():           # pytest.raises(ValueError) when eps is None
def test_zero_and_constant_fields_finite():  # q ≡ 0 and q ≡ 3: outputs exactly 0 / 3, no NaN; all WENO variants
```

JAX file:
- parity and vmap for each WENO variant;
- `test_grad_weno5z_matches_fd`: as in Task 2, with p = 2 on a smooth field, rtol 1e-6;
- `test_grad_finite_adversarial`: the gradient of Σ qR is finite for q ≡ 0, q ≡ const, a 0/1 step, a linear ramp, and a 0/1e5 step (flat stencils beside a jump, at the magnitude of pressure in Pa), for weno5js, weno5z p=1 and weno5z p=2.

- [ ] **Step 2: Run and confirm failure.** Run: `conda run -n climt python -m pytest tests/test_reconstruct_weno.py -q`. Expected: FAIL (unknown scheme).
- [ ] **Step 3: Implement both WENO5 variants, `_weno3_pair`, and the reference.** Guard every division so both `where` branches are finite.
- [ ] **Step 4: Run both test files.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: WENO5-JS and WENO5-Z edge pairs"`

### Task 4: Order reduction at closed faces

**Files:**
- Create: `climt_fv/stencil.py`
- Modify: `climt_fv/reconstruct.py` (the `open_cells` argument)
- Test: `tests/test_stencil.py`, `tests/test_order_reduction.py`, `tests/test_order_reduction_jax.py`

**Interfaces:**
- Consumes: `edge_pairs`, `_weno3_pair`.
- Produces:
  - `stencil.OpenCells(NamedTuple)`: `left` and `right` are NumPy int arrays. They give the number of consecutive open cells to the left and right of each cell along the axis, before a closed face, capped at `HALO`. Their shape is that of the cell array along the axis (last dimension), broadcastable over the other dimensions.
  - `stencil.open_cells_from_closed(closed_faces, *, periodic) -> OpenCells`. `closed_faces` is a bool array along the last axis, with n+1 entries (bounded; faces 0 and n must be `True`, else `ValueError`) or n entries (periodic). It's host-side NumPy and may loop.
  - `stencil.cell_half_width(oc) -> np.ndarray` = min(left, right, 2).
  - `stencil.edge_half_widths(oc) -> (hL, hR)`, per cell, needing no `periodic` flag:
    - hR[i], for the face to the right of cell i, is 0 if right[i] == 0 (that face is closed), else min(1 + left[i], right[i], 3);
    - hL[i] is 0 if left[i] == 0, else min(left[i], 1 + right[i], 3).
    - Both cells next to an open face get the same half-width, so the two sides of a centred face agree. This works on periodic and bounded axes alike, because a bounded axis always has left[0] == 0 and right[−1] == 0.
  - `edge_pairs(..., open_cells=oc)` selects per spec §5.4. Every half-width is first capped at the requested scheme's own, so `open_cells` can only lower the order, never raise it (upwind3 stays upwind3 or lower; centred4 never becomes centred6).
    - **upwind family**, per cell: half-width 2/1/0 → orders 5/3/1;
    - **WENO**, per cell: weno5 / `_weno3_pair` / upwind1 (the same `kind`, `eps` and `p`);
    - **centred**, per face: qR[i] uses order 2·hR[i] and qL[i] uses order 2·hL[i] (6/4/2). At a closed face (half-width 0), q_R[k−1] = q̄_{k−1} and q_L[k] = q̄_k.

- [ ] **Step 1: Write the failing tests**

```python
def test_open_cells_channel():     # bounded n=8, walls only: left == [0,1,2,3,3,3,3,3], right == left[::-1]
def test_open_cells_interior_face():  # periodic n=10, face 4 closed: left[4]==0, right[3]==0, left[5]==1, right[2]==1
def test_bounded_requires_end_walls():  # closed[0] False -> ValueError
def test_selection_table():
    # walled n=8, random data: per cell, upwind5-with-open_cells equals upwind1/3/5/5/5/5/3/1 (cells 0..7)
    # computed without open_cells; weno5z likewise with upwind1/weno3/weno5; centred6 face orders
    # for faces 0..8 are [closed,2,4,6,6,6,4,2,closed]
def test_periodic_all_open_is_unchanged():  # open_cells from all-False periodic faces == open_cells=None, exactly
def test_open_cells_never_promote():  # all-open periodic oc: upwind3, centred2, centred4 outputs unchanged, exactly
def test_centred_sides_agree():       # walled n=8, centred6 with oc: qR[..., :-1] == qL[..., 1:] at every open face
def test_halo_values_do_not_leak():
    # walled axis; halo cells set to 0 and then to 1e6: identical outputs for every scheme
def test_channel_convergence():
    # walled [0,1], exact means of cos(3x)+x², N = 64, 128, 256: on cells >= 3 from a wall,
    # order >= nominal - 0.1 for upwind5, centred6, weno5z; every output finite
```

JAX file: parity with `open_cells`; `test_grad_finite_with_walls`, where the gradient of Σ(qL+qR) is finite with edge-padded halos for every scheme.

- [ ] **Step 2: Run and confirm failure.** Expected: ImportError for `climt_fv.stencil`.
- [ ] **Step 3: Implement `stencil.py` and the selection in `edge_pairs`.** Compute every candidate pair needed and select with `xp.where` on the static half-width arrays. The half-width arrays are NumPy constants, broadcast after the axis move.
- [ ] **Step 4: Run all three test files.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: order reduction at closed faces"`

### Task 5: Limiters

**Files:**
- Create: `climt_fv/limiters.py`, `tests/reference/limiters.py`
- Test: `tests/test_limiters.py`, `tests/test_limiters_jax.py`

**Interfaces:**
- Consumes: `namespace`, `HALO`.
- Produces (all element-wise per cell; parabola notation from spec §5.5):
  - `limiters.parabola_minimum(qbar, qL, qR) -> array`: the minimum over the cell, at an edge or at ξ* = (Δq+q₆)/(2q₆) when q₆ < 0 and 0 < ξ* < 1. There the value is q_L + (Δq+q₆)²/(4q₆).
  - `limiters.positive_parabola(qbar, qL, qR) -> (qL, qR)`: if q_min < 0 ≤ q̄, θ = q̄/(q̄ − q_min) and the edges move to q̄ + θ(edge − q̄). If q̄ ≤ 0, both edges become q̄. Untouched cells are returned bit-identical: select the original edges with `xp.where(needs_scaling, scaled, original)`, because q̄ + 1·(q_L − q̄) is not always bit-equal to q_L.
  - `limiters.clip_edges_to_neighbours(q, qL, qR, *, axis=-1) -> (qL, qR)`. `q` is padded. q_R[i] is clipped into [min, max] of (q̄_i, q̄_{i+1}), and q_L[i] into that of (q̄_{i−1}, q̄_i). At walls and poles the edge-padded halo repeats the boundary cell, so no open-cell information is needed in milestone 1. Land masks (milestone 2) will need it.
  - `limiters.ppm_monotone(qbar, qL, qR) -> (qL, qR)`: the three rules of spec §5.5, in order.
  - `limiters.apply_limiter(q, qL, qR, limiter, *, axis=-1) -> (qL, qR)`. `q` is padded. `limiter` ∈ `None | "monotone" | "positive"`. Monotone is clip then `ppm_monotone`; positive is `positive_parabola`.

- [ ] **Step 1: Write the failing tests**

```python
def test_matches_reference():          # all four functions vs scalar loops, rtol 1e-13
def test_positive_parabola_properties():
    # random qbar >= 0, random edges: parabola_minimum(after) >= -1e-15*max(qbar);
    # cells with parabola_minimum(before) >= 0 are returned bit-identical
def test_zero_cell_stays_zero():       # (qbar,qL,qR) = (0,0,0) -> (0,0); (0,-1,1) -> (0,0); no NaN
def test_ppm_monotone_no_new_extrema():
    # random 0/1 + Gaussian data, apply_limiter(..., "monotone"): parabola at 101 points per cell
    # within [min, max] of (q[i-1], q[i], q[i+1]) ± 1e-14
def test_extremum_flattened():         # local-maximum cell -> qL == qR == qbar
def test_smooth_monotone_untouched():  # linear ramp: "monotone" changes nothing (rtol 1e-14)
```

JAX file: parity for each function; `test_grad_finite_adversarial`, with zeros, a 0/1 step, q₆ = 0 and q̄ = 0 with negative edges.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement `limiters.py` and the reference.** The builder follows Colella & Woodward (1984) for the monotone rules and cites their equation numbers in the docstring.
- [ ] **Step 4: Run both files.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: monotone and positive parabola limiters"`

### Task 6: Grid protocol and Cartesian grid

**Files:**
- Create: `climt_fv/grids/__init__.py`, `climt_fv/grids/base.py`, `climt_fv/grids/cartesian.py`
- Test: `tests/test_grid_cartesian.py`

**Interfaces:**
- Consumes: `HALO`, `OpenCells`, `open_cells_from_closed`.
- Produces:
  - `grids.base.Grid` (a `typing.Protocol`). Axes are negative ints counted from the last dimension:
    - `pad(q, axis) -> array`;
    - `open_cells(axis) -> OpenCells`;
    - `is_periodic(axis) -> bool`;
    - `cell_measure`: an array or float that broadcasts to cell arrays. It is length in 1-D, area in 2-D, volume in 3-D;
    - `courant(velocity, dt, axis) -> array`: face-normal velocity on faces → Courant number in index direction, in units of the upwind cell;
    - `mass_from_dp(dp) -> array` = dp·`cell_measure`.
  - `grids.cartesian.CartesianGrid(shape: tuple[int, ...], spacing: tuple[float, ...], periodic: tuple[bool, ...])`:
    - the entries describe the trailing `len(shape)` dimensions, in order;
    - `pad` uses `xp.pad` with `mode="wrap"` (periodic) or `"edge"` (walled);
    - `open_cells` is all open for periodic axes and has walls at both ends otherwise;
    - `face_shape(axis) -> tuple`;
    - `courant(velocity, dt, axis)` = velocity·dt/spacing on faces, exactly 0 at walls;
    - `cell_measure = prod(spacing)`.

- [ ] **Step 1: Write the failing tests.**
  - `test_pad_wrap_and_edge`: periodic halos are the wrapped values, walled halos repeat the edge value.
  - `test_open_cells_by_axis`.
  - `test_face_shapes`: n for periodic, n+1 for walled.
  - `test_courant`: values, and exact zeros on wall faces.
  - `test_mass_from_dp`.
  - `test_1d_2d_3d`.
  - `test_bad_axis_raises`: an `axis` outside the trailing dimensions raises `ValueError`.
- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: grid protocol and Cartesian grid"`

### Task 7: Method-of-lines flux, tendency, and RK3 integrators

**Files:**
- Create: `climt_fv/flux.py`, `climt_fv/integrate.py`, `climt_fv/transport.py`
- Test: `tests/test_mol.py`, `tests/test_integrate.py`, `tests/test_mol_jax.py`

**Interfaces:**
- Consumes: `edge_pairs`, `apply_limiter`, `Grid`, `CartesianGrid`, `tree_map`.
- Produces:
  - `flux.upwind_flux(qL, qR, mass_flux, *, axis=-1, periodic) -> array`: F_k = max(M,0)·q_R[k−1] + min(M,0)·q_L[k] on faces. On bounded axes, faces 0 and n are exactly 0.
  - `flux.flux_divergence(F, *, axis=-1, periodic) -> array`: the net outflow F_{i+1} − F_i per cell.
  - `integrate.ssp_rk3(state, rhs, dt) -> (state, step_flux)`:
    - `rhs(state) -> (tendency, flux)`, where `flux` is a pytree of arrays;
    - Shu–Osher form (spec §5.8);
    - `step_flux = ⅙F(uⁿ) + ⅙F(u¹) + ⅔F(u²)`.
  - `integrate.ws_rk3(state, rhs, dt) -> (state, step_flux)`: Wicker–Skamarock form; `step_flux = F(u**)`.
  - `transport.mol_tendency(tracer_mass, mass, mass_fluxes, grid, *, axes, scheme, limiter=None, eps=None, p=2) -> (tendency, fluxes)`:
    - q = tracer_mass/mass;
    - per axis: `grid.pad`, `edge_pairs(open_cells=grid.open_cells(axis))`, `apply_limiter`, `upwind_flux`;
    - `tendency = −Σ flux_divergence`;
    - `fluxes` is a tuple in the order of `axes`;
    - mass fluxes are per second, and `mass` is held fixed over the step.

- [ ] **Step 1: Write the failing tests**

```python
def test_upwind_flux_selects_upwind_edge():  # M>0 picks qR[k-1], M<0 picks qL[k]
def test_bounded_end_faces_zero():           # E3: faces 0 and n exactly 0 for any M
def test_step_flux_consistent():
    # ssp_rk3 and ws_rk3 with mol_tendency: new == old - dt*Σ flux_divergence(step_flux), rtol 1e-13
def test_tree_state():                        # dict state integrates
@pytest.mark.parametrize("integrator", [ssp_rk3, ws_rk3])
def test_rk3_stability_limit(integrator):
    # 1-D periodic N=64 random field, upwind5, unit mass, 500 steps:
    # Courant 1.40 → L2 norm never grows by more than a factor 1 + 1e-12 per step;
    # Courant 1.47 → L2 norm grows by more than 10× (limit 1.43, spec §4.3;
    # computed max|G| = 1.000000 at 1.40 and 1.0887 at 1.47 for N = 64)
@pytest.mark.parametrize("scheme,order", LIN.items())
def test_mol_convergence(scheme, order):
    # B3: sin(2πx), u=1, one revolution, ssp_rk3, N = 64,128,256;
    # Courant C_N = c0 * (64/N)**(max(order,3)/3 - 1), c0 = 0.5 (order<=3), 0.1 (4, 5), 0.05 (6);
    # steps = ceil(N/C_N), dt = 1/steps. L1 order >= order - 0.2.
    # (Fourier-symbol check: time error <= spatial error up to a factor 6 for order 6; orders 0.89/0.95,
    #  2, 3, 4, 5, 6. For order 1 the first ratio is 0.89, above the 0.8 threshold.)
def test_tvd_upwind1():   # C1: square wave, upwind1, ssp_rk3, Courant 0.8, 100 steps: TV(q^{n+1}) <= TV(q^n)*(1+1e-13)
def test_conservation_2d():
    # E1: CartesianGrid((12,10),(1,1),(True,False)), random positive q, random face mass fluxes
    # (zero at walls), 50 steps of each integrator: Σ tracer_mass rtol 1e-13
```

JAX file:
- parity of one `ssp_rk3` step of `mol_tendency` under `jit`, 2-D;
- vmap over a batch axis;
- `test_grad_matches_fd`: the gradient of Σ w·q after 5 steps of unlimited upwind5 with respect to a scale on the initial field, rtol 1e-6;
- `test_grad_finite_adversarial` (H2): one step, every scheme and limiter, with zero mass flux everywhere, mass flux zero on alternate faces (the `max(M,0)`/`min(M,0)` switch), q ≡ const and a 0/1 step: gradients finite.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement the three modules' functions listed above.**
- [ ] **Step 4: Run all three files.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: method-of-lines flux, tendency and RK3 integrators"`

### Task 8: Positive-definite renormalisation for method of lines

**Files:**
- Create: `climt_fv/positivity.py`
- Modify: `climt_fv/transport.py` (add `mol_step`)
- Test: `tests/test_positivity_mol.py`, `tests/test_positivity_mol_jax.py`

**Interfaces:**
- Consumes: `flux_divergence`, `ssp_rk3`, `ws_rk3`, `mol_tendency`.
- Produces:
  - `positivity.renormalise_outflow(tracer_mass, fluxes, dt, *, axes, periodic) -> tuple[array, ...]`:
    - `fluxes` are per second; `periodic` is a tuple of bools aligned with `axes`;
    - per cell, outflow O_i = dt·Σ_axes[max(F_{i+1},0) + max(−F_i,0)];
    - r_i = min(1, max(tracer_mass_i, 0)/O_i), and 1 where O_i = 0. Clamping at 0 stops a −1e-16 round-off residue from an earlier step giving r < 0 and reversing flux signs. Guard the division before the `where`;
    - a flux F_k > 0 is scaled by r_{k−1}, and F_k < 0 by r_k. On periodic axes the index wraps. On bounded axes only interior faces 1 … n−1 are scaled, using r[..., :-1] and r[..., 1:], and wall faces stay exactly 0;
    - the docstring says that it triggers on uniform q whenever a cell's total outgoing Courant number exceeds 1. It stays positive and conservative there, but accuracy in smooth flow drops for c > 1.
  - `transport.mol_step(tracer_mass, mass, mass_fluxes, grid, dt, *, axes, scheme, limiter=None, integrator="ssp_rk3", positive=False, eps=None, p=2) -> tracer_mass`: runs the integrator. With `positive=True` it renormalises `step_flux` and returns old − dt·Σ flux_divergence(renormalised).

- [ ] **Step 1: Write the failing tests**

```python
def test_overdrawn_cell_scaled():   # one cell holding 1 with outflow 2/dt: its outgoing fluxes halve, others unchanged
def test_no_overdraw_untouched():   # smooth positive field, Courant 0.3: fluxes returned bit-identical
def test_uniform_q_never_triggers():# uniform q, non-divergent fluxes, total outgoing Courant <= 1 per cell: unchanged
def test_negative_roundoff_safe():  # one cell at -1e-16 with outflow: r == 0 there, no flux changes sign
def test_bounded_walls_stay_zero(): # walled axis, overdrawn cell next to a wall: faces 0 and n exactly 0
@pytest.mark.parametrize("scheme,c1d,c2d", [("upwind5", 1.40, 0.70), ("weno5z", 1.40, 0.70),
                                            ("centred6", 1.05, 0.50)])
@pytest.mark.parametrize("integrator", ["ssp_rk3", "ws_rk3"])
def test_positivity_d2(scheme, c1d, c2d, integrator):
    # D2: square-wave 0/1 field, 200 steps, positive=True; 1-D at Courant c1d, 2-D Cartesian diagonal
    # flow at c_x = c_y = c2d (so c_x + c_y stays within each scheme's RK3 limit: upwind5 1.43, centred6 1.09):
    # min q >= -1e-14*max q every step; Σ tracer_mass rtol 1e-13
```

JAX file: parity of `mol_step(positive=True)`; finite gradients with an overdrawn cell.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.** The builder takes the exact form from Skamarock (2006) and cites its equation numbers.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: positive-definite outflow renormalisation for method of lines"`

### Task 9: FFSL mode 1 (geometric Courant number, any |c| on periodic rows)

**Files:**
- Modify: `climt_fv/flux.py`
- Create: `tests/reference/ffsl.py`
- Test: `tests/test_ffsl_courant.py`, `tests/test_ffsl_courant_jax.py`

**Interfaces:**
- Consumes: `edge_pairs`, `positive_parabola`, `flux_divergence`.
- Produces:
  - `flux.parabola_mean(qbar, qL, qR, alpha, from_right) -> array`. With q₆ = 6[q̄ − (q_L+q_R)/2] and Δq = q_R − q_L:
    - from the right end: q_R − (α/2)[Δq − q₆(1 − 2α/3)];
    - from the left end: q_L + (α/2)[Δq + q₆(1 − 2α/3)].

    `from_right` may be a bool array.
  - `flux.swept_flux_courant(qbar, qL, qR, courant, cell_measure, *, axis=-1, periodic) -> array`:
    - inputs are unpadded cells; output is on faces;
    - F_k = sign(c_k)·[Σ over whole upwind cells of q̄_j·μ_j + α·μ_{j*}·q̂(α)], where μ = `cell_measure` broadcast to the full shape of `qbar` before any gather (`take_along_axis` needs equal ndim), whole = floor(|c|) and α = |c| − whole;
    - c ≥ 0: whole cells are k−1 … k−whole, and the partial cell is j* = k−1−whole, taken from its right end;
    - c < 0: whole cells are k … k+whole−1, and j* = k+whole, taken from its left end;
    - periodic axes: indices mod n;
    - bounded axes: whole = 0 and α = |c|, always (|c| < 1 there), so j* is the adjacent upwind cell. Clip its index into [0, n−1] for the end faces, which are then set to exactly 0 with `where`.
  - `flux.check_courant(courant, *, axis=-1, periodic) -> None`, NumPy only. Departure points stay ordered iff Δt·∂u/∂x < 1 (spec §5.6.2): divergence can empty a cell, convergence cannot. It raises `ValueError` for:
    - periodic |c| ≥ n, or any cell i with c_{i+1} − c_i ≥ 1 (cyclic; rows of equal cells);
    - bounded |c| ≥ 1, nonzero end faces, or any cell i with max(c_{i+1},0) + max(−c_i,0) ≥ 1. This form is exact in units of cell i, so it holds on rows of unequal cells (meridional).
- On periodic axes the whole-cell sums come from a prefix sum, because a per-face Python loop is forbidden and the count isn't static. This is the algorithm:
  ```
  x = q̄·μ (cells, axis last);  X = concatenate([x, x, x]);  S = concatenate([0, cumsum(X)])
  c ≥ 0:  sum = S[n+k] − S[n+k−whole]       c < 0:  sum = S[n+k+whole] − S[n+k]
  ```
  Gather with `take_along_axis`. Partial-cell values come from `take_along_axis` on q̄, q_L, q_R and μ at j*.
- `tests/reference/ffsl.py::swept_flux_ref(...)`: a scalar loop that walks cells one by one.

- [ ] **Step 1: Write the failing tests**

```python
def test_matches_reference():
    # periodic N=13 (odd), random c in (-3.7, 3.7), random μ>0; bounded N=13 with |c|<=1: rtol 1e-13
def test_integer_courant_is_exact_shift():  # B4: c ≡ 2 and c ≡ -3, μ ≡ 1: q - flux_divergence(F) == roll(q, ±) to 1e-14
@pytest.mark.parametrize("c", [0.4, 2.7])
def test_ffsl_convergence(c):
    # B4: sin(2πx), centred4 edges, no limiter, N = 64,128,256, N steps of constant c;
    # compare with exact means of sin(2π(x - c)) after N steps (displacement c·N·Δx = c);
    # L1 order >= 2.8
def test_zero_courant_zero_flux():
def test_bounded_end_faces_zero():          # E3
def test_check_courant_raises():
    # raises: periodic |c| = n; periodic c_{i+1}-c_i = +1.2 (divergence empties cell i); bounded |c| = 1.0;
    # bounded c_{i+1} = 0.6, c_i = -0.5 (cell i drained through both faces)
    # does not raise: periodic c_{i+1}-c_i = -1.2 (c_i = 2.5, c_{i+1} = 1.3: convergence), and the
    # resulting step keeps mass > 0 and q within bounds
def test_bounded_courant_near_one():        # bounded c = 0.999 at face 1: F_1 == 0.999·μ_0·q̂ from cell 0's right end
                                            # (rtol 1e-14), finite everywhere, end faces exactly 0
```

JAX file:
- parity with odd N and large |c|;
- vmap;
- `test_grad_finite_at_integer_and_zero_courant`;
- `test_grad_wrt_courant_matches_fd`: the gradient of Σ w·F(s·c) at non-integer c, rtol 1e-6.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement the three functions and the reference.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: FFSL swept flux from geometric Courant numbers"`

### Task 10: FFSL mode 2, the two-field update, and the 1-D sweep

**Files:**
- Modify: `climt_fv/flux.py`, `climt_fv/transport.py`, `tests/reference/ffsl.py`
- Test: `tests/test_ffsl_mass.py`, `tests/test_ffsl_mass_jax.py`

**Interfaces:**
- Consumes: `swept_flux_courant`, `parabola_mean`, `edge_pairs`, `apply_limiter`, `positive_parabola`, `flux_divergence`, `Grid`.
- Produces:
  - `flux.swept_flux_mass(qbar, qL, qR, mass, mass_flux, *, axis=-1, periodic, whole_cells=None, max_whole_cells=0) -> array`: the tracer flux (mass × q) on faces.
    - With `whole_cells` (an int array on faces) given, that count is used.
    - Otherwise whole = Σ_{n=1}^{max_whole_cells} [cum_n < |F^m|] (strict), where cum_n is the summed mass of the n upwind cells. It is capped at the number of cells between the face and a bounded wall minus 1, so the partial cell j* always lies in [0, n−1]. A flux equal to the mass up to the wall therefore ends with α = 1 on the last cell, and never reads past it.
    - α = (|F^m| − cum_whole)/m_{j*}, clipped to [0, 1], with the division guarded.
    - F^q = sign(F^m)·[Σ_whole m_j q̄_j + (|F^m| − cum_whole)·q̂(α)].
    - Whole-cell sums: periodic axes use the Task 9 prefix-sum gather. Bounded axes use a prefix sum zero-padded by `max_whole_cells + 1` cells at each end, never wrapped, and end faces 0 and n are set to exactly 0.
    - `q`, `qL` and `qR` may carry leading tracer axes that `mass` and `mass_flux` lack. Prepend singleton axes to the mass arrays and the gather indices, so that `take_along_axis` sees equal ndim.
  - `flux.check_mass_flux(mass, mass_flux, *, axis=-1, periodic, max_whole_cells) -> None`, NumPy only. It raises if:
    - any mass ≤ 0;
    - a face needs more than `max_whole_cells` whole cells;
    - a bounded end flux is nonzero, or a swept region leaves a bounded domain;
    - departure points cross. That is, mass − flux_divergence(mass_flux) ≤ 0 in some cell, which is the same as P_k − F^m_k failing to increase strictly (P_k is the cumulative mass up to face k), including across the periodic seam.
  - `transport.two_field_update(mass, tracer_mass, mass_flux, tracer_flux, *, axis=-1, periodic) -> (mass, tracer_mass, q)`. The returned `mass` keeps its own shape (no tracer axis), even when `tracer_mass` has leading tracer axes.
  - `transport.ffsl_sweep(mass, q, grid, axis, *, courant=None, mass_flux=None, scheme="centred4", limiter="positive", eps=None, p=2, max_whole_cells=0, check=True) -> (mass, q, mass_flux)`. Exactly one of `courant` and `mass_flux` is given.
    - When the namespace is NumPy and `check=True`, it runs `check_courant` (mode 1) or `check_mass_flux` (mode 2) before sweeping and lets the `ValueError` through. Under JAX it never checks: the docstring tells JAX callers to call the check functions on the host.
    - **Mode 1:** δp = mass/`grid.cell_measure`. Its edges come from `edge_pairs` and then always `positive_parabola`. F^m = `swept_flux_courant`(δp, …, courant, `grid.cell_measure`). The whole-cell count is floor(|courant|) on periodic axes and 0 on bounded ones.
    - **Mode 2:** F^m = mass_flux.
    - Then the q edges (`edge_pairs` + `apply_limiter`), F^q from `swept_flux_mass`, and `two_field_update`.
    - `q` may carry extra leading axes (tracers) that broadcast against `mass`.

- [ ] **Step 1: Write the failing tests**

```python
def test_matches_reference():               # swept_flux_mass vs scalar loop, periodic and bounded, rtol 1e-13
def test_mode1_mode2_whole_cells_agree():
    # random positive δp rows, |c| up to 3.5: searching (max_whole_cells=4) == whole_cells=floor(|c|), rtol 1e-13
@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize("periodic", [True, False])
def test_uniform_q_divergent(mode, periodic):   # E2: q ≡ 0.7, random mass, divergent ordered fluxes: q == 0.7 to 1e-13
@pytest.mark.parametrize("c", [0.3, 0.9, 2.6])
def test_bounds_and_positivity(c):
    # C2/D1 in 1-D: square wave + Gaussian (Jiang & Shu 1996), constant and divergent c, 200 steps:
    # "monotone": q within initial [min,max] ± 1e-13·range; "positive": min q >= -1e-14·max q
def test_conservation_1d():                 # E1: Σ mass and Σ mass·q rtol 1e-13
def test_bounded_closed_ends():             # E3 + Courant up to 2.5, max_whole_cells=3: conservation, positivity
def test_check_mass_flux_raises():          # same case with max_whole_cells=1 -> ValueError; crossing departures -> ValueError;
                                            # a zero-mass cell -> ValueError
def test_bounded_flux_equal_to_wall_mass(): # |F^m| at face 1 == m_0 exactly, max_whole_cells=2: F^q_1 == m_0·q̄_0
                                            # (rtol 1e-14), finite, same result with halo cells set to 1e6
def test_sweep_checks_on_numpy():           # ffsl_sweep with a cell-emptying courant raises ValueError on NumPy;
                                            # with check=False it does not raise
def test_multiple_tracers_broadcast():      # q (3, n) with mass (n,) == three single-tracer calls, exactly;
                                            # returned mass has shape (n,)
```

JAX file: parity for modes 1 and 2; vmap; finite gradients at integer c, zero flux and q ≡ 0.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement the four functions and extend the reference.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: FFSL mass-flux mode, two-field update and 1-D sweep"`

### Task 11: Latitude–longitude grid

**Files:**
- Create: `climt_fv/grids/latlon.py`
- Test: `tests/test_grid_latlon.py`, `tests/test_grid_latlon_jax.py`

**Interfaces:**
- Consumes: `Grid`, `HALO`, `open_cells_from_closed`.
- Produces `LatLonGrid`.

**Constructors:**
- `LatLonGrid.from_sampling(sampling, L, radius=6.371e6, *, north_first=True, nlev=None)`. Samples follow s2fft 1.4, where θ is colatitude from the north pole and latitude φ = π/2 − θ. Longitudes are λ_p = 2πp/nlon.

  | Sampling | nlat × nlon | Rows |
  |---|---|---|
  | `"gl"` | L × (2L−1) | arcsin of `leggauss(L)` nodes |
  | `"mw"` | L × (2L−1) | θ_t = π(2t+1)/(2L−1) |
  | `"mwss"` | (L+1) × 2L | θ_t = πt/L |
  | `"dh"` | 2L × (2L−1) | θ_t = π(2t+1)/(4L) |

  - **Row order:** `leggauss` returns nodes from south to north, while the θ_t formulas for `mw`, `mwss` and `dh` run from north to south. So `"gl"` is reversed when `north_first=True`, and the other three are reversed when `north_first=False`.
- `LatLonGrid.from_latitudes(lat_deg, nlon, radius=6.371e6, *, edges="midpoint", nlev=None)`. `edges` is `"midpoint"` or `"gaussian"`, and the row order is inferred from `lat_deg`. With `"gaussian"` it computes `leggauss(len(lat_deg))` and raises `ValueError` unless `lat_deg` matches those latitudes (in either order) to 1e-10°.
- **`radius` and `nlev`:** if `radius` is an array with a leading level axis and `nlev` is given, they must agree, else `ValueError`. If `nlev` is `None`, it is taken from `radius.shape[0]` when that axis exists.

**Edges (spec §5.9):**
- `"gaussian"`: sin φ_edge = −1 + cumsum(w) from south to north.
- Otherwise: midpoints between rows, with ±90° at the ends.
- Arrays are kept in the given row order.

**Attributes:**
- `lat` (nlat,), `lon` (nlon,) and `lat_edges` (nlat+1,), all in radians and in array order;
- `north_first`, `nlat`, `nlon`, `nlev`;
- `radius`: a float, or an array broadcastable to (nlev, 1, 1);
- `cell_measure`: A = r²Δλ|sin φ_{j+½} − sin φ_{j−½}|, broadcastable to (…, nlat, 1);
- `len_x` = r|φ_{j+½} − φ_{j−½}|, shape (…, nlat, 1);
- `len_y` = r·cos φ_edge·Δλ, shape (…, nlat+1, 1), exactly 0 at the poles.

**Methods:**
- `pad(q, axis)`: wrap on −1, edge on −2 and −3.
- `open_cells(axis)`:
  - −1: all open (periodic);
  - −2: both pole faces closed;
  - −3: bounded with walls; needs `nlev`, else `ValueError`.
- `is_periodic(axis)`: True only for −1.
- `faces_from_centres(u, v, *, order=4) -> (u_x, v_y)`:
  - u at x-faces (…, nlat, nlon): weights (−1, 9, 9, −1)/16 for order 4, (1, 1)/2 for order 2, along λ. These are point-value interpolation weights.
  - v at y-faces (…, nlat+1, nlon): Lagrange interpolation in φ onto `lat_edges`. Order 4 uses a symmetric 4-row stencil, two rows on each side of the face. Faces 1 and nlat−1 have only one row on one side, so they drop to the 2-row (one per side) form; the stencil is never asymmetric. Pole faces are exactly 0.
  - v keeps its physical sign (positive northward).
- `courant_x(u_x, dt) -> c` = u_x·dt·len_x/cell_measure.
- `courant_y(v_y, dt) -> c`: in index direction (positive toward increasing row index), in units of the upwind cell. Compute the index-direction velocity w = s·v_y first, where s = −1 if `north_first` else +1. The upwind row is k−1 if w ≥ 0, else k (index clipped at the poles), and c_k = w·dt·len_y_k/A_upwind. Pole faces are set to exactly 0.
- `courant(velocity, dt, axis)` (the `Grid` protocol method) dispatches −1 → `courant_x`, −2 → `courant_y`, and raises `ValueError` for any other axis.
- `mass_from_dp(dp) -> dp·cell_measure`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("sampling", ["gl", "mw", "mwss", "dh"])
def test_areas_sum_to_sphere(sampling):     # L=16 and 32: Σ A·nlon == 4πa² rtol 1e-12; radius array (3,1,1): per-level 4πr²
def test_shapes_match_s2fft():               # L=8: (8,15), (8,15), (9,16), (16,15)
def test_gl_areas_equal_quadrature():        # A_j·nlon == 2πa²·w_j rtol 1e-12
def test_pole_rows_are_wedges():             # mwss both ends, mw south end: edge at ±90°, half-height cell
def test_row_order_mirrors():                # north_first True vs False: lat, lat_edges, cell_measure, len_y reversed;
                                             # courant_y of one physical v field reversed and negated, 1e-14
def test_odd_nlon_supported():               # gl L=16 → nlon=31: pad(q, -1) wraps correctly
def test_polar_courant_table():
    # from_latitudes(62 Gaussian latitudes, nlon=128, edges="gaussian"), u=20, dt=600 → polar-row courant_x 1.25;
    # (nlon 192, 94 latitudes, dt 600) → 2.82; (256, 128, 450) → 3.84; each rtol 1e-2.
    # These are the area-form values, 1.25× the a·cosφ·Δλ estimates in the spec §4.3 table (1.00, 2.26, 3.08),
    # because the polar wedge cell's mean width is smaller than its width at the row latitude.
def test_from_latitudes_gaussian_validates():  # non-Gaussian lat_deg with edges="gaussian" -> ValueError
def test_radius_nlev_mismatch_raises():        # radius shape (3,1,1) with nlev=4 -> ValueError; nlev=None -> 3
def test_courant_dispatch():                   # courant(u_x, dt, -1) == courant_x; (-2) == courant_y; -3 -> ValueError
def test_faces_from_centres_order():
    # u = cos φ cos λ, v = cos φ sin λ (smooth), gl L = 32, 64, 128: max error at faces away from poles
    # converges at order >= 3.8 (order=4) and >= 1.9 (order=2)
def test_open_cells_poles_closed():          # open_cells(-2).left[pole row] == 0 at both ends
def test_vertical_requires_nlev():           # open_cells(-3) without nlev -> ValueError
```

JAX file: parity of `faces_from_centres`, `courant_x` and `courant_y`.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement `latlon.py`.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: latitude-longitude grid for s2fft rectangular samplings"`

### Task 12: Mass-consistent split sweeps in 2-D

**Files:**
- Modify: `climt_fv/transport.py` (add `split_sweeps`)
- Test: `tests/test_split_sweeps.py`, `tests/test_sphere_transport.py`, `tests/test_split_sweeps_jax.py`

**Interfaces:**
- Consumes: `ffsl_sweep`, `CartesianGrid`, `LatLonGrid`.
- Produces: `transport.split_sweeps(mass, q, grid, *, courant_x, courant_y, reverse=False, scheme="centred4", limiter="positive", eps=None, p=2) -> (mass, q)`.
  - An x-sweep (axis −1, mode 1) then a y-sweep (axis −2, mode 1). With `reverse=True` the order is y then x.
  - The y-sweep starts from the air mass the x-sweep produced (spec §5.7.2).
  - The caller alternates `reverse` between steps.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_split_sweeps.py
@pytest.mark.parametrize("U", [1.5, 2.5])
@pytest.mark.parametrize("reverse", [False, True])
def test_polar_row_regression(U, reverse):
    # C4: CartesianGrid((6,16),(1,1),(False,True)); discretely non-divergent Courant numbers from a corner
    # streamfunction exactly as in docs/superpowers/specs/evidence/2026-12-12-2d-positivity/lr_polar.py
    # (amp 0.15; top-row c_x 1.3–1.7 for U=1.5 and 2.1–2.9 for U=2.5), 50 seeds, q random 0/1, mass ≡ 1,
    # centred4: limiter "monotone" → q in [0,1] ± 1e-13; "positive" → q >= -1e-14
def test_uniform_q_divergent_2d():      # E2: Cartesian and LatLon (gl L=16), random divergent ordered Courant: q ≡ 0.7 to 1e-13
def test_conservation_latlon():         # E1: gl L=16, random winds, 20 steps alternating reverse: Σ mass·q rtol 1e-13
def test_multiple_tracers():            # q (3, nlat, nlon) == three single calls
def test_row_order_independent():       # same physical problem north_first True/False → mirrored results, 1e-13
def test_latlon_polar_faces_closed():   # F3/E3: ffsl_sweep on axis -2 of a gl L=16 grid returns mass_flux exactly 0
                                        # at faces 0 and nlat; polar rows' edge pairs equal edge_pairs with
                                        # grid.open_cells(-2) (reduced order), and differ from the unreduced ones

# tests/test_sphere_transport.py  (all @pytest.mark.slow)
@pytest.mark.parametrize("alpha", [0.0, np.pi/2 - 0.05, np.pi/2])
def test_solid_body_rotation_order(alpha):
    # B5: gl L = 32, 64, 128; u = u0(cosφ cosα + sinφ cosλ sinα), v = -u0 sinλ sinα, u0 = 2πa/(12 days);
    # q0 = 0.95·exp(-5|X - X0|²), X unit vectors, X0 at (λ, φ) = (3π/2, 0); mass = cell_measure (δp ≡ 1);
    # faces_from_centres(order=4); dt fixed by u0 and the grid, the same for every alpha: the dt at which the
    # alpha = π/2 field has max|courant_y| = 0.5, rounded to whole steps per 12 days (at alpha = 0, v ≡ 0, so a
    # dt taken from that alpha's own courant_y would divide by zero). Measured: 212/421/839 steps, max|c_x| 5/10/20,
    # largest c_{k+1} - c_k along a row 0.50, so the sweeps never trip check_courant;
    # alternate reverse; after 12 days l2 = sqrt(Σ A (q-q0)²)/sqrt(Σ A q0²): both log2 ratios >= 1.8;
    # Σ mass·q conserved rtol 1e-12
def test_deformational_gaussian_hills_order():
    # B5: Lauritzen et al. (2012) non-divergent deformational flow (period T = 12 days) with the two smooth
    # Gaussian hills, gl L = 32, 64, 128, limiter=None, alternate reverse, one period:
    # normalised l2 order >= 1.8 (both ratios). Copy winds and hills from that paper; cite equation numbers.
def test_slotted_cylinders_bounded():
    # C3: Lauritzen et al. (2012) non-divergent deformational flow and slotted cylinders, gl L=64,
    # limiter "monotone": min/max within initial bounds ± 1e-13·range every step.
    # Copy winds and initial condition from that paper; cite its equation numbers in the docstring.
def test_divergent_flow_positive():
    # D1: Lauritzen et al. (2012) divergent deformational flow, cosine bells on zero background, gl L=64,
    # limiter "positive": min q >= -1e-14·max q every step
```

JAX file:
- parity of one `split_sweeps` step under `jit` (Cartesian and LatLon);
- vmap over a batch axis;
- `test_grad_wrt_wind_scale`: g(s) = Σ A·q·w after 4 steps with Courant numbers scaled by s, using a smooth hill, centred4 and `limiter=None`, with Courant numbers away from integers. `jax.grad` must match a central difference (h = 1e-6) to rtol 1e-5 (H3).

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement `split_sweeps`.**
- [ ] **Step 4: Run the fast files, then the slow sphere tests.** Run `conda run -n climt python -m pytest tests/test_split_sweeps.py tests/test_split_sweeps_jax.py -q`, then `conda run -n climt python -m pytest tests/test_sphere_transport.py -q -m slow`. Expected: PASS. Record the measured orders in comments.
- [ ] **Step 5: Commit.** `git commit -m "feat: mass-consistent split sweeps on Cartesian and lat-lon grids"`

### Task 13: Vertical sweep and the 3-D split step

**Files:**
- Modify: `climt_fv/transport.py` (add `vertical_ffsl`; extend `split_sweeps`)
- Test: `tests/test_vertical.py`, `tests/test_vertical_jax.py`

**Interfaces:**
- Consumes: `ffsl_sweep`, `check_mass_flux`, `LatLonGrid` with `nlev`.
- Produces:
  - `transport.vertical_ffsl(mass, q, grid, vertical_mass_flux, *, axis=-3, scheme="centred4", limiter="positive", eps=None, p=2, max_whole_cells=1) -> (mass, q)`. It is `ffsl_sweep` on `axis` (default −3) in mode 2: bounded, with closed top and bottom. A walled 1-D `CartesianGrid` column with `axis=-1` works the same way, which the column tests use.
    - `vertical_mass_flux` has shape (nlev+1, …), is an amount per step, and is positive toward increasing level index.
    - Its end faces must be 0.
  - `split_sweeps(..., vertical_mass_flux=None, max_whole_cells_z=1)`. When the flux is given the order is x, y, z; with `reverse=True` it is z, y, x.

- [ ] **Step 1: Write the failing tests**

```python
def test_vertical_uniform_q():        # E2: random positive column masses, divergent fluxes, Courant up to 2.5,
                                      # max_whole_cells=3: q ≡ 0.7 to 1e-13; Σ_levels mass conserved rtol 1e-13
def test_vertical_bounds_and_positivity():   # sharp profile: "monotone" within bounds; "positive" >= 0
def test_vertical_whole_cell_bound_checked():# check_mass_flux raises when the flux needs 3 whole cells and the bound is 1
def test_3d_uniform_q_and_conservation():    # gl L=16, nlev=8, all three sweeps, both orders: q uniform, Σ mass·q rtol 1e-13
def test_gfs_like_shapes():                  # 3 tracers (3, nlev, nlat, nlon), δp from hybrid-like profile: shapes kept, finite
```

JAX file: parity of a 3-D `split_sweeps` step under `jit`.

- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: vertical FFSL sweep and 3-D split step"`

### Task 14: Examples, README, full suite

**Files:**
- Create: `examples/solid_body_rotation.py`, `examples/deformational_flow.py`, `tests/test_examples.py`
- Modify: `README.md`, `climt_fv/__init__.py` (re-export the public API)

**Interfaces:**
- Consumes: the whole public API.
- Produces:
  - Each example defines `main(L=32, days=12.0, plot=False) -> dict` with keys `"l2"`, `"min"`, `"max"` and `"mass_drift"`, and `argparse` under `__main__`.
    - `days` is how long to integrate. The flow's period stays fixed at 12 days (one revolution, or one Nair–Lauritzen deformation cycle), so `main(L=16, days=1.0)` runs the first day of the 12-day flow.
    - `"l2"` is the error against the initial field, meaningful only when `days` is a whole number of periods; otherwise it is reported as `nan`.
  - Plotting imports matplotlib inside `main` only when `plot=True`.
  - `climt_fv/__init__.py` re-exports `edge_pairs`, `HALO`, `apply_limiter`, `split_sweeps`, `ffsl_sweep`, `vertical_ffsl`, `two_field_update`, `check_courant`, `check_mass_flux`, `mol_step`, `mol_tendency`, `ssp_rk3`, `ws_rk3`, `JaxPrecisionError`, `CartesianGrid` and `LatLonGrid`. The check functions and the two-field update are what JAX callers and the GFS adapter use directly (spec §5.6.2, §6.1). All of these use NumPy only at import time.

- [ ] **Step 1: Write the failing test.** `tests/test_examples.py`: each example's `main(L=16, days=1.0)` returns finite `"min"`, `"max"` and `"mass_drift"`, with `abs(mass_drift) < 1e-12`.
- [ ] **Step 2: Run and confirm failure.**
- [ ] **Step 3: Write both examples and the README.** The README covers installation from a clone (`pip install -e ".[jax]"`; a PyPI release comes later), a 15-line usage snippet that advects a hill on a GL grid, and links to the spec and this plan.
- [ ] **Step 4: Run everything.**
  - `conda run -n climt python -m pytest -q`: all PASS, including `jax` and `slow`.
  - `conda run -n climt python -m pytest tests/test_import_hygiene.py -q`: PASS.
- [ ] **Step 5: Commit.** `git commit -m "docs: examples and README for milestone 1"`
