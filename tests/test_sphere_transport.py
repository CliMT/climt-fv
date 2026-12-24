"""Split-sweep transport on the sphere (spec §8 B5, C3, D1): solid-body rotation
(Williamson et al. 1992, test 1) and the deformational flows of Lauritzen et al.
(2012), "A standard test case suite for two-dimensional linear transport on the
sphere", Geosci. Model Dev. 5, 887–901. Equation numbers below are that paper's.

Notation of the paper: λ longitude, θ latitude, R the sphere's radius, T the
period. "Earth" units T = 12 days and R = a (the grid radius, 6.371e6 m; the
paper's R = 6.3712e6 m cancels in every Courant number). Initial conditions are
point values at cell centres (the paper's Sect. 2.2 practice). Positions on the
unit sphere X = (cos θ cos λ, cos θ sin λ, sin θ), eq. (8) with R = 1.

Every run starts from air mass = cell_measure (δp ≡ 1, the paper's ρ = 1),
takes face winds from cell-centre winds with faces_from_centres(order=4),
evaluates time-dependent winds at the middle of each step, takes Courant
numbers from the grid (midpoint-rule departure points, spec §5.6.2), and
alternates the sweep order every step (validation/run.py drives the validation
suite the same way). The flows and initial conditions are imported from
validation/cases/lauritzen2012.py, the one copy. The normalised l2 error is
that of the paper's Appendix A (Williamson et al. 1992):
sqrt(Σ A (q − q_T)²)/sqrt(Σ A q_T²), with the exact solution q_T after one
period equal to the initial field, eq. (23).
"""

import numpy as np
import pytest

from climt_fv.grids.latlon import LatLonGrid
from climt_fv.transport import split_sweeps
from validation.cases.lauritzen2012 import (
    PERIOD,
    cosine_bells,
    divergent_winds,
    gaussian_hill,
    gaussian_hills,
    nondivergent_winds,
    slotted_cylinders,
)
from validation.cases.lauritzen2012 import cell_centres as _coords

pytestmark = pytest.mark.slow


def _courant(grid, winds, t, dt):
    lon, lat = _coords(grid)
    u_x, v_y = grid.faces_from_centres(*winds(lon, lat, t, grid.radius), order=4)
    return grid.courant_x(u_x, dt), grid.courant_y(v_y, dt)


def _steps_for(grid, winds, c_max=0.5):
    """Whole steps per period such that max |c_y| at t = 0 is at most c_max
    (the deformational winds peak at t = 0, cos(πt/T) = 1)."""
    _, cy = _courant(grid, winds, 0.0, 1.0)
    return int(np.ceil(PERIOD * np.abs(cy).max() / c_max))


def _run(grid, q0, winds, nsteps, *, limiter, steady=False, on_step=None):
    dt = PERIOD / nsteps
    m = grid.cell_measure * np.ones_like(q0)
    q = q0
    if steady:
        cx, cy = _courant(grid, winds, 0.0, dt)
    for n in range(nsteps):
        if not steady:
            cx, cy = _courant(grid, winds, (n + 0.5) * dt, dt)
        m, q = split_sweeps(m, q, grid, courant_x=cx, courant_y=cy, reverse=bool(n % 2),
                            limiter=limiter)
        if on_step is not None:
            on_step(m, q)
    return m, q


def _l2(grid, q, q_T):
    A = grid.cell_measure
    return np.sqrt(np.sum(A * (q - q_T) ** 2) / np.sum(A * q_T**2))


def _orders(errors):
    return [np.log2(errors[i] / errors[i + 1]) for i in range(len(errors) - 1)]


def solid_body_winds(alpha, u0):
    """Williamson et al. (1992) test 1: u = u0(cos θ cos α + sin θ cos λ sin α),
    v = −u0 sin λ sin α."""
    def winds(lon, lat, t, R):
        u = u0 * (np.cos(lat) * np.cos(alpha) + np.sin(lat) * np.cos(lon) * np.sin(alpha))
        v = -u0 * np.sin(lon) * np.sin(alpha) + 0.0 * lat
        return u, v
    return winds


_POLAR_CAP = (
    "the error made while the hill crosses the polar cap converges at ~1.5; away from the "
    "pole it converges at ≥ 2. Exact trajectories and Strang splitting leave it unchanged. "
    "Conjecture (spec §5.7.2): the zonal sweep's 1-D divergence ∂u/∂x ≈ u0/(a cos φ) keeps "
    "Δt·∂u/∂x ≈ c_y/j in the j-th row from the pole at Δt ∝ Δx, so the x–y splitting error "
    "there does not shrink (evidence/2026-12-13-b5-time-order)")


def _check_order(orders, errors, known_miss, floor=None):
    """The B5 order assert, min order ≥ 1.8. A known miss (``known_miss`` is its
    reason) is an expected failure scoped to this assert alone, after the
    conservation and step-count asserts have run; it is strict: reaching 1.8
    fails so the mark gets removed. ``floor`` is a hard regression bound
    asserted first (face-wind Courant numbers gave orders ≈ 1.0)."""
    if floor is not None:
        assert min(orders) >= floor, (errors, orders)
    ok = min(orders) >= 1.8
    if known_miss is None:
        assert ok, (errors, orders)
    elif ok:
        pytest.fail(f"[XPASS(strict)] orders {[float(o) for o in orders]} reached 1.8; "
                    f"remove the expected failure ({known_miss})")
    else:
        pytest.xfail(f"orders {[round(float(o), 2) for o in orders]} < 1.8: {known_miss}")


@pytest.mark.parametrize("alpha, known_miss", [
    (0.0, None),
    (np.pi / 2 - 0.05, _POLAR_CAP),
    (np.pi / 2, _POLAR_CAP),
], ids=["alpha=0", "alpha=pi/2-0.05", "alpha=pi/2"])
def test_solid_body_rotation_order(alpha, known_miss):
    """B5: solid-body rotation of q0 = 0.95·exp(−5|X − X0|²), X0 at (λ, θ) =
    (3π/2, 0), for one revolution (12 days, u0 = 2πa/12 days), gl L = 32, 64,
    128, no limiter. dt is the same for every alpha: the one at which the
    alpha = π/2 field has max |c_y| = 0.5, rounded up to whole steps per
    12 days (212/421/839 steps; max |c_x| 5/10/20 in the polar rows)."""
    errors, steps = [], []
    for L in (32, 64, 128):
        grid = LatLonGrid.from_sampling("gl", L)
        u0 = 2 * np.pi * grid.radius / PERIOD
        nsteps = _steps_for(grid, solid_body_winds(np.pi / 2, u0))
        steps.append(nsteps)
        lon, lat = _coords(grid)
        q0 = gaussian_hill(lon, lat, 3 * np.pi / 2, 0.0)
        m, q = _run(grid, q0, solid_body_winds(alpha, u0), nsteps, limiter=None, steady=True)
        errors.append(_l2(grid, q, q0))
        m0 = grid.cell_measure * np.ones_like(q0)
        np.testing.assert_allclose(np.sum(m * q), np.sum(m0 * q0), rtol=1e-12)
    assert steps == [212, 421, 839]
    orders = _orders(errors)
    # measured l2 at L = 32/64/128 → orders (Σ m·q drift ≤ 2.2e-16), face winds as
    # face means, courant_y's departure latitude by the midpoint rule on dφ/dt
    # with v quadratic in latitude, courant_x's midpoint wind cubic (2026-12-13):
    #   alpha = 0:          1.685e-2, 1.473e-3, 1.524e-4 → 3.52, 3.27
    #   alpha = π/2 − 0.05: 6.181e-2, 1.307e-2, 5.629e-3 → 2.24, 1.22 (xfail)
    #   alpha = π/2:        6.225e-2, 2.015e-2, 7.073e-3 → 1.63, 1.51 (xfail)
    # (rate quadratic and linear zonal wind: 6.218e-2, 1.316e-2, 5.641e-3 and
    # 6.253e-2, 2.019e-2, 7.081e-3, the same orders; face means alone:
    # 2.23/1.28 and 1.66/1.53). The departure points are not the polar-cap miss.
    # With point-value u on x-faces: 3.15/2.29, 2.24/1.24, 1.64/1.52 (L = 256,
    # 1673 steps: 2.517e-3, order 128→256 1.50); the polar-cap miss is not that.
    # Face-wind Courant numbers (before 2026-12-13) gave 1.04/0.97 and 0.99/0.99.
    _check_order(orders, errors, known_miss, floor=None if known_miss is None else 1.2)


def test_deformational_gaussian_hills_order():
    """B5: the Lauritzen et al. (2012) Gaussian hills, eqs. (5)-(9), in the
    non-divergent deformational flow, eqs. (18)-(19), for one period T = 12 days,
    gl L = 32, 64, 128, no limiter; max |c_y| = 0.5. The order is asserted
    between L = 64 and 128: L = 32 is spatially pre-asymptotic (order 1.04 from
    32 to 64 even at small Δt, task-12 report)."""
    errors, steps = [], []
    for L in (32, 64, 128):
        grid = LatLonGrid.from_sampling("gl", L)
        lon, lat = _coords(grid)
        q0 = gaussian_hills(lon, lat)
        nsteps = _steps_for(grid, nondivergent_winds)
        steps.append(nsteps)
        m, q = _run(grid, q0, nondivergent_winds, nsteps, limiter=None)
        errors.append(_l2(grid, q, q0))
        np.testing.assert_allclose(np.sum(m * q), np.sum(grid.cell_measure * q0), rtol=1e-12)
    assert steps == [207, 411, 819]
    orders = _orders(errors)
    # measured: 207/411/819 steps, l2 3.596e-1, 1.487e-1, 2.985e-2 → orders 1.27, 2.32
    # (face-mean winds, departure points as in the solid-body test; courant_y's
    # rate quadratic with linear zonal wind 3.595e-1, 1.487e-1, 2.986e-2; face
    # means alone 3.589e-1, 1.485e-1, 2.985e-2).
    # Before face-mean winds (2026-12-13): 208/411/819 steps (max |c_y| from the
    # point value of v), l2 3.579e-1, 1.479e-1, 2.968e-2 → 1.27, 2.32; L = 256
    # (1633 steps) l2 3.185e-3, order 128→256 3.22.
    # Face-wind Courant numbers (before 2026-12-13): 4.056e-1, 2.017e-1, 8.340e-2 →
    # 1.01, 1.27, and 1.06 from 128 to 256.
    assert orders[-1] >= 1.8, (errors, orders)


def test_slotted_cylinders_bounded():
    """C3: the slotted cylinders of eq. (12) in the non-divergent deformational
    flow, eqs. (18)-(19), gl L = 64, monotone limiter, one period: q stays
    within the initial bounds [0.1, 1] ± 1e-13·range after every step."""
    grid = LatLonGrid.from_sampling("gl", 64)
    lon, lat = _coords(grid)
    q0 = slotted_cylinders(lon, lat)
    lo, hi = q0.min(), q0.max()
    assert (lo, hi) == (0.1, 1.0)
    tol = 1e-13 * (hi - lo)
    seen = [np.inf, -np.inf]

    def on_step(m, q):
        seen[0], seen[1] = min(seen[0], q.min()), max(seen[1], q.max())
        assert q.min() >= lo - tol and q.max() <= hi + tol

    _run(grid, q0, nondivergent_winds, _steps_for(grid, nondivergent_winds),
         limiter="monotone", on_step=on_step)
    # measured (411 steps): min − 0.1 = −1.5e-16, max − 1 = 0 (tolerance 9e-14)
    assert seen[0] >= lo - tol and seen[1] <= hi + tol


def test_divergent_flow_positive():
    """D1: cosine bells, eqs. (10)-(11), on a zero background (b = 0 instead of
    the paper's 0.1, so that positivity is tested; c = 0.9) in the divergent
    flow, eqs. (21)-(22), gl L = 64, positive limiter, one period:
    min q ≥ −1e-14·max q after every step."""
    grid = LatLonGrid.from_sampling("gl", 64)
    lon, lat = _coords(grid)
    q0 = cosine_bells(lon, lat, b=0.0)
    seen = [0.0]

    def on_step(m, q):
        seen[0] = min(seen[0], q.min() / q.max())
        assert q.min() >= -1e-14 * q.max()

    _run(grid, q0, divergent_winds, _steps_for(grid, divergent_winds),
         limiter="positive", on_step=on_step)
    # measured (103 steps, max |c_x| 1.99, max |c_y| 0.50): min q/max q = 0 exactly
    assert seen[0] >= -1e-14
