"""The run loop on a toy model, dy/dt = −k y with forward Euler, on NumPy."""

from typing import NamedTuple

import numpy as np
import pytest

from climt_fv.driver import RunResult, check_schedule, run, stop_points


class Pair(NamedTuple):
    """The toy state: two arrays of different shapes."""

    a: np.ndarray
    b: np.ndarray


def decay_step(state, t, dt, traced, static):
    """One forward-Euler step of y' = −k y, with ``traced`` = k. The model has no flux."""
    return Pair(*(y - dt * traced * y for y in state)), ()


def ramp_step(state, t, dt, traced, static):
    """One forward-Euler step of y' = k t, with ``traced`` = k. The flux is the tendency of each field and t."""
    flux = Pair(*(traced * t + 0.0 * y for y in state)), t
    return Pair(*(y + dt * f for y, f in zip(state, flux[0]))), flux


def finite(xp, state):
    return (xp.all(xp.isfinite(state.a)) & xp.all(xp.isfinite(state.b)),)


def finite_guard(n, dt, ok):
    if not bool(ok):
        raise FloatingPointError(f"step {n}: y is not finite (t = {n * dt} s)")


def above_floor(xp, state):
    return (xp.all(state.a > 0.45),)


def above_share(xp, state, traced, static):
    """Whether y is above a share of 1, ``static``, that shrinks with the rate ``traced``; and that floor."""
    floor = static[0] / (1.0 + traced)
    return xp.all(state.a > floor), floor + 0.0 * state.a[0]


def share_guard(n, dt, ok, floor):
    if not bool(ok):
        raise FloatingPointError(f"step {n}: y fell below {float(floor):.3f}")


def check_health_with_inputs(state):
    """y falls from 1 as 0.9^n with k = 1: below 0.9 / 2 at step 8."""
    kw = dict(health=above_share, guard=share_guard, traced=1.0, static=(0.9,), check_every=1, health_takes_inputs=True)
    run(decay_step, state, 0.1, 7, **kw)
    with pytest.raises(FloatingPointError, match="step 8: y fell below 0.450"):
        run(decay_step, state, 0.1, 9, **kw)
    with pytest.raises(FloatingPointError, match="step 0: y fell below 1.500"):
        run(decay_step, state, 0.1, 0, **{**kw, "static": (3.0,)})


def initial(m=4):
    return Pair(np.linspace(1.0, 2.0, m), np.linspace(-3.0, 5.0, 2 * m).reshape(2, m))


def test_numpy_matches_hand_loop():
    k, dt, n = 0.3, 0.1, 10
    y, saved = initial(), []
    for i in range(n):
        y = Pair(y.a - dt * k * y.a, y.b - dt * k * y.b)
        if (i + 1) % 4 == 0:
            saved.append(y)
    res = run(decay_step, initial(), dt, n, health=finite, guard=finite_guard, traced=k, save_every=4, check_every=3)
    assert isinstance(res, RunResult) and isinstance(res.state, Pair) and isinstance(res.snapshots, Pair)
    for got, want in zip(res.state, y):
        np.testing.assert_array_equal(got, want)
    for got, *want in zip(res.snapshots, *saved):
        np.testing.assert_array_equal(got, np.stack(want))
    assert res.flux == ()
    assert res.t == n * dt


def test_stop_points():
    assert stop_points(10, 4, 3) == [3, 4, 6, 8, 9, 10]
    assert stop_points(0, None, 200) == []


def test_nsteps_zero():
    y0 = initial()
    res = run(decay_step, y0, 0.1, 0, health=finite, guard=finite_guard, traced=0.3, save_every=2)
    for got, want in zip(res.state, y0):
        np.testing.assert_array_equal(got, want)
    assert res.flux is None
    assert res.t == 0
    assert res.snapshots.a.shape == (0, 4) and res.snapshots.b.shape == (0, 2, 4)


def check_ramp(state, nsteps):
    """Step n (from 0) of ``ramp_step`` starts at n dt, so y = y₀ + k dt² N(N − 1)/2 after N steps, and the flux
    returned is that of the last step, which starts at (N − 1) dt."""
    k, dt = 0.3, 0.1
    res = run(ramp_step, state, dt, nsteps, health=finite, guard=finite_guard, traced=k, check_every=3)
    for got, y0 in zip(res.state, initial()):
        np.testing.assert_allclose(got, y0 + k * dt**2 * nsteps * (nsteps - 1) / 2, rtol=0, atol=1e-14)
    assert res.t == nsteps * dt
    if nsteps == 0:
        assert res.flux is None
        return
    fields, t = res.flux
    np.testing.assert_allclose(t, (nsteps - 1) * dt, rtol=1e-14)
    for got, y0 in zip(fields, initial()):
        np.testing.assert_allclose(got, np.full_like(y0, k * (nsteps - 1) * dt), rtol=1e-14)


@pytest.mark.parametrize("nsteps", [0, 1, 7])
def test_time_dependent_step_with_flux(nsteps):
    check_ramp(initial(), nsteps)


def test_health_with_inputs():
    check_health_with_inputs(initial())


def test_guard_names_step():
    """y₀ = 1 and k dt = 0.1: 0.9⁷ = 0.478 is above the floor of 0.45 and 0.9⁸ = 0.430 is below it."""
    y0 = Pair(np.ones(3), np.ones(2))
    for check_every, named in ((5, "step 10:"), (1, "step 8:")):
        with pytest.raises(FloatingPointError) as info:
            run(decay_step, y0, 0.1, 50, health=above_floor, guard=finite_guard, traced=1.0, check_every=check_every)
        assert str(info.value).startswith(named)


@pytest.mark.parametrize("nsteps, save_every, check_every, name", [
    (-1, None, 200, "nsteps"),
    (2.0, None, 200, "nsteps"),
    (5, None, 0, "check_every"),
    (5, 0, 200, "save_every"),
])
def test_check_schedule(nsteps, save_every, check_every, name):
    with pytest.raises(ValueError, match=f"^{name} must be"):
        check_schedule(nsteps, save_every, check_every)
    with pytest.raises(ValueError, match=f"^{name} must be"):
        run(decay_step, initial(), 0.1, nsteps, health=finite, guard=finite_guard, traced=0.3,
            save_every=save_every, check_every=check_every)


def test_no_snapshot_of_a_python_scalar():
    """A snapshot may hold Python floats, also when the run is too short to save one."""
    out = run(decay_step, initial(), 0.1, 2, health=finite, guard=finite_guard, traced=0.3, save_every=5,
              snapshot=lambda state: {"sum": float(state.a.sum()), "a": state.a})
    assert out.snapshots["sum"].shape == (0,) and out.snapshots["a"].shape == (0, *np.shape(initial().a))
