"""WS-RK3 with acoustic sub-steps (dycore spec §8, library spec §5.8).

The problem is 1-D linear advection-acoustics on periodic cells,
∂u/∂t = −U ∂u/∂x − c ∂p/∂x and ∂p/∂t = −U ∂p/∂x − c ∂u/∂x: advection is slow,
the c terms are the forward-backward fast step.

There is no pointwise second-order test against the exact solution, on
purpose: forward-backward sub-steps leave u and p offset by half a sub-step,
so that error only halves with Δt on a correct scheme."""

import numpy as np
import pytest

from climt_fv._xp import namespace, tree_map
from climt_fv.integrate import ws_rk3, ws_rk3_substeps
from tests.helpers import assert_tree_allclose

N, DX, U, C, NS = 64, 1000.0, 10.0, 300.0, 6
X = DX * np.arange(N)


def ddx(f):
    xp = namespace(f)
    return (xp.roll(f, -1) - xp.roll(f, 1)) / (2.0 * DX)


def slow_rhs(state):
    """Advective tendency; ``aux`` is the stage's state."""
    u, p = state
    return (-U * ddx(u), -U * ddx(p)), state


def acoustic(y, slow, aux, dtau):
    """Forward-backward step; ``flux[i]`` is at the face between cells i and i+1."""
    u, p = y
    u = u + dtau * (slow[0] - C * ddx(p))
    flux = 0.5 * C * (u + namespace(u).roll(u, -1))
    return (u, p + dtau * (slow[1] - face_divergence(flux))), flux


def face_divergence(flux):
    return (flux - namespace(flux).roll(flux, 1)) / DX


def initial_state():
    k = 2.0 * np.pi / (N * DX)
    return (np.sin(k * X) + 0.3 * np.cos(5 * k * X), np.exp(-((X - 32 * DX) / (6 * DX)) ** 2))


def acoustic_step(state, dt):
    return ws_rk3(state, slow_rhs, dt, fast_step=acoustic, n_substeps=NS)


def recorded_step(state, dt):
    """The step's result and the (y, slow, aux, dtau) of each fast step."""
    calls = []

    def spy(y, slow, aux, dtau):
        calls.append((y, slow, aux, dtau))
        return acoustic(y, slow, aux, dtau)

    return ws_rk3(state, slow_rhs, dt, fast_step=spy, n_substeps=NS), calls


def test_trivial_fast_step_reduces_to_ws_rk3():
    def trivial(y, slow, aux, dtau):
        return tree_map(lambda a, s: a + dtau * s, y, slow), 0.0

    state = initial_state()
    plain, _ = ws_rk3(state, slow_rhs, 4.0)
    split, flux = ws_rk3(state, slow_rhs, 4.0, fast_step=trivial, n_substeps=NS)
    assert_tree_allclose(split, plain, rtol=1e-13)
    assert flux == 0.0


@pytest.mark.parametrize("n_s", [2, 4, 6, 12])
def test_substep_rule(n_s):
    rule = ws_rk3_substeps(n_s)
    assert [count for count, _ in rule] == [1, n_s // 2, n_s]
    np.testing.assert_allclose([count * dtau for count, dtau in rule], [1 / 3, 1 / 2, 1], rtol=1e-15)


@pytest.mark.parametrize("n_s", [3, 0, 2.0])
def test_invalid_substeps_raise(n_s):
    with pytest.raises(ValueError, match="even integer >= 2"):
        ws_rk3_substeps(n_s)
    with pytest.raises(ValueError, match="even integer >= 2"):
        ws_rk3(initial_state(), slow_rhs, 4.0, fast_step=acoustic, n_substeps=n_s)


def test_fast_step_and_n_substeps_go_together():
    with pytest.raises(ValueError, match="even integer >= 2"):
        ws_rk3(initial_state(), slow_rhs, 4.0, fast_step=acoustic)
    with pytest.raises(ValueError, match="without fast_step"):
        ws_rk3(initial_state(), slow_rhs, 4.0, n_substeps=NS)


def test_aux_is_the_stage_value():
    state, dt = initial_state(), 4.0

    def stage(stage_value, count, dtau):
        y = state
        for _ in range(count):
            y, _ = acoustic(y, slow_rhs(stage_value)[0], None, dtau)
        return y

    u1 = stage(state, 1, dt / 3.0)
    u2 = stage(u1, NS // 2, dt / NS)
    _, calls = recorded_step(state, dt)
    expected = [state] + [u1] * (NS // 2) + [u2] * NS
    assert len(calls) == len(expected)
    for (_, slow, aux, _), value in zip(calls, expected):
        assert_tree_allclose(aux, value, rtol=1e-13)
        assert_tree_allclose(slow, slow_rhs(value)[0], rtol=1e-13)
    for first in (0, 1, 1 + NS // 2):  # every stage restarts from uⁿ
        assert_tree_allclose(calls[first][0], state, rtol=0.0, atol_scale=0.0)


def test_time_mean_flux_is_mass_consistent():
    state, dt = initial_state(), 4.0
    (new, flux), calls = recorded_step(state, dt)
    slow_p = slow_rhs(calls[-1][2])[0][1]
    assert_tree_allclose(new[1], state[1] - dt * face_divergence(flux) + dt * slow_p, rtol=1e-13)
    assert np.max(np.abs(new[1] - state[1])) > 0.1


def followed_step(state, dt, sub_steps):
    """A step of (u, p, q) in which only ``after_stage`` moves q, by the flux and the slow rate that moved p."""
    lengths = []

    def rhs(stage):
        slow, _ = slow_rhs(stage[:2])
        flux = 0.5 * C * (stage[0] + namespace(stage[0]).roll(stage[0], -1))
        if sub_steps:
            return (*slow, 0.0), None
        return (slow[0] - C * ddx(stage[1]), slow[1] - face_divergence(flux), 0.0), flux

    def fast_step(y, slow, aux, dtau):
        new, flux = acoustic(y[:2], slow[:2], aux, dtau)
        return (*new, y[2]), flux

    def after_stage(start, stage, new, flux, length):
        lengths.append(length)
        assert np.array_equal(new[2], start[2])         # nothing else has moved q in this stage
        moved = start[2] + length * (-U * ddx(stage[2]) - face_divergence(flux))
        return (*new[:2], moved)

    split = {"fast_step": fast_step, "n_substeps": NS} if sub_steps else {}
    return ws_rk3(state, rhs, dt, after_stage=after_stage, **split)[0], lengths


@pytest.mark.parametrize("sub_steps", [False, True])
def test_a_field_moved_after_each_stage_follows_the_field_that_the_stage_moved(sub_steps):
    u, p = initial_state()
    dt = 4.0 if sub_steps else 1.0
    (_, new_p, q), lengths = followed_step((u, p, p), dt, sub_steps)
    np.testing.assert_allclose(q, new_p, rtol=0, atol=1e-14)
    assert np.max(np.abs(new_p - p)) > 0.05
    np.testing.assert_allclose(lengths, [dt / 3, dt / 2, dt], rtol=1e-15)


def wavenumbers(mode):
    """k and the centred difference's κ = sin(kΔx)/Δx."""
    k = 2.0 * np.pi * mode / (N * DX)
    return k, np.sin(k * DX) / DX


def amplification(mode, dt):
    """G such that one step maps (û, p̂) e^{ikx} to G (û, p̂) e^{ikx}."""
    wave = np.exp(1j * wavenumbers(mode)[0] * X)
    columns = []
    for start in ((wave, 0.0 * wave), (0.0 * wave, wave)):
        new, _ = acoustic_step(start, dt)
        ratios = np.array(new) / wave
        np.testing.assert_allclose(ratios, ratios[:, :1] * np.ones(N), rtol=0, atol=1e-12)
        columns.append(ratios[:, 0])
    return np.array(columns).T


@pytest.mark.parametrize("mode", [2, 8])
def test_matches_discrete_dispersion_relation(mode):
    dt = 4.0
    kappa = wavenumbers(mode)[1]
    stage_value = np.eye(2)
    for count, dtau in ((1, dt / 3.0), (NS // 2, dt / NS), (NS, dt / NS)):
        a = -1j * kappa * C * dtau
        fast = np.array([[1.0, a], [a, 1.0 + a**2]])
        source = np.array([[dtau, 0.0], [a * dtau, dtau]])
        slow = -1j * U * kappa * stage_value
        y = np.eye(2)
        for _ in range(count):
            y = fast @ y + source @ slow
        stage_value = y
    np.testing.assert_allclose(amplification(mode, dt), stage_value, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", [2, 8])
def test_wave_speeds_second_order(mode):
    kappa = wavenumbers(mode)[1]

    def error_rate(dt):
        eig = np.linalg.eigvals(amplification(mode, dt))
        assert np.max(np.abs(eig)) <= 1.0 + 1e-12
        exact = np.exp(-1j * (U + np.array([C, -C])) * kappa * dt)
        return min(np.max(np.abs(eig - exact)), np.max(np.abs(eig[::-1] - exact))) / dt

    assert error_rate(4.0) / error_rate(2.0) >= 3.5
