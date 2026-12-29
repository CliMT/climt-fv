"""Adams–Bashforth steps of order 1 to 5."""

import numpy as np
import pytest

from climt_fv import adams_bashforth, ssp_rk3

ORDERS = (1, 2, 3, 4, 5)


def exact_history(rhs, solution, dt, order):
    """What the steps before t = 0 would have left, newest first, from the exact solution."""
    return tuple(rhs(solution(-k * dt)) for k in range(1, order))


@pytest.mark.parametrize("order", ORDERS)
def test_exact_for_a_tendency_that_is_a_polynomial_in_time(order):
    """Order k integrates polynomials of degree k - 1 exactly and the next one not: this fixes every coefficient."""
    dt = 0.5

    def error(degree):
        def rhs(state):
            time, _ = state
            return (np.ones(1), time**degree), ()

        history = exact_history(rhs, lambda t: (np.array([2.0 + t]), None), dt, order)
        (time, y), _, _ = adams_bashforth((np.array([2.0]), np.zeros(1)), rhs, dt, history)
        assert time[0] == pytest.approx(2.5, abs=1e-14)
        return abs(y[0] - (2.5**(degree + 1) - 2.0**(degree + 1)) / (degree + 1))

    for degree in range(order):
        assert error(degree) < 1e-13 * 2.5**degree
    assert error(order) > 1e-3


@pytest.mark.parametrize("order", ORDERS)
def test_order_of_convergence(order):
    """y' = -y², y = 1/(2 + t)."""
    def solution(t):
        return np.array([1.0 / (2.0 + t)])

    def rhs(y):
        return -y**2, ()

    errors = []
    for n in (20, 40):
        dt = 1.0 / n
        y, history = solution(0.0), exact_history(rhs, solution, dt, order)
        for _ in range(n):
            y, _, history = adams_bashforth(y, rhs, dt, history)
        errors.append(abs(y - solution(1.0))[0])
    assert np.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.25)


def test_third_order_can_start_from_runge_kutta_steps():
    """The way to start that the docstring gives."""
    def rhs(y):
        return -y**2, ()

    errors = []
    for n in (20, 40):
        dt, y, history = 1.0 / n, np.array([0.5]), ()
        for _ in range(2):
            history = (rhs(y), *history)
            y, _ = ssp_rk3(y, rhs, dt)
        for _ in range(n - 2):
            y, _, history = adams_bashforth(y, rhs, dt, history)
        errors.append(abs(y - 1.0 / 3.0)[0])
    assert np.log2(errors[0] / errors[1]) == pytest.approx(3, abs=0.25)


@pytest.mark.parametrize("order", ORDERS)
def test_the_step_flux_gives_the_step(order):
    """For a tendency linear in the flux, as for the other integrators; a tree of fields, each with its own flux."""
    rng = np.random.default_rng(3)
    dt = 0.01

    def rhs(state):
        flux = {name: a**2 for name, a in state.items()}
        return {name: np.roll(f, 1) - f for name, f in flux.items()}, flux

    state = {"h": rng.random(8), "q": rng.random((2, 8))}
    history = tuple(rhs({"h": rng.random(8), "q": rng.random((2, 8))}) for _ in range(order - 1))
    new, flux, _ = adams_bashforth(state, rhs, dt, history)
    for name in state:
        again = state[name] + dt * (np.roll(flux[name], 1) - flux[name])
        np.testing.assert_allclose(new[name], again, rtol=0, atol=1e-15)


def test_the_history_moves_on_by_one_step():
    def rhs(y):
        return 10.0 * y, 100.0 * y

    history = ((1.0, 2.0), (3.0, 4.0))
    _, _, after = adams_bashforth(7.0, rhs, 0.1, history)
    assert after == ((70.0, 700.0), (1.0, 2.0))
    assert history == ((1.0, 2.0), (3.0, 4.0))


def test_without_a_history_it_is_forward_euler():
    new, flux, history = adams_bashforth(2.0, lambda y: (-y, 5.0 * y), 0.25, ())
    assert (new, flux, history) == (1.5, 10.0, ())


def test_more_than_fifth_order_is_refused():
    with pytest.raises(ValueError, match="at most 4 earlier steps"):
        adams_bashforth(1.0, lambda y: (-y, ()), 0.1, ((0.0, ()),) * 5)


@pytest.mark.parametrize("order, limit", [(3, 0.7236), (4, 0.4300)])
def test_the_longest_step_for_waves(order, limit):
    """y' = iωy, the limits that the docstring gives: a little below y stays bounded, a little above it grows."""
    def size(omega_dt):
        def rhs(y):
            return 1j * omega_dt * y, ()

        y = np.array([1.0 + 0.0j])
        history = exact_history(rhs, lambda n: np.array([np.exp(1j * omega_dt * n)]), 1.0, order)
        for _ in range(20000):
            y, _, history = adams_bashforth(y, rhs, 1.0, history)
        return abs(y[0])

    assert size(0.995 * limit) < 1.5
    assert size(1.005 * limit) > 1e3
