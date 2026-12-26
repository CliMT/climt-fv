"""``column_diffusion`` against exact solutions of the diffusion equation, and its budgets.

Heights are from the ground, index 0 at the ground. The tests that need special functions take them from ``scipy``.
"""

import numpy as np
import pytest

from climt_fv import column_diffusion

DEPTH = 1000.  # m
DIFFUSIVITY = 10.  # m2/s
ICE_CONDUCTIVITY, ICE_CAPACITY = 2.2, 917. * 2106.  # W/m/K, J/m3/K
SNOW_CONDUCTIVITY, SNOW_CAPACITY = 0.31, 330. * 2106.


def grid(n, depth, stretch=False):
    """Edges, centres and thicknesses of ``n`` layers over ``depth``, finest at the ground if stretched."""
    s = np.linspace(0., 1., n + 1)
    edges = depth * (np.expm1(3 * s) / np.expm1(3) if stretch else s)
    return edges, 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)


def layer_means(antiderivative, edges):
    return np.diff(antiderivative(edges)) / np.diff(edges)


def march(c, mass, conductance, flux, dt, steps, **ends):
    for _ in range(steps):
        c, fluxes = column_diffusion(c, mass, conductance, flux, dt, **ends)
    return c, fluxes


def without_time_error(c, mass, conductance, duration, steps):
    """The closed column after ``duration``, with backward Euler's own error removed by Richardson extrapolation."""
    closed = np.zeros(len(c) + 1)
    one, two, four = (march(c, mass, conductance, closed, duration / m, m)[0] for m in (steps, 2 * steps, 4 * steps))
    return (4 * (2 * four - two) - (2 * two - one)) / 3


def orders(errors):
    """The order between each pair of successive refinements by two."""
    errors = np.asarray(errors)
    return np.log2(errors[:-1] / errors[1:])


def order(errors):
    return orders(errors)[-1]


def cosine_error(n, steps, stretch=False, remove_time_error=False):
    """A cosine mode between closed ends, constant diffusivity: it decays without changing shape."""
    duration = 2e4
    edges, centres, thickness = grid(n, DEPTH, stretch)
    exact = layer_means(lambda z: DEPTH / np.pi * np.sin(np.pi * z / DEPTH), edges)
    conductance = DIFFUSIVITY / np.diff(centres)
    if remove_time_error:
        c = without_time_error(exact, thickness, conductance, duration, steps)
    else:
        c = march(exact, thickness, conductance, np.zeros(n + 1), duration / steps, steps)[0]
    return abs(c - exact * np.exp(-DIFFUSIVITY * (np.pi / DEPTH)**2 * duration)).max()


def test_decaying_cosine_is_second_order_in_space():
    errors = [cosine_error(n, 200, remove_time_error=True) for n in (10, 20, 40, 80)]
    assert 1.95 < order(errors) < 2.05


def test_decaying_cosine_on_stretched_layers():
    errors = [cosine_error(n, 200, stretch=True, remove_time_error=True) for n in (10, 20, 40, 80)]
    rising = orders(errors)
    assert rising[-1] > 1.85 and rising[0] < rising[-1]


def test_decaying_cosine_is_first_order_in_time():
    errors = [cosine_error(640, steps) for steps in (10, 20, 40, 80)]
    assert 0.95 < order(errors) < 1.05


def test_boundary_layer_diffusivity():
    """K = 4 K0 x (1 - x), with x the height over the depth, vanishes at both ends; the Legendre polynomial of degree
    l is a mode that decays at 4 K0 l (l + 1) / depth**2."""
    special = pytest.importorskip("scipy.special")
    peak, degree, duration = 40., 3, 2000.

    def error(n):
        edges, centres, thickness = grid(n, DEPTH)

        def antiderivative(z):
            s = 2 * z / DEPTH - 1
            return DEPTH / 2 * ((special.eval_legendre(degree + 1, s) - special.eval_legendre(degree - 1, s))
                                / (2 * degree + 1))

        start = layer_means(antiderivative, edges)
        x = edges[1:-1] / DEPTH
        c = without_time_error(start, thickness, 4 * peak * x * (1 - x) / np.diff(centres), duration, 200)
        decay = np.exp(-4 * peak * degree * (degree + 1) / DEPTH**2 * duration)
        return abs(c - start * decay).max()

    assert order([error(n) for n in (10, 20, 40, 80)]) > 1.9


def ice_column(n=80, depth=8.):
    edges, centres, thickness = grid(n, depth, stretch=True)
    return centres, thickness, ICE_CAPACITY * thickness, ICE_CONDUCTIVITY / np.diff(centres)


def test_half_space_under_a_steady_flux():
    """Carslaw and Jaeger (1959), section 2.9."""
    special = pytest.importorskip("scipy.special")
    surface_flux, duration, steps = 100., 2 * 86400., 1600
    z, _, mass, conductance = ice_column()
    flux = np.zeros(len(z) + 1)
    flux[0] = surface_flux
    c, _ = march(np.zeros(len(z)), mass, conductance, flux, duration / steps, steps)
    reach = 2 * np.sqrt(ICE_CONDUCTIVITY / ICE_CAPACITY * duration)
    x = z / reach
    exact = surface_flux * reach / ICE_CONDUCTIVITY * (np.exp(-x * x) / np.sqrt(np.pi) - x * special.erfc(x))
    relative_error = abs(c - exact).max() / (surface_flux * reach / ICE_CONDUCTIVITY / np.sqrt(np.pi))
    assert relative_error < 3e-4


def test_half_space_with_a_bulk_flux():
    """Heat enters as exchange * (1 - surface value); Carslaw and Jaeger (1959), section 2.7."""
    special = pytest.importorskip("scipy.special")
    exchange, duration, steps = 20., 2 * 86400., 1600
    z, thickness, mass, conductance = ice_column()
    # the exchange with the air in series with the half layer between the surface and the lowest centre
    in_series = 1 / (1 / exchange + 0.5 * thickness[0] / ICE_CONDUCTIVITY)
    c, fluxes = march(np.zeros(len(z)), mass, conductance, np.zeros(len(z) + 1), duration / steps, steps,
                      first=(in_series, 1.))
    diffusivity = ICE_CONDUCTIVITY / ICE_CAPACITY
    reach = 2 * np.sqrt(diffusivity * duration)
    ratio = exchange / ICE_CONDUCTIVITY
    growth = np.exp(ratio**2 * diffusivity * duration)
    argument = ratio * np.sqrt(diffusivity * duration)
    exact = special.erfc(z / reach) - np.exp(ratio * z) * growth * special.erfc(z / reach + argument)
    exact_flux = exchange * growth * special.erfc(argument)
    exact_surface = 1 - exact_flux / exchange
    surface = 1 - fluxes[0] / exchange
    relative_error = max(abs(c - exact).max(), abs(surface - exact_surface)) / exact_surface
    flux_error = abs(fluxes[0] / exact_flux - 1)
    assert relative_error < 3e-4 and flux_error < 3e-4


def test_snow_on_ice_after_sudden_contact():
    """Two half-spaces at 0 (ice) and 1 (snow): the interface takes the value set by the two effusivities."""
    special = pytest.importorskip("scipy.special")
    duration, half = 86400., 2.

    def error(n, steps):
        _, z, thickness = grid(2 * n, 2 * half)
        z = z - half
        snow = z > 0
        conductivity = np.where(snow, SNOW_CONDUCTIVITY, ICE_CONDUCTIVITY)
        capacity = np.where(snow, SNOW_CAPACITY, ICE_CAPACITY)
        conductance = 1 / (0.5 * thickness[:-1] / conductivity[:-1] + 0.5 * thickness[1:] / conductivity[1:])
        c, _ = march(snow * 1., capacity * thickness, conductance, np.zeros(2 * n + 1), duration / steps, steps)
        ice_part = np.sqrt(ICE_CONDUCTIVITY * ICE_CAPACITY)
        snow_part = np.sqrt(SNOW_CONDUCTIVITY * SNOW_CAPACITY)
        interface = snow_part / (ice_part + snow_part)
        x = z / (2 * np.sqrt(conductivity / capacity * duration))
        exact = np.where(snow, interface + (1 - interface) * special.erf(x), interface * special.erfc(-x))
        return abs(c - exact).max()

    assert order([error(20 * m, 50 * m * m) for m in (1, 2, 4)]) > 1.9


def test_both_faces_held_gives_the_series_resistance_flux():
    n, held = 12, 1e4
    rng = np.random.default_rng(1)
    conductance = rng.uniform(0.5, 2., n - 1)
    low, high = 300., 250.
    # one step so long that the storage no longer counts
    _, fluxes = column_diffusion(np.full(n, 270.), np.ones(n), conductance, np.zeros(n + 1), 1e12,
                                 first=(held, low), last=(held, high))
    expected = np.full(n + 1, (low - high) / (2 / held + (1 / conductance).sum()))
    np.testing.assert_allclose(fluxes, expected, rtol=1e-8)


def test_a_large_exchange_holds_the_end_layer_and_the_budget_closes():
    n, dt, target = 10, 900., 300.3
    c, mass, conductance = np.linspace(280., 250., n), np.full(n, 100.), np.ones(n - 1)
    exchange = 1e6 * conductance[0]
    new, fluxes = column_diffusion(c, mass, conductance, np.zeros(n + 1), dt, first=(exchange, target))
    assert abs(target - new[0]) <= 1e-6 * abs(target - c).max()
    # one rounding of new, of size eps |c|, moves the end flux by exchange eps |c| and the content's change per second
    # by mass / dt eps |c| in each layer; 4 allows for the few roundings of the solve
    tolerance = 4 * np.finfo(float).eps * target * (exchange + mass.sum() / dt)
    assert abs(fluxes[0] - (mass * (new - c)).sum() / dt) <= tolerance


@pytest.mark.parametrize("number", (1e2, 1e5, 1e8))  # K dt / dz**2
def test_a_step_profile_never_overshoots(number):
    c = (np.arange(40) < 13) * 1.
    new, _ = column_diffusion(c, np.ones(40), np.full(39, number), np.zeros(41), 1.)
    assert new.min() >= c.min() - 1e-12 and new.max() <= c.max() + 1e-12


def random_column(shape, seed=2, values=(1., 2.)):
    """``(c, mass, conductance, flux, dt, first, last)`` with both ends implicit.

    ``c`` and the targets lie in ``values``, by default of order one: a flux is rebuilt from the difference of two
    layers, so where it nearly vanishes its relative round-off grows with the size of ``c``."""
    rng = np.random.default_rng(seed)
    n, columns = shape[0], shape[1:]
    c = rng.uniform(*values, shape)
    mass = rng.uniform(50., 500., shape)
    conductance = rng.uniform(0.01, 5., (n - 1, *columns))
    flux = rng.uniform(-1., 1., (n + 1, *columns))
    first = rng.uniform(0.1, 2., columns), rng.uniform(*values, columns)
    last = rng.uniform(0.1, 2., columns), rng.uniform(*values, columns)
    return c, mass, conductance, flux, 900., first, last


SHAPES = ((1,), (2, 3), (9,), (9, 4), (9, 2, 3))


@pytest.mark.parametrize("shape", SHAPES)
def test_each_layer_changes_by_the_difference_of_the_returned_fluxes(shape):
    c, mass, conductance, flux, dt, first, last = random_column(shape)
    new, fluxes = column_diffusion(c, mass, conductance, flux, dt, first, last)
    assert new.shape == shape and fluxes.shape == flux.shape
    np.testing.assert_allclose(mass * (new - c) / dt, fluxes[:-1] - fluxes[1:], atol=1e-11 * abs(fluxes).max())


@pytest.mark.parametrize("shape", SHAPES)
def test_the_column_does_not_care_which_end_is_up(shape):
    c, mass, conductance, flux, dt, first, last = random_column(shape)
    new, fluxes = column_diffusion(c, mass, conductance, flux, dt, first, last)
    flipped, flipped_fluxes = column_diffusion(c[::-1], mass[::-1], conductance[::-1], -flux[::-1], dt, last, first)
    np.testing.assert_allclose(flipped[::-1], new, rtol=1e-13)
    np.testing.assert_allclose(-flipped_fluxes[::-1], fluxes, rtol=0, atol=1e-11 * abs(fluxes).max())


def test_the_inputs_are_not_changed():
    c, mass, conductance, flux, dt, first, last = random_column((9, 4))
    arrays = (c, mass, conductance, flux, *first, *last)
    copies = [a.copy() for a in arrays]
    column_diffusion(c, mass, conductance, flux, dt, first, last)
    for array, copy in zip(arrays, copies):
        np.testing.assert_array_equal(array, copy)
