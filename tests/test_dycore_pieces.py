"""The run loop, the acoustic sub-steps, the C-grid operators and the polar filter together: a rotating nonlinear
shallow-water model on a "dh" grid.

The slow part is the PV flux and the gradient of the kinetic energy. The fast part is the pressure gradient and the
divergence of the mass flux, which uses the stage's h. The filter is applied as ``polar_filter`` recommends: to the
momentum tendencies and to the mass fluxes. A uniform tracer moves with the flux that ``ws_rk3`` returns."""

import functools
from typing import NamedTuple

import numpy as np
import pytest

from climt_fv.cgrid import CGridMetrics, corner_vorticity, divergence, grad_to_faces, kinetic_energy, pv_flux, to_faces
from climt_fv.driver import run
from climt_fv.filters import polar_filter
from climt_fv.grids import LatLonGrid
from climt_fv.integrate import ws_rk3

RADIUS, GRAVITY, OMEGA, DEPTH = 6.371e6, 9.8, 7.292e-5, 5000.0
L, N_SUBSTEPS, DT = 24, 4, 3200.0
TRACER = 0.7
BOTH = ("momentum", "flux")  # the recommended use of the filter


class State(NamedTuple):
    u: np.ndarray
    v: np.ndarray
    h: np.ndarray
    tracer: np.ndarray  # tracer mass per unit area, h times the mixing ratio


@functools.lru_cache(maxsize=None)
def geometry(L, north_first):
    grid = LatLonGrid.from_sampling("dh", L, RADIUS, north_first=north_first)
    return grid, CGridMetrics.latlon(grid)


def step(state, t, dt, traced, static):
    """One step. ``static`` is (L, north_first, the fields to filter)."""
    L, north_first, filtered = static
    grid, m = geometry(L, north_first)
    gravity = traced
    f = 2.0 * OMEGA * np.sin(grid.lat_edges)[:, None]

    def maybe_filter(name, *fields):
        return tuple(polar_filter(a, grid) for a in fields) if name in filtered else fields

    def rhs(y):
        u, v, h = y
        h_corner = to_faces(to_faces(h, -1, m), -2, m, existing=True)
        q = (f + corner_vorticity(u, v, m)) / h_corner
        Cu, Cv = pv_flux(q, to_faces(h, -1, m) * u, to_faces(h, -2, m) * v, m, "energy")
        K = kinetic_energy(u, v, m)
        return (Cu - grad_to_faces(K, -1, m), Cv - grad_to_faces(K, -2, m)), h

    def fast_step(y, slow, h_stage, dtau):
        u, v, h = y
        du, dv = maybe_filter("momentum", slow[0] - gravity * grad_to_faces(h, -1, m),
                              slow[1] - gravity * grad_to_faces(h, -2, m))
        u, v = u + dtau * du, v + dtau * dv
        U, V = maybe_filter("flux", to_faces(h_stage, -1, m) * u, to_faces(h_stage, -2, m) * v)
        dh, = maybe_filter("mass tendency", -divergence(U, V, m))
        return (u, v, h + dtau * dh), (U, V)

    new, (U, V) = ws_rk3(state[:3], rhs, dt, fast_step=fast_step, n_substeps=N_SUBSTEPS)
    return State(*new, state.tracer - TRACER * dt * divergence(U, V, m)), (U, V)


def health(xp, state):
    return (xp.all(xp.isfinite(state.u)) & xp.all(xp.isfinite(state.v)) & (xp.min(state.h) > 0.0),)


def guard(n, dt, ok):
    if not bool(ok):
        raise FloatingPointError(f"step {n}: the depth is not positive or a field is not finite")


def initial(north_first=True):
    """Westerly solid rotation at 20 m/s and a 200 m bump of h at 74°N."""
    grid, _ = geometry(L, north_first)
    lon, lat = np.meshgrid(grid.lon, grid.lat)
    cos_distance = np.sin(lat) * np.sin(1.3) + np.cos(lat) * np.cos(1.3) * np.cos(lon - 1.0)
    h = DEPTH + 200.0 * np.exp(-20.0 * (1.0 - cos_distance))
    return State(20.0 * np.cos(lat), np.zeros((grid.nlat + 1, grid.nlon)), h, TRACER * h)


def integrate(nsteps, filtered=BOTH, north_first=True):
    return run(step, initial(north_first), DT, nsteps, health=health, guard=guard, traced=GRAVITY,
               static=(L, north_first, filtered), check_every=5)


def largest_frequency(L, filtered):
    """Largest frequency of the C-grid's linear gravity waves for unit radius and unit wave speed."""
    grid = LatLonGrid.from_sampling("dh", L, 1.0)
    m = CGridMetrics.latlon(grid)
    n = grid.nlat
    h = np.zeros((n, n, grid.nlon))
    h[np.arange(n), np.arange(n), 0] = 1.0  # a point in each row: every zonal wavenumber at once
    u, v = grad_to_faces(h, -1, m), grad_to_faces(h, -2, m)
    for name in ("momentum", "flux"):
        if name in filtered:
            u, v = polar_filter(u, grid), polar_filter(v, grid)
    response = np.fft.rfft(-divergence(u, v, m), axis=-1)
    return np.sqrt(max(np.linalg.eigvals(response[:, :, k].T).real.max() for k in range(response.shape[-1])))


def energy(state, m):
    """Kinetic energy plus the potential energy of the departure from the mean depth, over the sphere."""
    return np.sum(m.area * (state.h * kinetic_energy(state.u, state.v, m) + 0.5 * GRAVITY * (state.h - DEPTH)**2))


def uniformity_error(state):
    return np.max(np.abs(state.tracer / state.h / TRACER - 1.0))


def test_filter_needs_both_applications():
    """At L = 32 the largest frequency is 817 unfiltered, 152 with the filter on the pressure gradient or on the mass
    flux alone, and 48 with both."""
    np.testing.assert_allclose([largest_frequency(32, f) for f in ((), ("momentum",), ("flux",), BOTH)],
                               [817.4, 152.3, 152.4, 48.1], rtol=2e-3)


def test_conserves_mass_and_keeps_a_uniform_tracer():
    """40 steps, 1.5 days. Measured: mass to 2e-16, tracer to 4e-15."""
    _, m = geometry(L, True)
    start, end = initial(), integrate(40).state
    assert np.max(np.abs(end.h - start.h)) > 100.0
    assert abs(np.sum(m.area * end.h) / np.sum(m.area * start.h) - 1.0) <= 1e-14
    assert uniformity_error(end) <= 1e-13


def test_filtered_mass_tendency_breaks_the_tracer():
    """Negative control: with the filter on the mass tendency instead of the fluxes, h no longer changes by the
    divergence of the flux that moves the tracer. Mass is still conserved; the tracer departs by 1.5e-3."""
    _, m = geometry(L, True)
    end = integrate(40, filtered=("momentum", "mass tendency")).state
    assert abs(np.sum(m.area * end.h) / np.sum(m.area * initial().h) - 1.0) <= 1e-14
    assert uniformity_error(end) >= 1e-4


def test_row_order():
    """The same flow on north-first and south-first rows gives the same rows in reverse. Measured: bit for bit."""
    north, south = integrate(40).state, integrate(40, north_first=False).state
    for name, a, b in zip(State._fields, north, south):
        np.testing.assert_allclose(b[::-1], a, rtol=0, atol=1e-12 * np.max(np.abs(a)), err_msg=name)


def test_stable_with_both_applications():
    """Ten days at 3200 s. A sub-step Δt/n is stable for the largest gravity-wave frequency ω if ωΔt/n < 2, so the
    limits are 6438 s with the filter on both, 2336 s on one and 503 s without it (measured in ten-day runs: 6471,
    2308 or 2299, and 482 s). The step is half the first limit and 1.37 times the second.

    With both, the linear scheme on the rotating sphere still grows at about 0.02 per day at this step, without
    divergence damping; that is far too slow to show here."""
    wave_speed = np.sqrt(GRAVITY * DEPTH) / RADIUS
    limit = {f: 2.0 * N_SUBSTEPS / (wave_speed * largest_frequency(L, f)) for f in ((), ("momentum",), ("flux",), BOTH)}
    assert limit[()] < limit[("momentum",)] < DT / 1.3 and limit[("flux",)] < DT / 1.3
    assert DT < limit[BOTH] / 1.9

    _, m = geometry(L, True)
    end = integrate(270).state
    assert energy(end, m) <= 1.05 * energy(initial(), m)  # measured: 0.957
    assert np.max(np.abs(end.h - DEPTH)) <= 600.0  # measured: 261 m, and 421 m after 40 steps
    assert uniformity_error(end) <= 1e-13


@pytest.mark.parametrize("filtered", [(), ("momentum",), ("flux",)], ids=["none", "momentum", "flux"])
def test_unstable_without_both_applications(filtered):
    """The step of the test above. Measured: the guard stops the run at step 5 without the filter, at 10 with one."""
    with pytest.raises(FloatingPointError, match="^step (5|10|15|20):"):
        integrate(270, filtered=filtered)
