"""Momentum carried by the volume fluxes that carry the layers (``climt_fv.momentum``)."""

import numpy as np
import pytest

from climt_fv import LatLonGrid, Transport, ssp_rk3, stable_jump
from climt_fv.cgrid import CGridMetrics, close_faces, divergence, to_centres, to_faces
from climt_fv.momentum import momentum_tendency, to_momentum, to_velocity
from climt_fv.positivity import renormalise_outflow
from tests.coast_helpers import TOPOLOGIES, embed, random_coast, random_fields, with_land_edge

DX, DY = 2.0, 3.0
FIRST = Transport("upwind1", None)
STABLE = Transport("stable2", None)
CHOICES = [FIRST, Transport(), Transport("centred4"), Transport("weno5z", "colella_sekora"), Transport("upwind5", None),
           STABLE]


def basin(topology, coast=True, shape=(9, 11), seed=1):
    """(metrics, random fields); the thickness is above 0 but for a third of the cells, which are dry."""
    x, y = TOPOLOGIES[topology]
    m = CGridMetrics.cartesian(DX, DY, x, y, wet=random_coast(shape, wet=0.8, seed=seed) if coast else None)
    f = random_fields(shape, x, y, seed=seed)
    f["h"] = np.maximum(np.exp(2.0 * f["h"]) - 0.4, 0.0)
    return m, f


def held(h, U, V, m, dt):
    """The fluxes, cut so that no cell gives away more than it holds."""
    V, U = renormalise_outflow((1 - 1e-14) * h, (close_faces(V, -2, m) / DY, close_faces(U, -1, m) / DX), dt,
                               axes=(-2, -1), periodic=(m.periodic_y, m.periodic_x))
    return U * DX, V * DY


def around(a, axis, m):
    """The least and the greatest of each face's value and its four neighbours', 0 on closed faces."""
    a = close_faces(a, axis, m)
    low, high = a, a
    for ax, periodic in ((-1, m.periodic_x), (-2, m.periodic_y)):
        for shift in (1, -1):
            b = np.moveaxis(np.roll(a, shift, axis=ax), ax, -1).copy()
            if not periodic:
                end = 0 if shift == 1 else -1
                b[..., end] = np.moveaxis(a, ax, -1)[..., end]
            b = np.moveaxis(b, -1, ax)
            low, high = np.minimum(low, b), np.maximum(high, b)
    return low, high


@pytest.mark.parametrize("transport", CHOICES, ids=repr)
def test_a_uniform_velocity_stays_uniform(transport):
    m, f = basin("periodic", coast=False)
    u, v = np.full_like(f["u"], 0.7), np.full_like(f["v"], -1.3)
    Mu, Mv = momentum_tendency(u, v, f["U"], f["V"], m, transport)
    rate = divergence(f["U"], f["V"], m)
    np.testing.assert_allclose(Mu, -0.7 * to_faces(rate, -1, m), atol=1e-13)
    np.testing.assert_allclose(Mv, 1.3 * to_faces(rate, -2, m), atol=1e-13)


@pytest.mark.parametrize("coast", (True, False))
@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("transport", (FIRST, Transport(), Transport("centred4")), ids=repr)
def test_no_velocity_beyond_those_around_it_even_where_a_cell_runs_dry(transport, topology, coast):
    emptied = 0
    for seed in range(8):
        m, f = basin(topology, coast, seed=seed)
        dt = 3.0                                    # long: many cells give away all they hold
        U, V = held(f["h"], f["U"], f["V"], m, dt)
        u, v = close_faces(f["u"], -1, m), close_faces(f["v"], -2, m)
        h = f["h"] - dt * divergence(U, V, m)
        assert h.min() >= 0
        emptied += np.sum((h < 1e-3 * f["h"]) & (f["h"] > 0))
        Mu, Mv = momentum_tendency(u, v, U, V, m, transport, h=f["h"], dt=dt)
        hu, hv = to_momentum(f["h"], u, v, m)
        new = to_velocity(h, hu + dt * Mu, hv + dt * Mv, m, thinnest=1e-9)
        for a, old, axis in (new[0], u, -1), (new[1], v, -2):
            low, high = around(old, axis, m)
            low, high = np.minimum(low, 0), np.maximum(high, 0)     # a dry face has the velocity 0
            assert np.all(a >= low - 1e-6) and np.all(a <= high + 1e-6)
    assert emptied > 20


def test_without_the_step_a_cell_that_runs_dry_gets_any_velocity():
    """Why ``h`` and ``dt`` are there: a second-order edge takes more momentum than its share of the water has."""
    m = CGridMetrics.cartesian(DX, DY, True, True)
    u = np.tile(np.array([0.0, 1.0, 2.0, 3.0, 4.0, 2.0]), (1, 3, 1))
    h, dt = np.ones((1, 3, 6)), 1.0
    U = np.zeros_like(u)
    U[..., 3:5] = 0.999 * DX                        # cells 2 and 3 give nearly all to the cell after them
    h[..., 2] = 1e-3
    U[..., 3] = 0.999e-3 * DX
    V = np.zeros_like(u)
    new_h = h - dt * divergence(U, V, m)
    greatest = []
    for given in ({}, {"h": h, "dt": dt}):
        Mu, _ = momentum_tendency(u, V, U, V, m, Transport(), **given)
        hu, _ = to_momentum(h, u, V, m)
        new, _ = to_velocity(new_h, hu + dt * Mu, V, m, thinnest=1e-12)
        low, high = around(u, -1, m)
        greatest.append(max((new - high).max(), (low - new).max()))
    assert greatest[0] > 0.1 and greatest[1] < 1e-12


@pytest.mark.parametrize("transport", CHOICES, ids=repr)
def test_momentum_is_kept_on_an_open_grid(transport):
    m, f = basin("periodic", coast=False)
    for given in ({}, {"h": f["h"], "dt": 0.5}):
        for M in momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, transport, **given):
            assert np.all(abs(M.sum(axis=(-2, -1))) < 1e-12 * abs(M).sum())


@pytest.mark.parametrize("coast", (True, False))
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_first_order_never_adds_energy(topology, coast):
    """d/dt of Σ ½h̄u² is Σ (u·d(h̄u)/dt − ½u²·dh̄/dt)."""
    m, f = basin(topology, coast)
    u, v = close_faces(f["u"], -1, m), close_faces(f["v"], -2, m)
    Mu, Mv = momentum_tendency(u, v, f["U"], f["V"], m, FIRST)
    rate = divergence(f["U"], f["V"], m)
    for a, M, axis in (u, Mu, -1), (v, Mv, -2):
        assert (a * M + 0.5 * a**2 * to_faces(rate, axis, m)).sum() < 0


def _error(n, transport):
    """Greatest error of −∇·(U u, V u) and of −∇·(U v, V v) for smooth fields on n × n cells of the unit square."""
    k = 2 * np.pi
    m = CGridMetrics.cartesian(1 / n, 1 / n, True, True)
    centre, face = (np.arange(n) + 0.5) / n, np.arange(n) / n

    def flow(x, y):     # U, V and the velocity that is carried, a, with their derivatives
        U, Ux = 1.5 + np.sin(k * x) * np.cos(k * y), k * np.cos(k * x) * np.cos(k * y)
        V, Vy = -1.3 + np.sin(k * (x + y)), k * np.cos(k * (x + y))
        a = np.sin(k * (x - 2 * y))
        ax, ay = k * np.cos(k * (x - 2 * y)), -2 * k * np.cos(k * (x - 2 * y))
        return U, V, a, -(Ux * a + U * ax + Vy * a + V * ay)

    at_u, at_v = flow(face[None, :], centre[:, None]), flow(centre[None, :], face[:, None])
    Mu, Mv = momentum_tendency(at_u[2], at_v[2], at_u[0], at_v[1], m, transport)
    return np.array([abs(Mu - at_u[3]).max(), abs(Mv - at_v[3]).max()])


@pytest.mark.parametrize("transport, order", [(FIRST, 1), (Transport("centred2", None), 2),
                                              (Transport("upwind3", None), 2)], ids=repr)
def test_order_of_accuracy(transport, order):
    rate = np.log2(_error(128, transport) / _error(256, transport))
    assert np.all(abs(rate - order) < 0.15), rate


@pytest.mark.parametrize("transport", CHOICES, ids=repr)
def test_a_coast_is_a_wall(transport):
    ny, nx = 7, 8
    walls = CGridMetrics.cartesian(DX, DY, False, False)
    coast = CGridMetrics.cartesian(DX, DY, True, True, wet=with_land_edge(ny, nx))
    f = random_fields((ny, nx), False, False)
    f["h"] = abs(f["h"])
    f = {name: close_faces(a, -1 if name in "uU" else -2, walls) if name in "uUvV" else a for name, a in f.items()}
    g = {name: embed(a[..., :ny + 1, :nx + 1], (ny + 1, nx + 1), 0.0) for name, a in f.items()}
    for more in (lambda q: {}, lambda q: {"h": q["h"], "dt": 0.3}):
        expected = momentum_tendency(f["u"], f["v"], f["U"], f["V"], walls, transport, **more(f))
        got = momentum_tendency(g["u"], g["v"], g["U"], g["V"], coast, transport, **more(g))
        np.testing.assert_allclose(got[0][..., :ny, :], expected[0], atol=1e-13)
        np.testing.assert_allclose(got[1][..., :, :nx], expected[1], atol=1e-13)


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("transport", CHOICES, ids=repr)
def test_what_land_holds_does_not_matter(transport, topology):
    m, f = basin(topology)
    is_open = {"h": m.wet, "u": m.open_u, "U": m.open_u, "v": m.open_v, "V": m.open_v}
    results = []
    for fill in (0.0, -7e5):
        g = {name: np.where(is_open[name], f[name], fill) for name in is_open}
        M = momentum_tendency(g["u"], g["v"], g["U"], g["V"], m, transport, h=g["h"], dt=0.3)
        results.append((*M, *to_velocity(g["h"], *to_momentum(g["h"], g["u"], g["v"], m), m, thinnest=1e-9)))
    for a, b, faces in zip(*results, (m.open_u, m.open_v) * 2):
        assert np.array_equal(a, b)
        assert np.all(a[..., ~faces] == 0)


def coasting(state, m, dt, transport):
    """One SSP-RK3 step of water that no force acts on, as the docstring of ``climt_fv.momentum`` has it."""
    def rhs(s):
        h, hu, hv = s
        u, v = to_velocity(h, hu, hv, m, 1e-9)
        U, V = held(h, *to_momentum(h, u, v, m), m, dt)
        Mu, Mv = momentum_tendency(u, v, U, V, m, transport, h=h, dt=dt)
        return (-divergence(U, V, m), Mu, Mv), (U, V)

    h, u, v = state
    (new, hu, hv), flux = ssp_rk3((h, *to_momentum(h, u, v, m)), rhs, dt)
    return (new, *to_velocity(new, hu, hv, m, 1e-9)), flux


@pytest.mark.parametrize("coast", (True, False))
@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_steps_of_water_that_no_force_acts_on(topology, coast):
    m, f = basin(topology, coast)
    h = f["h"] if m.wet is None else np.where(m.wet, f["h"], 0.0)
    state = h, close_faces(f["u"], -1, m), close_faces(f["v"], -2, m)
    fastest = [abs(a).max() for a in state[1:]]
    for _ in range(60):
        before = state[0]
        state, flux = coasting(state, m, 0.3, Transport())
        np.testing.assert_allclose(state[0], before - 0.3 * divergence(*flux, m), atol=1e-12)
        assert state[0].min() >= 0
        for a, limit in zip(state[1:], fastest):
            assert abs(a).max() <= limit * (1 + 1e-6)
    np.testing.assert_allclose(state[0].sum(axis=(-2, -1)), h.sum(axis=(-2, -1)), rtol=1e-13)


def test_momentum_and_back():
    m, f = basin("closed")
    u, v = close_faces(f["u"], -1, m), close_faces(f["v"], -2, m)
    got = to_velocity(f["h"], *to_momentum(f["h"], u, v, m), m, thinnest=1e-9)
    for a, b, axis in (got[0], u, -1), (got[1], v, -2):
        water = to_faces(f["h"], axis, m) > 1e-9
        np.testing.assert_allclose(a, np.where(water, b, 0.0), atol=1e-15)
        assert not water.all()


def test_the_sphere_is_refused():
    m = CGridMetrics.latlon(LatLonGrid.from_sampling("dh", 8, 1.0))
    a = np.zeros((1, 2, 2))
    with pytest.raises(ValueError, match="angular_momentum"):
        momentum_tendency(a, a, a, a, m)


def test_a_limiter_for_what_cannot_fall_below_0_is_refused():
    """With it the flow would depend on the sign of the velocity."""
    m, f = basin("closed")
    with pytest.raises(ValueError, match="both signs"):
        momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, Transport("upwind5", "positive"))


def test_h_and_dt_go_together():
    m, f = basin("closed")
    with pytest.raises(ValueError, match="dt needs h, and h needs dt or thin"):
        momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, dt=1.0)


def energy(m, f, M, U, V):
    """(d/dt of Σ ½h̄u² over the faces, the sum of the sizes of its terms)."""
    rate = divergence(close_faces(U, -1, m), close_faces(V, -2, m), m)   # as momentum_tendency has them
    total, size = 0.0, 0.0
    for a, Ma, axis in (f["u"], M[0], -1), (f["v"], M[1], -2):
        a, change = close_faces(a, axis, m), to_faces(rate, axis, m)
        total += (a * Ma + 0.5 * a**2 * change).sum()
        size += (abs(a * Ma) + 0.5 * a**2 * abs(change)).sum()
    return total, size


@pytest.mark.parametrize("coast", (True, False))
@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("shape", ((9, 11), (1, 5), (5, 1), (2, 2), (3, 3)))
def test_stable2_only_takes_kinetic_energy(shape, topology, coast):
    for seed in range(4):
        m, f = basin(topology, coast, shape=shape, seed=seed)
        M = momentum_tendency(f["u"], f["v"], f["U"], f["V"], m, STABLE)
        total, size = energy(m, f, M, f["U"], f["V"])
        assert total <= 1e-14 * size and all(np.isfinite(a).all() for a in M)


def test_what_stable2_takes_on_an_open_grid():
    m, f = basin("periodic", coast=False)
    u, v, U, V = f["u"], f["v"], f["U"], f["V"]
    total, size = energy(m, f, momentum_tendency(u, v, U, V, m, STABLE), U, V)
    taken = 0.0
    for a, along, other, axis in (u, U, V, -1), (v, V, U, -2):
        fluxes = np.roll(to_centres(along, axis, m), 1, axis=axis), to_faces(other, axis, m)
        for ax, F in zip((axis, -3 - axis), fluxes):
            jump = a - np.roll(a, 1, axis=ax)
            taken -= (0.5 * abs(F / (DX if ax == -1 else DY)) * stable_jump(jump, True, axis=ax) * jump).sum()
    assert taken < -1e-3 * size
    np.testing.assert_allclose(total, taken, rtol=0, atol=1e-13 * size)


@pytest.mark.parametrize("coast", (True, False))
@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("transport", (STABLE, Transport("centred4", None)), ids=repr)
def test_in_a_film_the_velocity_goes_upwind(transport, topology, coast):
    m, f = basin(topology, coast)
    args = f["u"], f["v"], f["U"], f["V"], m

    def rates(how, **given):
        return momentum_tendency(*args, how, **given)

    for step in ({}, {"dt": 0.5}):
        for a, b in zip(rates(transport, h=f["h"], thin=1e300, **step), rates(FIRST)):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-14 * abs(b).max())
    for a, b in zip(rates(transport, h=f["h"], thin=0.0), rates(transport)):
        np.testing.assert_array_equal(a, b)
    for thin in (0.0, None, -1.0, np.zeros((2, 1, 1))):
        for a, b in zip(rates(transport, h=f["h"], dt=0.5, thin=thin), rates(transport, h=f["h"], dt=0.5)):
            np.testing.assert_array_equal(a, b)
    part = rates(transport, h=f["h"], thin=1.0)
    for other in rates(transport), rates(FIRST):
        assert not np.allclose(part[0], other[0])
    if transport == STABLE:
        total, size = energy(m, f, part, f["U"], f["V"])
        assert total <= 1e-14 * size
        # one depth for every layer and for every cell are the same
        for a, b in zip(part, rates(transport, h=f["h"], thin=np.ones_like(f["h"]))):
            np.testing.assert_array_equal(a, b)


def test_a_layer_without_water_and_thin_0():
    m, f = basin("closed")
    for a in momentum_tendency(f["u"], f["v"], 0 * f["U"], 0 * f["V"], m, STABLE, h=0 * f["h"], thin=0.0):
        assert np.all(a == 0)


def test_thin_needs_h():
    m, f = basin("closed")
    args = f["u"], f["v"], f["U"], f["V"], m
    for given in ({"thin": 1.0}, {"thin": 1.0, "dt": 1.0}):
        with pytest.raises(ValueError, match="thin needs h"):
            momentum_tendency(*args, **given)
    with pytest.raises(ValueError, match="dt needs h, and h needs dt or thin"):
        momentum_tendency(*args, h=f["h"])
