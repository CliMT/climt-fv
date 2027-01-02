import numpy as np
import pytest

from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.positivity import outflow_shares, renormalise_outflow
from climt_fv.transport import mol_step


def test_overdrawn_cell_scaled():
    # cell 3 holds 1; outflow dt*(F4 + (-F3)) = 2 -> its outgoing fluxes halve
    tm = np.full(8, 10.0)
    tm[3] = 1.0
    F = np.full(8, 0.5)
    F[4] = 1.5
    F[3] = -0.5
    (G,) = renormalise_outflow(tm, (F,), 1.0, axes=(-1,), periodic=(True,))
    expect = F.copy()
    expect[4] = 0.75
    expect[3] = -0.25
    np.testing.assert_array_equal(G, expect)


def test_no_overdraw_untouched():
    x = np.arange(32)
    tm = 2.0 + np.sin(2 * np.pi * x / 32)
    F = 0.3 * tm  # Courant 0.3, upwind-like flux
    (G,) = renormalise_outflow(tm, (F,), 1.0, axes=(-1,), periodic=(True,))
    assert np.array_equal(G, F)


def test_uniform_q_never_triggers():
    tm = np.ones((6, 6))
    Fy = np.full((6, 6), 0.4)
    Fx = np.full((6, 6), 0.6)  # total outgoing Courant 1.0 per cell
    Gy, Gx = renormalise_outflow(tm, (Fy, Fx), 1.0, axes=(-2, -1), periodic=(True, True))
    assert np.array_equal(Gy, Fy) and np.array_equal(Gx, Fx)


def test_negative_roundoff_safe():
    tm = np.ones(6)
    tm[2] = -1e-16
    F = np.array([0.1, 0.2, -0.3, 0.4, 0.1, -0.2])
    (G,) = renormalise_outflow(tm, (F,), 1.0, axes=(-1,), periodic=(True,))
    assert G[3] == 0.0 and G[2] == 0.0  # both leave cell 2
    assert np.all(G * F >= 0.0)


def test_bounded_walls_stay_zero():
    tm = np.array([0.1, 1.0, 1.0, 1.0, 0.1])
    F = np.array([0.0, 0.5, 0.2, 0.2, -0.5, 0.0])  # cells 0 and 4 overdrawn
    (G,) = renormalise_outflow(tm, (F,), 1.0, axes=(-1,), periodic=(False,))
    assert G[0] == 0.0 and G[-1] == 0.0
    np.testing.assert_allclose(G[[1, 4]], [0.1, -0.1], rtol=1e-15)
    np.testing.assert_array_equal(G[2:4], F[2:4])


def _square(shape):
    idx = np.indices(shape)
    return np.prod([(i % 20) < 10 for i in idx], axis=0).astype(float)


@pytest.mark.parametrize("scheme,c1d,c2d", [("upwind5", 1.40, 0.70), ("weno5z", 1.40, 0.70),
                                            ("centred6", 1.05, 0.50)])
@pytest.mark.parametrize("integrator", ["ssp_rk3", "ws_rk3"])
def test_positivity_d2(scheme, c1d, c2d, integrator):
    for shape, c in (((60,), c1d), ((40, 40), c2d)):
        grid = CartesianGrid(shape, (1.0,) * len(shape), (True,) * len(shape))
        axes = tuple(range(-len(shape), 0))
        mass = np.ones(shape)
        mfs = tuple(np.full(grid.face_shape(a), c) for a in axes)
        tm = _square(shape)
        total0 = tm.sum()
        for _ in range(200):
            tm = mol_step(tm, mass, mfs, grid, 1.0, axes=axes, scheme=scheme,
                          integrator=integrator, positive=True)
            # measured worst min q/max q over all cases: -4.8e-17 (weno5z ws_rk3 2-D)
            assert tm.min() >= -1e-14 * tm.max()
        np.testing.assert_allclose(tm.sum(), total0, rtol=1e-13)  # measured <= 1.1e-16


def test_a_sink_inside_the_cell_shares_the_cut():
    """The first cell holds 1 and would lose 3 through its face and 1 inside: both are divided by 4."""
    held, flux = np.array([1.0, 5.0, 5.0]), np.array([0.0, 3.0, 1.0])
    inside = np.array([1.0, 1.0, 0.0])
    (kept,), sink = renormalise_outflow(held, (flux,), 1.0, axes=(-1,), periodic=(True,), sink=inside)
    np.testing.assert_allclose(kept, [0.0, 0.75, 1.0], rtol=1e-15)
    np.testing.assert_allclose(sink, [0.25, 1.0, 0.0], rtol=1e-15)


def test_one_cell_between_walls():
    """Nothing passes the walls of a single cell, and the faces keep their number."""
    (G,) = renormalise_outflow(np.ones((3, 1)), (np.zeros((3, 2)),), 1.0, axes=(-1,), periodic=(False,))
    np.testing.assert_array_equal(G, np.zeros((3, 2)))


@pytest.mark.parametrize("periodic", ((True, True), (False, True), (False, False)))
def test_the_shares_of_a_cut(periodic):
    rng = np.random.default_rng(7)
    held = np.where(rng.random((2, 6, 7)) < 0.3, 0.0, rng.random((2, 6, 7)))     # some cells are empty
    fluxes = []
    for axis, per in zip((-2, -1), periodic):
        F = rng.standard_normal([n + (not per and i == held.ndim + axis) for i, n in enumerate(held.shape)])
        F[rng.random(F.shape) < 0.2] = 0.0
        if not per:
            np.moveaxis(F, axis, -1)[..., [0, -1]] = 0.0
        fluxes.append(F)
    cut = renormalise_outflow(held, fluxes, 0.8, axes=(-2, -1), periodic=periodic)
    shares = outflow_shares(held, fluxes, 0.8, axes=(-2, -1), periodic=periodic)
    assert any(((s > 0) & (s < 1)).any() for s in shares) and any((s == 0).any() for s in shares)
    for F, G, s in zip(fluxes, cut, shares):
        np.testing.assert_array_equal(F * s, G)
        assert s.shape == F.shape and np.all(s[F == 0] == 1) and np.all((s >= 0) & (s <= 1))
