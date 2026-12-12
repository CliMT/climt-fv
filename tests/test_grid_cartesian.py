import numpy as np
import pytest

from climt_fv.grids.cartesian import CartesianGrid
from climt_fv.reconstruct import HALO


def test_pad_wrap_and_edge():
    g = CartesianGrid((3, 4), (1.0, 2.0), (False, True))
    q = np.arange(12.0).reshape(3, 4)
    p = g.pad(q, -1)
    assert p.shape == (3, 4 + 2 * HALO)
    np.testing.assert_array_equal(p[:, :HALO], q[:, -HALO:])
    np.testing.assert_array_equal(p[:, -HALO:], q[:, :HALO])
    p = g.pad(q, -2)
    assert p.shape == (3 + 2 * HALO, 4)
    for k in range(HALO):
        np.testing.assert_array_equal(p[k], q[0])
        np.testing.assert_array_equal(p[-1 - k], q[-1])


def test_open_cells_by_axis():
    g = CartesianGrid((5, 6), (1.0, 1.0), (False, True))
    oc = g.open_cells(-1)
    np.testing.assert_array_equal(oc.left, [HALO] * 6)
    np.testing.assert_array_equal(oc.right, [HALO] * 6)
    oc = g.open_cells(-2)
    np.testing.assert_array_equal(oc.left, [0, 1, 2, 3, 3])
    np.testing.assert_array_equal(oc.right, [3, 3, 2, 1, 0])
    assert g.is_periodic(-1) and not g.is_periodic(-2)


def test_face_shapes():
    g = CartesianGrid((5, 6), (1.0, 1.0), (False, True))
    assert g.face_shape(-1) == (5, 6)
    assert g.face_shape(-2) == (6, 6)


def test_courant():
    g = CartesianGrid((4, 3), (2.0, 0.5), (False, True))
    u = np.ones(g.face_shape(-2)) * 3.0
    c = g.courant(u, 0.5, -2)
    assert c.shape == (5, 3)
    np.testing.assert_array_equal(c[0], 0.0)
    np.testing.assert_array_equal(c[-1], 0.0)
    np.testing.assert_allclose(c[1:-1], 0.75)
    c = g.courant(2.0, 0.5, -1)  # scalar broadcasts; periodic has no walls
    assert c.shape == (4, 3)
    np.testing.assert_allclose(c, 2.0)


def test_mass_from_dp():
    g = CartesianGrid((2, 3), (2.0, 3.0), (True, True))
    assert g.cell_measure == 6.0
    np.testing.assert_allclose(g.mass_from_dp(np.ones((2, 3))), 6.0)


def test_1d_2d_3d():
    for shape, spacing in [((4,), (2.0,)), ((4, 5), (2.0, 3.0)),
                           ((4, 5, 6), (2.0, 3.0, 4.0))]:
        g = CartesianGrid(shape, spacing, (False,) * len(shape))
        assert g.cell_measure == pytest.approx(np.prod(spacing))
        for ax in range(-len(shape), 0):
            q = np.zeros((7,) + shape)  # leading batch dim is untouched
            p = g.pad(q, ax)
            assert p.shape[ax] == shape[ax] + 2 * HALO and p.shape[0] == 7
            fs = list(shape)
            fs[ax] += 1
            assert g.face_shape(ax) == tuple(fs)
            assert g.courant(1.0, 1.0, ax).shape == tuple(fs)


@pytest.mark.parametrize("axis", [0, 1, -3, 5])
def test_bad_axis_raises(axis):
    g = CartesianGrid((4, 5), (1.0, 1.0), (False, True))
    with pytest.raises(ValueError):
        g.pad(np.zeros((4, 5)), axis)
    with pytest.raises(ValueError):
        g.open_cells(axis)
    with pytest.raises(ValueError):
        g.face_shape(axis)
    with pytest.raises(ValueError):
        g.courant(1.0, 1.0, axis)
    with pytest.raises(ValueError):
        g.is_periodic(axis)


def test_pad_jax():
    jnp = pytest.importorskip("jax.numpy")
    import jax
    jax.config.update("jax_enable_x64", True)
    g = CartesianGrid((4,), (1.0,), (True,))
    q = jnp.arange(4.0)
    p = g.pad(q, -1)
    assert isinstance(p, jax.Array)
    np.testing.assert_array_equal(np.asarray(p), np.pad(np.arange(4.0), HALO, mode="wrap"))
