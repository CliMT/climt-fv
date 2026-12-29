"""Tracers in stacked layers of fixed mass, and horizontal diffusion: climt's ocean, budgets, coasts and refusals."""

import numpy as np
import pytest

from climt_fv import LatLonGrid, _compiled, horizontal_diffusion, layered_transport, layers
from climt_fv.layers import max_stable_dt
from tests.golden import make_layers

with np.load(make_layers.FILE) as _data:
    OCEAN = {key: _data[key] for key in _data.files}


@pytest.fixture(params=["numpy", "numba", pytest.param("jax", marks=pytest.mark.jax)])
def convert(request, monkeypatch):
    """Converts arrays to those of the path, and makes sure that it is the one that runs."""
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        return jax.numpy.asarray
    if request.param == "numba":
        pytest.importorskip("numba")
        assert _compiled.layer_kernels() is not None
    else:
        monkeypatch.setattr(layers, "layer_kernels", lambda: None)
    return np.asarray


def same(new, old, rtol=1e-12):
    np.testing.assert_allclose(new, old, rtol=rtol, atol=rtol * np.max(np.abs(old)))


@pytest.fixture(params=["numpy", "numba"])
def checked(request, monkeypatch):
    """Both paths that check the values of the fluxes."""
    if request.param == "numba":
        pytest.importorskip("numba")
    else:
        monkeypatch.setattr(layers, "layer_kernels", lambda: None)


def random_flow(processes=2, layers=3, nlat=6, nlon=8, seed=3):
    """``(q, flux_x, flux_y)`` with a third of the faces closed; each process's fluxes cancel over the layers."""
    rng = np.random.default_rng(seed)

    def cancelling(*faces):
        flux = rng.uniform(-1e9, 1e9, (processes, layers, *faces)) * (rng.random(faces) > 1 / 3)
        return flux - flux.mean(axis=1, keepdims=True)

    flux_y = cancelling(nlat + 1, nlon)
    flux_y[..., [0, -1], :] = 0.
    return rng.uniform(270., 300., (layers, nlat, nlon)), cancelling(nlat, nlon), flux_y


def test_transport_is_that_of_climts_ocean(convert):
    out = layered_transport(*(convert(OCEAN[name]) for name in ("q", "flux_x", "flux_y")))
    assert out.inflow.shape == (2, 2, 16, 32) and out.upward.shape == (2, 1, 16, 32)
    same(out.inflow / OCEAN["mass"], OCEAN["transport"])
    same(out.upward[:, 0].sum(axis=0), OCEAN["upward"])


def test_diffusion_is_that_of_climts_ocean(convert):
    inflow = horizontal_diffusion(*(convert(OCEAN[name]) for name in ("q", "conductance_x", "conductance_y")))
    same(inflow / OCEAN["area"], OCEAN["diffusion"])


def test_longest_step_is_that_of_climts_ocean():
    dt = max_stable_dt(*(OCEAN[name] for name in ("area", "conductance_x", "conductance_y")))
    assert type(dt) is float
    assert dt == pytest.approx(float(OCEAN["max_stable_dt"]), rel=1e-12)


@pytest.mark.parametrize("schemes", [("upwind1", "centred2"), ("centred2", "upwind1")])
def test_uniform_tracer_stays_uniform(convert, schemes):
    _, flux_x, flux_y = map(convert, random_flow())
    out = layered_transport(convert(np.full((3, 6, 8), 280.)), flux_x, flux_y, scheme_x=schemes[0], scheme_y=schemes[1])
    assert np.abs(out.inflow).max() <= 1e-14 * 280. * 10 * np.abs(flux_x).max()
    assert np.abs(out.upward).max() > 1e8                                               # there was something to balance


@pytest.mark.parametrize("schemes", [("upwind1", "centred2"), ("centred2", "upwind1")])
def test_transport_keeps_the_content(convert, schemes):
    q, flux_x, flux_y = map(convert, random_flow())
    inflow = np.asarray(layered_transport(q, flux_x, flux_y, scheme_x=schemes[0], scheme_y=schemes[1]).inflow)
    largest = 300. * float(abs(flux_x).max())
    assert np.abs(inflow.sum(axis=(1, 2, 3))).max() <= 1e-14 * inflow[0].size * largest
    assert np.abs(inflow).max() > 1e-3 * largest


def test_vertical_flux_closes_the_mass_of_every_layer(convert):
    _, flux_x, flux_y = random_flow()
    upward = np.asarray(layered_transport(*map(convert, random_flow())).upward)
    ends = np.zeros_like(upward[:, :1])
    below, above = (np.concatenate(parts, axis=1) for parts in ((upward, ends), (ends, upward)))
    leaves = np.roll(flux_x, -1, axis=-1) - flux_x + flux_y[..., 1:, :] - flux_y[..., :-1, :]
    np.testing.assert_allclose(below - above, leaves, rtol=0, atol=1e-13 * np.abs(flux_x).max() * 10)


def test_shares_of_the_processes_add_up_to_the_transport_of_their_sum(convert):
    q, flux_x, flux_y = map(convert, random_flow())
    shares = layered_transport(q, flux_x, flux_y)
    total = layered_transport(q, flux_x.sum(axis=0, keepdims=True), flux_y.sum(axis=0, keepdims=True))
    same(shares.inflow.sum(axis=0), total.inflow[0])
    same(shares.upward.sum(axis=0), total.upward[0])


@pytest.mark.parametrize("strong, carried", [(0, 10.), (1, 20.)])
def test_opposing_vertical_flows_both_take_the_side_of_the_total(convert, strong, carried):
    """Process 0 rises (deep value 10) and process 1 sinks (upper value 20) in the first of two cells."""
    q = np.array([20., 10.])[:, None, None] * np.ones((2, 1, 2))
    flux_x, flux_y = np.zeros((2, 2, 1, 2)), np.zeros((2, 2, 2, 2))
    out_of_first = np.array([1., -1.])
    out_of_first[strong] *= 3.
    flux_x[:, 0, 0, 1], flux_x[:, 1, 0, 1] = out_of_first, -out_of_first        # the face between the two cells
    out = layered_transport(*map(convert, (q, flux_x, flux_y)))
    np.testing.assert_array_equal(out.upward[:, 0, 0, 0], out_of_first)
    # The layers are uniform, so the upper one gains (carried - 20) per kg that rises, whichever process lifts it.
    np.testing.assert_allclose(out.inflow[:, 0, 0, 0], out_of_first * (carried - 20.), rtol=1e-14)


def test_a_total_of_zero_takes_the_upper_layer(convert):
    q = np.array([20., 10.])[:, None, None] * np.ones((2, 1, 2))
    flux_x = np.zeros((2, 2, 1, 2))
    flux_x[:, 0, 0, 1], flux_x[:, 1, 0, 1] = [1., -1.], [-1., 1.]
    out = layered_transport(*map(convert, (q, flux_x, np.zeros((2, 2, 2, 2)))))
    np.testing.assert_array_equal(out.inflow[:, 0], 0.)
    np.testing.assert_allclose(out.inflow[:, 1, 0, 0], [-10., 10.])


def strait():
    """``(sea, open_x, open_y)``: basins of 5 x 3 and 5 x 2 cells joined by the cell (2, 3), and a lone cell, (0, 7)."""
    sea = np.zeros((5, 9), bool)
    sea[:, :3] = sea[:, 4:6] = sea[2, 3] = sea[0, 7] = True
    open_y = np.zeros((6, 9), bool)
    open_y[1:-1] = sea[1:] & sea[:-1]
    return sea, sea & np.roll(sea, 1, axis=-1), open_y


def test_strait_and_lone_cell(convert):
    sea, open_x, open_y = strait()
    rng = np.random.default_rng(5)
    q = np.where(sea, rng.uniform(270., 300., (2, 5, 9)), 0.)
    top_x, top_y = rng.uniform(-1., 1., open_x.shape) * open_x, rng.uniform(-1., 1., open_y.shape) * open_y
    fluxes = (np.stack([top_x, -top_x])[None], np.stack([top_y, -top_y])[None])
    transport = np.asarray(layered_transport(*map(convert, (q, *fluxes))).inflow[0])
    diffusion = np.asarray(horizontal_diffusion(*map(convert, (q, 1. * open_x, 1. * open_y))))
    for inflow in (transport, diffusion):
        assert abs(inflow.sum()) <= 1e-14 * inflow.size * 300.
        np.testing.assert_array_equal(inflow[:, ~sea], 0.)
        np.testing.assert_array_equal(inflow[:, 0, 7], 0.)
        assert np.all(inflow[:, 2, 3] != 0.)


def test_one_cell(convert):
    q = convert(np.array([20., 10.])[:, None, None])
    faces_x, faces_y = np.array([3., -3.])[None, :, None, None], np.zeros((1, 2, 2, 1))
    out = layered_transport(q, convert(faces_x), convert(faces_y))
    np.testing.assert_array_equal(out.inflow, np.zeros((1, 2, 1, 1)))
    np.testing.assert_array_equal(horizontal_diffusion(q, convert(np.ones((1, 1))), convert(np.zeros((2, 1)))),
                                  np.zeros((2, 1, 1)))


def test_one_layer_has_no_vertical_flux(convert):
    out = layered_transport(*map(convert, (np.ones((1, 2, 4)), np.zeros((1, 1, 2, 4)), np.zeros((1, 1, 3, 4)))))
    assert out.upward.shape == (1, 0, 2, 4) and not out.inflow.any()


@pytest.mark.parametrize("which", [1, 2])
def test_fluxes_that_do_not_cancel_are_refused(checked, which):
    given = list(random_flow())
    scale = max(np.abs(given[1]).max(), np.abs(given[2]).max())
    given[which] = given[which].copy()
    given[which][1, 0, 2, 2] += 1e-11 * scale
    layered_transport(*given)
    given[which][1, 0, 2, 2] += 1e-9 * scale
    with pytest.raises(ValueError, match="process 1.*cancel"):
        layered_transport(*given)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("where", [0, -1])
def test_fluxes_that_are_not_finite_are_refused(checked, value, where):
    q, flux_x, flux_y = random_flow()
    flux_x.flat[where] = value
    with pytest.raises(ValueError, match="finite"):
        layered_transport(q, flux_x, flux_y)


def test_a_flux_through_a_pole_is_refused(checked):
    q, flux_x, flux_y = random_flow()
    flux_y[0, :2, 0, 0] = [1., -1.]
    with pytest.raises(ValueError, match="pole"):
        layered_transport(q, flux_x, flux_y)


@pytest.mark.parametrize("name", ["scheme_x", "scheme_y"])
def test_wider_stencils_are_refused(name):
    with pytest.raises(ValueError, match="coast"):
        layered_transport(*random_flow(), **{name: "upwind3"})


def test_shapes_are_checked(convert):
    q, flux_x, flux_y = map(convert, random_flow())
    for wrong in ((q, flux_x[0], flux_y), (q, flux_x, flux_y[..., 1:, :]), (q[:2], flux_x, flux_y),
                  (q[0], flux_x, flux_y), (q, flux_x[:0], flux_y[:0])):
        with pytest.raises(ValueError, match="shape"):
            layered_transport(*wrong)
    with pytest.raises(ValueError, match="shape"):
        horizontal_diffusion(q, flux_x[0, 0], flux_x[0, 0])


def test_longest_step_keeps_a_tracer_positive():
    storage, *conductances = (OCEAN[name] for name in ("area", "conductance_x", "conductance_y"))
    q = np.random.default_rng(6).uniform(0., 1., (2, 16, 32)) * (np.random.default_rng(7).random((2, 16, 32)) > 0.5)
    dt = max_stable_dt(storage, *conductances)
    assert np.all(q + dt * horizontal_diffusion(q, *conductances) / storage >= -1e-15)
    worst = np.zeros((16, 32))                              # a full cell among empty ones: a longer step empties it
    total = (conductances[0] + np.roll(conductances[0], -1, axis=-1) + conductances[1][1:] + conductances[1][:-1])
    worst[np.unravel_index(np.argmax(total / storage), total.shape)] = 1.
    assert np.min(worst + 1.01 * dt * horizontal_diffusion(worst, *conductances) / storage) < 0.


def test_longest_step_of_layers_is_that_of_the_thinnest():
    storage, *conductances = (OCEAN[name] for name in ("area", "conductance_x", "conductance_y"))
    layers = np.stack([storage, 3. * storage])
    assert max_stable_dt(layers, *conductances) == max_stable_dt(storage, *conductances)


@pytest.mark.parametrize("sampling, refused", [("gl", False), ("dh", False), ("mw", True), ("mwss", True)])
def test_longest_step_refuses_a_row_on_a_pole(sampling, refused):
    """There the length of the face and the distance to the pole are both 0."""
    grid = LatLonGrid.from_sampling(sampling, 16)
    with np.errstate(invalid="ignore"):
        faces = [np.broadcast_to(8000. * length / spacing, (rows, grid.nlon)) for length, spacing, rows in (
            (grid.len_x, grid.spacing_x, grid.nlat), (grid.len_y, grid.spacing_y, grid.nlat + 1))]
    if refused:
        with pytest.raises(ValueError, match="finite.*pole"):
            max_stable_dt(grid.cell_measure, *faces)
    else:
        q = np.random.default_rng(9).uniform(0., 1., grid.shape)
        after = q + max_stable_dt(grid.cell_measure, *faces) * horizontal_diffusion(q, *faces) / grid.cell_measure
        assert -1e-12 <= after.min() and after.max() <= 1. + 1e-12


@pytest.mark.parametrize("which", range(3))
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_longest_step_refuses_what_is_not_finite(which, value):
    given = [np.ones((2, 4)), np.ones((2, 4)), np.ones((3, 4))]
    given[which][1, 1] = value
    with pytest.raises(ValueError, match="finite"):
        max_stable_dt(*given)


def test_longest_step_without_an_open_face():
    assert max_stable_dt(np.ones((2, 4)), np.zeros((2, 4)), np.zeros((3, 4))) == np.inf


@pytest.mark.parametrize("south_first", [True, False])
def test_grid_spacings_are_those_of_climts_ocean(south_first):
    order = slice(None) if south_first else slice(None, None, -1)
    grid = LatLonGrid.from_latitudes(OCEAN["lat"][order, 0], 32, radius=make_layers.RADIUS, edges="gaussian")
    assert grid.spacing_x.shape == (16, 1) and grid.spacing_y.shape == (17, 1)
    np.testing.assert_allclose(grid.spacing_x[:, 0], OCEAN["dx"][order], rtol=1e-13)
    np.testing.assert_allclose(grid.spacing_y[:, 0], OCEAN["dy"][order], rtol=1e-13)


def test_grid_spacings_follow_the_radius_of_each_level():
    radius = np.array([1., 2.])[:, None, None]
    grid = LatLonGrid.from_sampling("gl", 4, radius)
    assert grid.spacing_x.shape == (2, 4, 1) and grid.spacing_y.shape == (2, 5, 1)
    np.testing.assert_allclose(grid.spacing_y[1], 2. * grid.spacing_y[0])


@pytest.mark.jax
def test_compiled_and_differentiated_by_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    q, *fluxes = map(jax.numpy.asarray, random_flow())
    same(jax.jit(layered_transport)(q, *fluxes).inflow, layered_transport(*random_flow()).inflow)
    weights = jax.numpy.asarray(np.random.default_rng(8).uniform(-1., 1., q.shape))

    def total(q):
        return (weights * layered_transport(q, *fluxes).inflow.sum(axis=0)).sum() / 1e9

    # The transport is linear in q, so the gradient times q is the total itself.
    assert float((jax.grad(total)(q) * q).sum()) == pytest.approx(float(total(q)), rel=1e-10)


@pytest.mark.parametrize("shape", [
    dict(), dict(processes=1, layers=2, nlat=1, nlon=5), dict(processes=3, layers=1, nlon=1),
    dict(processes=2, layers=5, nlat=40, nlon=90)])
@pytest.mark.parametrize("scheme_x", layers.SCHEMES)
@pytest.mark.parametrize("scheme_y", layers.SCHEMES)
def test_the_kernel_is_the_array_code(monkeypatch, shape, scheme_x, scheme_y):
    pytest.importorskip("numba")
    given = random_flow(**shape)
    before = [x.copy() for x in given]
    # arrays in another order of memory are taken as well
    compiled = layered_transport(np.asfortranarray(given[0]), given[1], given[2], scheme_x=scheme_x,
                                 scheme_y=scheme_y)
    for old, x in zip(before, given):
        np.testing.assert_array_equal(old, x)
    monkeypatch.setattr(layers, "layer_kernels", lambda: None)
    arrays = layered_transport(*given, scheme_x=scheme_x, scheme_y=scheme_y)
    largest = max(np.abs(given[1]).max(), np.abs(given[2]).max(), 1.)
    np.testing.assert_allclose(compiled.inflow, arrays.inflow, rtol=0, atol=1e-13 * 300. * largest)
    np.testing.assert_allclose(compiled.upward, arrays.upward, rtol=0, atol=1e-13 * largest)
