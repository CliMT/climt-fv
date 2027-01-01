"""``climt_fv.elliptic``: a x − ∇·(c ∇x) = r with coasts, against the operators of ``cgrid`` and against itself."""

import warnings

import numpy as np
import pytest

from climt_fv import cgrid
from climt_fv.elliptic import basins, solve

DX, DY = 1.5e4, 2e4
TOPOLOGIES = [(False, False), (True, False), (False, True), (True, True)]  # (periodic_x, periodic_y)


def face_shapes(shape, periodic):
    ny, nx = shape
    return (ny, nx if periodic[0] else nx + 1), (ny if periodic[1] else ny + 1, nx)


def system(shape, periodic, land, a, seed):
    """Metrics, the arguments of ``solve`` for a random mask (``land`` the share of land), c and r, and the mask."""
    rng = np.random.default_rng(seed)
    wet = rng.uniform(size=shape) >= land
    m = cgrid.CGridMetrics.cartesian(DX, DY, *periodic, wet=wet if land else None)
    cu, cv = (1e8 * (1 + rng.uniform(size=s)) for s in face_shapes(shape, periodic))
    labels = basins(shape, m) if a == 0 else None
    return m, dict(r=rng.standard_normal(shape), a=a, cu=cu, cv=cv, m=m, basins=labels), wet


def apply(x, a, cu, cv, m):
    """a x − ∇·(c ∇x) from the operators of ``cgrid``."""
    return a * x - cgrid.divergence(cu * cgrid.grad_to_faces(x, -1, m), cv * cgrid.grad_to_faces(x, -2, m), m)


def without_means(r, labels):
    out = np.where(labels >= 0, r, 0.0)
    for b in range(labels.max() + 1):
        out[labels == b] -= r[labels == b].mean()
    return out


@pytest.mark.parametrize("shape", [(16, 16), (13, 18), (7, 1), (1, 9)])
@pytest.mark.parametrize("periodic", TOPOLOGIES)
@pytest.mark.parametrize("land", [0.0, 0.3])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_it_solves_the_system_of_the_operators(shape, periodic, land, a):
    m, kw, wet = system(shape, periodic, land, a, seed=1)
    x, _, residual = solve(**kw)
    r = np.where(wet, kw["r"], 0.0) if a else without_means(kw["r"], kw["basins"])
    error = np.where(wet, apply(x, a, kw["cu"], kw["cv"], m) - r, 0.0)
    assert np.linalg.norm(error) <= 1e-9 * np.linalg.norm(r)
    assert np.all(x[~wet] == 0.0)
    assert residual <= 1e-10


def test_it_agrees_with_a_dense_matrix():
    shape = (9, 11)
    m, kw, wet = system(shape, (True, False), 0.3, 1.0, seed=2)
    columns = []
    for k in np.flatnonzero(wet):
        e = np.zeros(shape)
        e.flat[k] = 1.0
        columns.append(apply(e, 1.0, kw["cu"], kw["cv"], m)[wet])
    expected = np.zeros(shape)
    expected[wet] = np.linalg.solve(np.column_stack(columns), kw["r"][wet])
    x = solve(**kw).x
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-8 * np.abs(expected).max())


def test_a_manufactured_solution_at_second_order():
    def exact(X, Y):
        return np.cos(np.pi * X) * np.cos(2 * np.pi * Y)

    def coefficient(X, Y):
        return 1 + X * Y / 2

    errors = []
    for n in 32, 64, 128:
        h = 1.0 / n
        m = cgrid.CGridMetrics.cartesian(h, h, False, False)
        centre, face = (np.arange(n) + 0.5) * h, np.arange(n + 1) * h
        X, Y = np.meshgrid(centre, centre)
        # r = x − c ∇²x − ∇c·∇x, with ∇²x = −5π²x and ∇c = (Y/2, X/2)
        r = (exact(X, Y) * (1 + 5 * np.pi**2 * coefficient(X, Y))
             + np.pi * Y / 2 * np.sin(np.pi * X) * np.cos(2 * np.pi * Y)
             + np.pi * X * np.cos(np.pi * X) * np.sin(2 * np.pi * Y))
        cu, cv = coefficient(*np.meshgrid(face, centre)), coefficient(*np.meshgrid(centre, face))
        errors.append(np.abs(solve(r, 1.0, cu, cv, m).x - exact(X, Y)).max())
    for coarse, fine in zip(errors, errors[1:]):
        assert 3.7 <= coarse / fine <= 4.3


def test_two_basins_under_a_lid():
    rng = np.random.default_rng(3)
    ny, nx, wall = 12, 17, 7
    wet = np.ones((ny, nx), bool)
    wet[:, wall] = False
    m = cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=wet)
    cu, cv = (1e8 * (1 + rng.uniform(size=s)) for s in face_shapes(wet.shape, (False, False)))
    labels = basins(wet.shape, m)
    assert labels.max() == 1
    west, east = slice(0, wall), slice(wall + 1, nx)
    r = rng.standard_normal(wet.shape)
    for part, mean in (west, 1.0), (east, -2.0):
        r[:, part] += mean - r[:, part].mean()
    x = solve(r, 0.0, cu, cv, m, basins=labels, tol=1e-12).x
    for part in west, east:
        half = cgrid.CGridMetrics.cartesian(DX, DY, False, False)
        width = part.stop - part.start
        alone = solve(r[:, part], 0.0, cu[:, part.start:part.stop + 1], cv[:, part], half,
                      basins=basins((ny, width), half), tol=1e-12).x
        np.testing.assert_allclose(x[:, part], alone, rtol=0, atol=1e-8 * np.abs(alone).max())
        assert abs(x[:, part].mean()) < 1e-10 * np.abs(x[:, part]).max()


def test_the_basins_of_a_mask():
    ring = np.zeros((5, 8), bool)
    ring[1:4, [6, 7, 0, 1]] = True
    ring[2, [7, 0]] = False  # an island inside the ring
    labels = basins(ring.shape, cgrid.CGridMetrics.cartesian(DX, DY, True, False, wet=ring))
    assert np.issubdtype(labels.dtype, np.integer)
    np.testing.assert_array_equal(labels, np.where(ring, 0, -1))
    walls = basins(ring.shape, cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=ring))
    assert walls.max() == 1

    corner = np.array([[True, False], [False, True]])
    labels = basins((2, 2), cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=corner))
    np.testing.assert_array_equal(labels, [[0, -1], [-1, 1]])

    labels = basins((4, 6), cgrid.CGridMetrics.cartesian(DX, DY, False, False))
    np.testing.assert_array_equal(labels, np.zeros((4, 6), int))


def coasts(n, seed, means):
    """A mask with 30 % land, in the shapes of noise that 5-point means have smoothed, ``means`` of them."""
    field = np.random.default_rng(seed).standard_normal((n, n))
    for _ in range(means):
        field = (field + np.roll(field, 1, 0) + np.roll(field, -1, 0) + np.roll(field, 1, 1)
                 + np.roll(field, -1, 1)) / 5
    return field > np.quantile(field, 0.3)


def iterations_by_size(a, means):
    """The iterations on 32², 64², 128² and 256² cells in a channel, with a conductance 50 times a·area; ``means``
    gives the number of 5-point means for a size."""
    counts = []
    for n in 32, 64, 128, 256:
        m = cgrid.CGridMetrics.cartesian(1e4, 1e4, True, False, wet=coasts(n, seed=4, means=means(n)))
        cu, cv = (np.full(s, 50 * m.area) for s in face_shapes((n, n), (True, False)))
        r = np.random.default_rng(5).standard_normal((n, n))
        solution = solve(r, a, cu, cv, m, basins=basins((n, n), m) if a == 0 else None)
        assert solution.residual <= 1e-10
        counts.append(solution.iterations)
    return counts


@pytest.mark.parametrize("a, most", [(1.0, 20), (0.0, 35)])
def test_the_iterations_hardly_grow_with_the_grid(a, most):
    # the number of means grows as n², so that the coasts keep their shape as the grid is refined
    counts = iterations_by_size(a, lambda n: round((n / 24) ** 2 / 0.4))
    assert max(counts) <= most, counts


@pytest.mark.parametrize("a, most", [(1.0, 40), (0.0, 80)])
def test_coasts_as_rough_as_the_grid_take_more(a, most):
    """Coasts with the shapes of a few cells at every size cost more iterations, and more on a finer grid: the 2 × 2
    blocks of the coarse levels join cells across narrow land, which the fine grid keeps apart."""
    counts = iterations_by_size(a, lambda n: 4)
    assert max(counts) <= most, counts


@pytest.mark.parametrize("column", [None, 7], ids=["one basin", "two basins"])
def test_a_uniform_r_under_a_lid_counts_as_zero(column):
    wet = np.ones((12, 17), bool)
    if column is not None:
        wet[:, column] = False
    m = cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=wet)
    cu, cv = (np.full(s, 1e8) for s in face_shapes(wet.shape, (False, False)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = solve(np.where(wet, 0.1, 1e9), 0.0, cu, cv, m, basins=basins(wet.shape, m),
                         guess=np.ones(wet.shape))
    assert np.all(solution.x == 0.0) and solution.iterations == 0 and solution.residual == 0.0


def test_cases_without_anything_to_solve():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for a in 1.0, 0.0:
            _, kw, _ = system((6, 7), (False, False), 0.3, a, seed=6)
            solution = solve(**{**kw, "r": np.zeros((6, 7)), "guess": np.ones((6, 7))})
            assert np.all(solution.x == 0.0) and solution.iterations == 0 and solution.residual == 0.0

        wet = np.indices((6, 6)).sum(axis=0) % 2 == 0  # no two wet cells share a face
        m = cgrid.CGridMetrics.cartesian(DX, DY, True, True, wet=wet)
        c = np.full((6, 6), 1e8)
        solution = solve(np.random.default_rng(7).standard_normal((6, 6)), 0.0, c, c, m,
                         basins=basins((6, 6), m))
        assert np.all(solution.x == 0.0) and solution.residual == 0.0

        _, kw, wet = system((9, 10), (True, False), 0.3, 1.0, seed=8)
        x = solve(**{**kw, "cu": 0 * kw["cu"], "cv": 0 * kw["cv"]}).x
        np.testing.assert_allclose(x, np.where(wet, kw["r"], 0.0), rtol=1e-9, atol=0)

        _, kw, _ = system((9, 10), (True, False), 0.3, 0.0, seed=8)
        x = solve(**{**kw, "cu": 0 * kw["cu"], "cv": 0 * kw["cv"]}).x
        assert np.all(x == 0.0)


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_land_does_not_matter(a):
    shape = (11, 14)
    m, kw, wet = system(shape, (True, False), 0.3, a, seed=9)
    guess = np.random.default_rng(10).standard_normal(shape)
    first = solve(**kw, guess=guess)
    cu = np.where(m.open_u, kw["cu"], 1e9)
    cv = np.where(m.open_v, kw["cv"], 1e9)
    second = solve(**{**kw, "r": np.where(wet, kw["r"], 1e9), "cu": cu, "cv": cv},
                   guess=np.where(wet, guess, 1e9))
    np.testing.assert_array_equal(first.x, second.x)
    assert (first.iterations, first.residual) == (second.iterations, second.residual)


def test_what_it_refuses():
    _, kw, _ = system((5, 6), (False, False), 0.3, 1.0, seed=11)
    wrong = [("r", np.zeros(6)), ("cu", np.ones((5, 6))), ("cv", np.ones((5, 6))), ("guess", np.zeros((5, 7))),
             ("a", -1.0), ("a", np.nan), ("m", cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=np.ones((4, 4)))),
             ("m", kw["m"]._replace(poles=True))]
    for name, value in wrong:
        with pytest.raises(ValueError, match=rf"^{name}\b"):
            solve(**{**kw, name: value})
    with pytest.raises(ValueError, match=r"^basins\b"):
        solve(**{**kw, "a": 0.0})
    for labels in np.zeros((5, 5), int), np.zeros((5, 6), int):  # the wrong shape, and that of another mask
        with pytest.raises(ValueError, match=r"^basins\b"):
            solve(**{**kw, "a": 0.0, "basins": labels})
    with pytest.raises(ValueError, match=r"^m\b"):
        basins((5, 6), kw["m"]._replace(poles=True))
    with pytest.raises(ValueError, match=r"^m\b"):
        basins((4, 4), kw["m"])


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_good_guess_saves_iterations(a):
    _, kw, _ = system((24, 30), (True, False), 0.3, a, seed=12)
    first = solve(**kw)
    again = solve(**kw, guess=first.x)
    assert first.iterations > 0 and again.iterations == 0
    np.testing.assert_allclose(again.x, first.x, rtol=0, atol=1e-9 * np.abs(first.x).max())


def test_too_few_iterations_show_in_the_residual():
    _, kw, _ = system((24, 30), (True, False), 0.3, 0.0, seed=12)
    solution = solve(**kw, max_iterations=1)
    assert solution.iterations == 1 and solution.residual > 1e-10


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e200], ids=["nan", "inf", "overflow"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_an_r_that_is_not_finite_is_not_solved(a, value):
    _, kw, wet = system((9, 10), (True, False), 0.3, a, seed=13)
    r = kw["r"].copy()
    r.flat[np.flatnonzero(wet)[0]] = value
    with np.errstate(all="ignore"):
        solution = solve(**{**kw, "r": r})
    assert not solution.residual <= 1e-10


@pytest.mark.parametrize("value", [np.nan, np.inf, 1e200], ids=["nan", "inf", "overflow"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_the_x_of_an_r_that_is_not_finite_is_nan_at_sea(a, value):
    _, kw, wet = system((9, 10), (True, False), 0.3, a, seed=13)
    r = kw["r"].copy()
    r.flat[np.flatnonzero(wet)[0]] = value
    with np.errstate(all="ignore"):
        x = solve(**{**kw, "r": r}, guess=np.ones(wet.shape)).x
    assert np.all(np.isnan(x[wet])) and np.all(x[~wet] == 0.0)
    r = np.where(wet, kw["r"], value)
    np.testing.assert_array_equal(solve(**{**kw, "r": r}).x, solve(**kw).x)


@pytest.mark.parametrize("name", ["guess", "cu", "cv"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_nan_in_a_guess_or_a_coefficient_is_not_solved(a, name):
    m, kw, wet = system((9, 10), (True, False), 0.3, a, seed=13)
    used = {"guess": wet, "cu": m.open_u, "cv": m.open_v}[name]
    field = np.zeros(wet.shape) if name == "guess" else kw[name].copy()
    field.flat[np.flatnonzero(used)[0]] = np.nan
    with np.errstate(all="ignore"):
        solution = solve(**{**kw, name: field})
    assert not solution.residual <= 1e-10


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_grid_that_is_all_land(a):
    m = cgrid.CGridMetrics.cartesian(DX, DY, False, False, wet=np.zeros((4, 5), bool))
    cu, cv = (np.full(s, 1e8) for s in face_shapes((4, 5), (False, False)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = solve(np.ones((4, 5)), a, cu, cv, m, basins=basins((4, 5), m))
    assert np.all(solution.x == 0.0) and solution.iterations == 0 and solution.residual == 0.0


def test_a_basin_cut_in_two_by_the_coefficient_shows_in_the_residual():
    m = cgrid.CGridMetrics.cartesian(DX, DY, False, False)
    cu, cv = (np.full(s, 1e8) for s in face_shapes((8, 8), (False, False)))
    cu[:, 4] = 0.0
    r = np.random.default_rng(14).standard_normal((8, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = solve(r, 0.0, cu, cv, m, basins=basins((8, 8), m))
    assert np.all(np.isfinite(solution.x)) and solution.residual > 1e-10


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("name", ["cu", "cv"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_coefficient_that_is_not_finite_on_an_open_face_gives_nan(a, name, value):
    m, kw, wet = system((9, 10), (True, False), 0.3, a, seed=13)
    field = kw[name].copy()
    field.flat[np.flatnonzero({"cu": m.open_u, "cv": m.open_v}[name])[0]] = value
    for r in kw["r"], np.zeros(wet.shape):  # with r = 0 too, where x would be 0
        with np.errstate(all="ignore"):
            solution = solve(**{**kw, "r": r, name: field})
        assert np.all(np.isnan(solution.x[wet])) and np.all(solution.x[~wet] == 0.0)
        assert not solution.residual <= 1e-10


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_coefficient_on_a_closed_face_does_not_matter_even_if_not_finite(a, value):
    m, kw, _ = system((9, 10), (True, False), 0.3, a, seed=13)
    assert not np.all(m.open_u) and not np.all(m.open_v)
    cu, cv = np.where(m.open_u, kw["cu"], value), np.where(m.open_v, kw["cv"], value)
    first, second = solve(**kw), solve(**{**kw, "cu": cu, "cv": cv})
    np.testing.assert_array_equal(first.x, second.x)
    assert (first.iterations, first.residual) == (second.iterations, second.residual)


@pytest.mark.parametrize("a", [1.0, 0.0])
def test_a_guess_much_larger_than_the_solution_is_not_used(a):
    """From such a start the rounding of A x₀ alone would leave a residual above ``tol``."""
    _, kw, wet = system((24, 30), (True, False), 0.3, a, seed=12)
    guess = solve(**kw).x
    small = {**kw, "r": 1e-6 * np.random.default_rng(15).standard_normal(wet.shape)}
    without, with_it = solve(**small), solve(**small, guess=guess)
    assert with_it.residual <= 1e-10
    assert with_it.iterations == without.iterations
    np.testing.assert_array_equal(with_it.x, without.x)
