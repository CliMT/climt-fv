"""a x − ∇·(c ∇x) = r on a Cartesian C grid with coasts, for the implicit free surface or the rigid lid of an ocean.

x and r stand at centres and c ≥ 0 on the faces, as in ``cgrid``, whose ``grad_to_faces`` and ``divergence`` make the
operator. Nothing flows through a closed face, a wall or a coast.

The method is conjugate gradients with one multigrid V-cycle as the preconditioner. In conductances,
G_u = c_u dy/dx and G_v = c_v dx/dy, the system times the area of a cell is

    a·area x_i + Σ_faces G (x_i − x_neighbour) = area r_i

With the first face of a bounded axis set to 0 and its last one left out, every axis is treated as periodic with as
many faces as cells. A coarse cell is a 2 × 2 block, the last one smaller on an axis of odd length: its a·area is the
sum of theirs, and the conductance between two blocks is the sum over the faces between them, divided by 2. Land has
neither, so coasts need nothing of their own.

The functions of one level work with ``xp`` and fixed shapes. The loops are over the sweeps of ``_smooth`` and over the
iterations of ``_conjugate_gradients``, and are ``lax`` loops under JAX. There the iterations are inside
``lax.custom_linear_solve``, so that the gradients are not taken through them: a tangent or cotangent of x costs one
more solve with the same matrix."""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import cgrid
from climt_fv._xp import namespace

_DAMPING = 0.8  # of Jacobi
_SWEEPS = 2  # before and after the coarse level, the same number so that the preconditioner is symmetric
_COARSEST_SWEEPS = 20
_ROUND_OFF = 1e-14  # of |r|: no more than this left once the means are out counts as nothing


class Solution(NamedTuple):
    """What ``solve`` returns: x, the iterations taken, and |r − A x| / |r|.

    Under JAX ``iterations`` and ``residual`` are arrays of no dimension, without gradients."""

    x: Any
    iterations: int
    residual: float


class _Level(NamedTuple):
    """One grid of the V-cycle, all arrays (ny, nx)."""

    d: Any  # a·area
    gu: Any  # the conductance of the face before each cell along x, periodic
    gv: Any  # likewise along y
    inverse: Any  # 1 over the diagonal, 0 where that is 0


# ------------------------------------------------------------------ basins


def _refuse_poles(m):
    if m.poles:
        raise ValueError("m has poles; the elliptic solve takes Cartesian metrics only")


def _wet_cells(shape, m):
    if m.wet is None:
        return np.ones(shape, bool)
    if m.wet.shape != shape:
        raise ValueError(f"m has a mask of wet cells of shape {m.wet.shape}, not {shape}")
    return m.wet


def _faces(shape, axis, m):
    """The shape of a field on the faces along ``axis``."""
    ny, nx = shape
    if axis == -1:
        return ny, nx if m.periodic_x else nx + 1
    return ny if m.periodic_y else ny + 1, nx


def basins(shape, m):
    """The basins of a grid of ``shape`` (ny, nx): the sets of wet cells that open faces connect, periodic axes
    included.

    Returns an integer NumPy array (ny, nx), −1 on land and 0, 1, … in the basins. ``m`` are Cartesian metrics, with
    or without a mask."""
    _refuse_poles(m)
    shape = tuple(shape)
    wet = _wet_cells(shape, m)
    ny, nx = shape
    cell = np.arange(ny * nx).reshape(shape)
    pairs = []
    for axis in -1, -2:
        is_open = cgrid.close_faces(np.ones(_faces(shape, axis, m)), axis, m)[:ny, :nx] > 0
        pairs.append((cell[is_open], np.roll(cell, 1, axis=axis)[is_open]))
    p, q = (np.concatenate(side) for side in zip(*pairs))
    # Every cell points to one of its basin with a number no larger than its own. Each round hooks the larger of the
    # two ends of a face to the smaller and then follows the pointers to their ends.
    label = np.arange(ny * nx)
    while not np.array_equal(label[p], label[q]):
        np.minimum.at(label, np.maximum(label[p], label[q]), np.minimum(label[p], label[q]))
        while not np.array_equal(label, label[label]):
            label = label[label]
    out = np.full(shape, -1)
    out[wet] = np.unique(label.reshape(shape)[wet], return_inverse=True)[1]
    return out


def _without_means(x, labels, count, wet):
    """``x`` without its mean in each of the ``count`` basins of ``labels``, and 0 on land."""
    xp = namespace(x)
    bins = (labels + 1).ravel()  # land is bin 0
    cells = np.maximum(np.bincount(bins, minlength=count + 1), 1)
    length = {"minlength": count + 1} if xp is np else {"length": count + 1}  # jit needs the length
    mean = xp.bincount(bins, weights=x.ravel(), **length) / cells
    return xp.where(wet, x - mean[labels + 1], 0.0)


# ------------------------------------------------------------------ the V-cycle


def _level(d, gu, gv):
    xp = namespace(d, gu, gv)
    ny, nx = d.shape
    gu, gv = gu * (nx > 1), gv * (ny > 1)  # a periodic axis of one cell has a face with itself, which does nothing
    diagonal = d + gu + xp.roll(gu, -1, axis=1) + gv + xp.roll(gv, -1, axis=0)
    inverse = xp.where(diagonal > 0, 1.0 / xp.where(diagonal > 0, diagonal, 1.0), 0.0)
    return _Level(d, gu, gv, inverse)


def _operator(level, x):
    """a·area x_i + Σ_faces G (x_i − x_neighbour)."""
    xp = namespace(x, level.d)
    fu = level.gu * (x - xp.roll(x, 1, axis=1))
    fv = level.gv * (x - xp.roll(x, 1, axis=0))
    return level.d * x + fu - xp.roll(fu, -1, axis=1) + fv - xp.roll(fv, -1, axis=0)


def _block_sums(a, by_y, by_x):
    """The sums of ``a`` over blocks of ``by_y`` × ``by_x`` cells; a block that reaches past the end has fewer."""
    xp = namespace(a)
    ny, nx = a.shape
    a = xp.pad(a, ((0, -ny % by_y), (0, -nx % by_x)))
    return a.reshape(a.shape[0] // by_y, by_y, a.shape[1] // by_x, by_x).sum(axis=(1, 3))


def _coarsen(level):
    # The faces between blocks are every second one, from the first.
    return _level(_block_sums(level.d, 2, 2), _block_sums(level.gu[:, ::2], 2, 1) / 2,
                  _block_sums(level.gv[::2], 1, 2) / 2)


def _hierarchy(fine):
    levels = [fine]
    while max(levels[-1].d.shape) > 2:
        levels.append(_coarsen(levels[-1]))
    return levels


def _smooth(level, x, b, sweeps):
    def sweep(_, x):
        return x + _DAMPING * level.inverse * (b - _operator(level, x))

    if namespace(x, b, level.d) is np:
        for k in range(sweeps):
            x = sweep(k, x)
        return x
    # A loop, not the sweeps in a row: XLA on the CPU computes a chain of stencils anew where it reads it, and the
    # cost grows much faster than the number of sweeps
    from jax import lax

    return lax.fori_loop(0, sweeps, sweep, x)


def _v_cycle(levels, b):
    """An approximate solution on ``levels[0]`` with the right side ``b``, from 0."""
    xp = namespace(b, levels[0].d)
    level = levels[0]
    x = _DAMPING * level.inverse * b  # the first sweep, from 0
    if len(levels) == 1:
        return _smooth(level, x, b, _COARSEST_SWEEPS - 1)
    x = _smooth(level, x, b, _SWEEPS - 1)
    coarse = _v_cycle(levels[1:], _block_sums(b - _operator(level, x), 2, 2))
    ny, nx = b.shape
    x = x + xp.repeat(xp.repeat(coarse, 2, axis=0), 2, axis=1)[:ny, :nx]
    return _smooth(level, x, b, _SWEEPS)


# ------------------------------------------------------------------ the solve


def _conjugate_gradients(operator, precondition, size, b, x, tol, max_iterations):
    """x, the number of iterations and the residual of conjugate gradients for ``operator``(x) = b, until ``size`` of
    the residual is ``tol`` or less.

    It also stops if the preconditioned residual vanishes, as when the operator is 0, and on a direction whose
    curvature is not positive, as can happen when there is no solution."""
    xp = namespace(b, x)
    residual = b - operator(x)
    z = precondition(residual)

    def proceed(state):
        _, residual, _, rz, iterations = state
        return (iterations < max_iterations) & (size(residual) > tol) & (rz > 0)

    def advance(state):
        x, residual, direction, rz, iterations = state
        q = operator(direction)
        curvature = xp.sum(direction * q)
        positive = curvature > 0
        step = xp.where(positive, rz / xp.where(positive, curvature, 1.0), 0.0)
        x = x + step * direction
        residual = residual - step * q
        z = precondition(residual)
        rz, previous = xp.where(positive, xp.sum(residual * z), 0.0), rz  # 0 ends the loop
        direction = z + (rz / previous) * direction
        return x, residual, direction, rz, iterations + 1

    state = x, residual, z, xp.sum(residual * z), 0
    if xp is np:
        while proceed(state):
            state = advance(state)
    else:
        from jax import lax

        state = lax.while_loop(proceed, advance, state)
    x, residual, _, _, iterations = state
    return x, iterations, residual


def solve(r, a, cu, cv, m, *, basins=None, guess=None, tol=1e-10, max_iterations=200):
    """The x of a x − ∇·(c ∇x) = r, where ∇· is ``cgrid.divergence`` and ∇ ``cgrid.grad_to_faces``.

    ``r`` and ``guess`` stand at centres (ny, nx), ``cu`` and ``cv`` ≥ 0 on the faces as in ``cgrid``; what they hold
    on closed faces and on land does not matter. ``a`` ≥ 0 is a plain number, not traced. ``m`` are Cartesian metrics.

    With ``a`` = 0 x has one free constant in each basin: ``basins``, the labels that the function ``basins`` makes of
    the same grid, is needed, the mean of r over each basin is taken out, and x has the mean 0 in each. With ``a`` > 0
    ``basins`` is not used. With ``a`` = 0 ``c`` also has to be > 0 on enough open faces to connect each basin: where
    it cuts one in two there may be no solution, which ``residual`` shows.

    Returns ``Solution(x, iterations, residual)``, x being 0 on land. ``residual`` is |r − A x| / |r| in the 2-norm,
    after the means are out of r if ``a`` = 0. With finite ``cu`` and ``cv`` it is 0 for r = 0, and also where no more
    than 1e-14 |r| is left without the means, as for an r that is uniform in each basin; x is then 0. The iterations
    stop once ``residual`` is ``tol`` or less, or after ``max_iterations``; then nothing is raised, and the caller sees
    ``residual``. With conductances of 1e6 times a·area and more, round-off can leave it above ``tol``.

    A solve, be it for x, a tangent or a cotangent, whose own residual is not finite gives NaN at sea: for x with NaN or
    inf in ``r``, and for all three with NaN or inf in ``cu`` or ``cv`` on an open face. The iterations start from
    ``guess``, or from 0 if the residual of ``guess`` is larger than |r|.

    With a JAX array among ``r``, ``cu``, ``cv`` and ``guess`` it works under ``jit`` and ``vmap`` and has gradients
    with respect to ``r``, ``cu`` and ``cv``, forward and reverse, none with respect to ``guess``. Each is one more
    solve to the same ``tol``, from 0, whose iterations and residual are not returned. ``residual`` says nothing of
    the gradients: ``max_iterations`` has to suffice for a solve from 0, also where a good guess makes the first solve
    short. ``a`` and ``basins`` are not traced. The gradients are those of the x above, with the mean 0 in each basin
    if ``a`` = 0. Outside ``jit`` every call compiles anew, about half a second on a small grid, so call it inside one.

    To 1e-10 it takes about 10 to 45 iterations where the cells are nearly square and the coasts resolved, more with a
    larger c/(a·area), and where the coasts are as rough as the grid a number that grows with the grid, 60 or so at
    256². Flat cells take many more: on 128² with ``a`` = 0, 20 for dx/dy = 1 and 216, past the default
    ``max_iterations``, for dx/dy = 10; raise it there."""
    _refuse_poles(m)
    xp = namespace(r, cu, cv, guess, *m)
    shape = np.shape(r)
    if len(shape) != 2:
        raise ValueError(f"r needs two axes, (ny, nx); got the shape {shape}")
    for name, field, expected in (("cu", cu, _faces(shape, -1, m)), ("cv", cv, _faces(shape, -2, m)),
                                  ("guess", guess, shape)):
        if field is not None and np.shape(field) != expected:
            raise ValueError(f"{name} needs the shape {expected}; got {np.shape(field)}")
    if not a >= 0:
        raise ValueError(f"a must be 0 or more; got {a!r}")
    wet = _wet_cells(shape, m)
    ny, nx = shape

    if a == 0:
        if basins is None:
            raise ValueError("basins is needed with a = 0: the labels that climt_fv.elliptic.basins returns")
        if np.shape(basins) != shape or not np.array_equal(np.asarray(basins) >= 0, wet):
            raise ValueError(f"basins must be the labels of the grid of m, of shape {shape} and -1 on its land")
        labels = np.asarray(basins)
        count = int(labels.max()) + 1

    if xp is np:
        def stop_gradient(field):
            return field
    else:
        from jax import lax

        stop_gradient = lax.stop_gradient

    def project(field):
        """The part of ``field`` that the system determines: 0 on land, and with a = 0 no mean in any basin."""
        if a == 0:
            return _without_means(field, labels, count, wet)
        return xp.where(wet, field, 0.0)

    area = xp.broadcast_to(xp.asarray(m.area, dtype=float), shape)
    gu = cgrid.close_faces(xp.asarray(cu, dtype=float), -1, m) * m.len_u / m.dist_u
    gv = cgrid.close_faces(xp.asarray(cv, dtype=float), -2, m) * m.len_v / m.dist_v
    levels = _hierarchy(_level(xp.where(wet, a * area, 0.0), gu[:, :nx], gv[:ny]))

    def without_round_off(field, at_sea):
        """``field``, the projection of ``at_sea``, or 0 if no more than round-off of it is left."""
        # True only for finite numbers: a field that is not finite stays, and its residual is not one that passes tol
        nothing = xp.sum(field * field) < _ROUND_OFF**2 * xp.sum(at_sea * at_sea)
        # Subtracted, so that the derivative is the same for an r of which nothing is left
        return field - stop_gradient(xp.where(nothing, field, 0.0))

    def norm_of(field):
        return xp.sqrt(xp.sum(field * field))

    def size(residual, norm):
        """|r − A x| / |r| from the residual of the system times the area; ``norm`` is |r|, and 0 / 0 counts as 0."""
        return xp.sqrt(xp.sum((residual / area) ** 2)) / xp.where(norm == 0, 1.0, norm)

    def operator(x):
        return _operator(levels[0], x)

    def iterate(operator, b, x, norm):
        """x and the iterations for ``operator``(x) = b from ``x``; ``norm`` is |b / area|, and if that is 0 so is x.

        Where the residual is not finite, x is NaN at sea: a derivative returns no residual that would show it."""
        x = xp.where(norm == 0, 0.0, x)
        if start is not None:
            # From an x much larger than the solution the rounding of A x alone can leave a residual above tol.
            # A residual that is not finite is not > 1, so that such a guess stays and shows.
            x = xp.where(size(b - operator(x), norm) > 1, 0.0, x)
        x, iterations, residual = _conjugate_gradients(
            operator, lambda residual: project(_v_cycle(levels, residual)), lambda residual: size(residual, norm),
            b, x, tol, max_iterations)
        return xp.where(wet & ~xp.isfinite(size(residual, norm)), xp.nan, project(x)), iterations

    at_sea = xp.where(wet, xp.asarray(r, dtype=float), 0.0)
    r = without_round_off(project(at_sea), at_sea)
    norm = norm_of(stop_gradient(r))
    b = area * r
    start = None if guess is None else stop_gradient(project(xp.asarray(guess, dtype=float)))

    if xp is np:
        x, iterations = iterate(operator, b, xp.zeros(shape) if start is None else start, norm)
    else:
        def linear_solve(matvec, rhs):
            # Solves for x, and for its tangents and cotangents, whose right sides have other sizes and may have
            # means, which go out. Only b itself starts from the guess.
            at_sea = xp.where(wet, rhs, 0.0)
            projected = without_round_off(project(at_sea), at_sea)
            x = xp.zeros(shape) if start is None else xp.where(xp.all(rhs == b), start, 0.0)
            return iterate(matvec, projected, x, norm_of(projected / area))

        x, iterations = lax.custom_linear_solve(operator, b, linear_solve, symmetric=True, has_aux=True)
    residual = size(stop_gradient(b - operator(x)), norm)
    return Solution(x, iterations, float(residual) if xp is np else residual)
