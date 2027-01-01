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

The functions of one level work with ``xp`` and fixed shapes; only ``_conjugate_gradients`` loops over iterations."""

from typing import Any, NamedTuple

import numpy as np

from climt_fv import cgrid
from climt_fv._xp import namespace

_DAMPING = 0.8  # of Jacobi
_SWEEPS = 2  # before and after the coarse level, the same number so that the preconditioner is symmetric
_COARSEST_SWEEPS = 20
_ROUND_OFF = 1e-14  # of |r|: no more than this left once the means are out counts as nothing


class Solution(NamedTuple):
    """What ``solve`` returns: x, the iterations taken, and |r − A x| / |r|."""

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
    mean = xp.bincount(bins, weights=x.ravel(), minlength=count + 1) / cells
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
    for _ in range(sweeps):
        x = x + _DAMPING * level.inverse * (b - _operator(level, x))
    return x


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
    """x and the number of iterations of conjugate gradients for ``operator``(x) = b, until ``size`` of the residual
    is ``tol`` or less.

    It also stops if the preconditioned residual vanishes, as when the operator is 0, and on a direction whose
    curvature is not positive, as can happen when there is no solution."""
    xp = namespace(b, x)
    residual = b - operator(x)
    z = precondition(residual)
    direction, rz = z, xp.sum(residual * z)
    iterations = 0
    while iterations < max_iterations and size(residual) > tol and rz > 0:
        q = operator(direction)
        curvature = xp.sum(direction * q)
        positive = curvature > 0
        step = xp.where(positive, rz / xp.where(positive, curvature, 1.0), 0.0)
        x = x + step * direction
        residual = residual - step * q
        z = precondition(residual)
        rz, previous = xp.where(positive, xp.sum(residual * z), 0.0), rz  # 0 ends the loop
        direction = z + (rz / previous) * direction
        iterations += 1
    return x, iterations


def solve(r, a, cu, cv, m, *, basins=None, guess=None, tol=1e-10, max_iterations=200):
    """The x of a x − ∇·(c ∇x) = r, where ∇· is ``cgrid.divergence`` and ∇ ``cgrid.grad_to_faces``.

    ``r`` and ``guess`` stand at centres (ny, nx), ``cu`` and ``cv`` ≥ 0 on the faces as in ``cgrid``; what they hold
    on closed faces and on land does not matter. ``a`` ≥ 0 is a plain number, not traced. ``m`` are Cartesian metrics.

    With ``a`` = 0 x has one free constant in each basin: ``basins``, the labels that the function ``basins`` makes of
    the same grid, is needed, the mean of r over each basin is taken out, and x has the mean 0 in each. With ``a`` > 0
    ``basins`` is not used. With ``a`` = 0 ``c`` also has to be > 0 on enough open faces to connect each basin: where
    it cuts one in two there may be no solution, which ``residual`` shows.

    Returns ``Solution(x, iterations, residual)``, x being 0 on land. ``residual`` is |r − A x| / |r| in the 2-norm,
    after the means are out of r if ``a`` = 0, and 0 for r = 0, also where no more than 1e-14 |r| is left without the
    means, as for an r that is uniform in each basin; x is then 0. The iterations stop once ``residual`` is ``tol`` or
    less, or after ``max_iterations``; then nothing is raised, and the caller sees ``residual``. With conductances of
    1e6 times a·area and more, round-off can leave it above ``tol``.

    To 1e-10 it takes about 10 to 25 iterations where the coasts are resolved, and where they are as rough as the grid
    a number that grows with the grid, 60 or so at 256²."""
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

    def project(field):
        """The part of ``field`` that the system determines: 0 on land, and with a = 0 no mean in any basin."""
        if a == 0:
            return _without_means(field, labels, count, wet)
        return xp.where(wet, field, 0.0)

    area = xp.broadcast_to(xp.asarray(m.area, dtype=float), shape)
    gu = cgrid.close_faces(xp.asarray(cu, dtype=float), -1, m) * m.len_u / m.dist_u
    gv = cgrid.close_faces(xp.asarray(cv, dtype=float), -2, m) * m.len_v / m.dist_v
    levels = _hierarchy(_level(xp.where(wet, a * area, 0.0), gu[:, :nx], gv[:ny]))

    at_sea = xp.where(wet, xp.asarray(r, dtype=float), 0.0)
    r = project(at_sea)
    # True only for finite numbers: an r that is not finite stays, and its residual is not one that passes tol
    r = xp.where(xp.sum(r * r) < _ROUND_OFF**2 * xp.sum(at_sea * at_sea), 0.0, r)
    norm = xp.sqrt(xp.sum(r * r))
    if norm == 0:
        return Solution(xp.zeros(shape), 0, 0.0)

    def size(residual):
        """|r − A x| / |r| from the residual of the system times the area."""
        return xp.sqrt(xp.sum((residual / area) ** 2)) / norm

    def operator(x):
        return _operator(levels[0], x)

    b = area * r
    x = xp.zeros(shape) if guess is None else project(xp.asarray(guess, dtype=float))
    x, iterations = _conjugate_gradients(operator, lambda residual: project(_v_cycle(levels, residual)), size, b, x,
                                         tol, max_iterations)
    x = project(x)
    return Solution(x, iterations, float(size(b - operator(x))))
