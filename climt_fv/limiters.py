"""Monotone and positive limiters for per-cell parabolas (spec §5.5).

Notation for one cell with mean q̄ and edge values (q_L, q_R):
Δq = q_R − q_L, q₆ = 6[q̄ − (q_L + q_R)/2], and the parabola in the local
coordinate ξ ∈ [0, 1] is q(ξ) = q_L + ξ[Δq + q₆(1 − ξ)], whose mean is q̄.

All functions are element-wise per cell, written against ``xp`` (NumPy or
jax.numpy), and use only "safe" ``where``: both branches are finite for
every input, so JAX gradients never become NaN.
"""

import functools

import numpy as np

from ._xp import namespace
from .reconstruct import HALO

_LEAST = 1e-150  # the derivative of a ratio squares the divisor, which underflows below about 1e-154
COLELLA_SEKORA_C = 1.25  # how much the second differences around a smooth peak may differ


def _dq_q6(qbar, qL, qR):
    return qR - qL, 6.0 * (qbar - 0.5 * (qL + qR))


def parabola_minimum(qbar, qL, qR):
    """Minimum of the cell parabola over ξ ∈ [0, 1].

    It lies at an edge, or at ξ* = (Δq + q₆)/(2q₆) when 0 < ξ* < 1 and q₆ < 0,
    that is q₆ < −|Δq|. Its value there is q_L + (Δq + q₆)²/(4q₆). A |q₆| below
    1e-150 counts as 0."""
    xp = namespace(qbar, qL, qR)
    dq, q6 = _dq_q6(qbar, qL, qR)
    inside = (q6 < -xp.abs(dq)) & (q6 < -_LEAST)
    q6s = xp.where(inside, q6, -1.0)
    vertex = qL + (dq + q6) ** 2 / (4.0 * q6s)
    edge = xp.minimum(qL, qR)
    return xp.where(inside, xp.minimum(edge, vertex), edge)


def positive_parabola(qbar, qL, qR):
    """Shrink the parabola towards q̄ until its minimum is 0 (Zhang & Shu 2010 style).

    If q_min < 0 ≤ q̄: θ = q̄/(q̄ − q_min), edges ← q̄ + θ(edge − q̄).
    If q̄ ≤ 1e-150: both edges become q̄, so that no ratio of such small numbers
    is taken. Other cells are returned bit-identical."""
    xp = namespace(qbar, qL, qR)
    qmin = parabola_minimum(qbar, qL, qR)
    flat = qbar <= _LEAST
    scale = (qmin < 0) & ~flat  # here q̄ − q_min > 1e-150
    denom = xp.where(scale, qbar - qmin, 1.0)
    theta = xp.where(scale, qbar / denom, 1.0)
    sL = xp.where(scale, qbar + theta * (qL - qbar), qL)
    sR = xp.where(scale, qbar + theta * (qR - qbar), qR)
    return xp.where(flat, qbar, sL), xp.where(flat, qbar, sR)


def clip_edges_to_neighbours(q, qL, qR, *, axis=-1):
    """Clip q_R[i] into [min, max] of (q̄_i, q̄_{i+1}) and q_L[i] into that of
    (q̄_{i−1}, q̄_i).

    This enforces the property that the limited-slope face interpolation of
    Colella & Woodward (1984), eqs. (1.6)–(1.8), guarantees (each face value
    lies between the neighbouring means); it is not that construction.

    ``q`` is padded by ``HALO`` along ``axis``; at walls and poles the
    edge-padded halo repeats the boundary cell, so no open-cell information
    is needed in milestone 1.

    Equation numbers not verified against the original paper; they follow
    secondary citations of CW84 eqs. (1.6)–(1.10).
    """
    xp = namespace(q, qL, qR)
    qm = xp.moveaxis(q, axis, -1)
    L = xp.moveaxis(qL, axis, -1)
    R = xp.moveaxis(qR, axis, -1)
    n = qm.shape[-1] - 2 * HALO
    c = qm[..., HALO : HALO + n]
    left = qm[..., HALO - 1 : HALO - 1 + n]
    right = qm[..., HALO + 1 : HALO + 1 + n]
    R = xp.minimum(xp.maximum(R, xp.minimum(c, right)), xp.maximum(c, right))
    L = xp.minimum(xp.maximum(L, xp.minimum(left, c)), xp.maximum(left, c))
    return xp.moveaxis(L, -1, axis), xp.moveaxis(R, -1, axis)


def ppm_monotone(qbar, qL, qR):
    """PPM monotonicity constraints of Colella & Woodward (1984), Sect. 1, eq. (1.10).

    Applied per cell, in this order (the cases are exclusive):

    1. (q_R − q̄)(q̄ − q_L) ≤ 0, a local extremum: q_L = q_R = q̄.
    2. Else if Δq·q₆ > Δq², an extremum near the right edge: q_L = 3q̄ − 2q_R.
    3. Else if −Δq² > Δq·q₆, an extremum near the left edge: q_R = 3q̄ − 2q_L.

    Equation numbers not verified against the original paper; they follow
    secondary citations of CW84 eqs. (1.6)–(1.10).
    """
    xp = namespace(qbar, qL, qR)
    dq, q6 = _dq_q6(qbar, qL, qR)
    extremum = (qR - qbar) * (qbar - qL) <= 0
    left = ~extremum & (dq * q6 > dq * dq)
    right = ~extremum & ~left & (-dq * dq > dq * q6)
    newL = xp.where(extremum, qbar, xp.where(left, 3.0 * qbar - 2.0 * qR, qL))
    newR = xp.where(extremum, qbar, xp.where(right, 3.0 * qbar - 2.0 * qL, qR))
    return newL, newR


def _cells(q, axis, open_cells=None):
    """``cell(j)`` = q̄[i + j] for the interior cells i of the padded ``q``, |j| ≤ HALO, cell axis last.

    With ``open_cells`` it is the last cell on the way from i to i + j before a closed face, which is what the
    padding of a bounded axis repeats beyond its walls."""
    xp = namespace(q)
    q = xp.moveaxis(q, axis, -1)
    n = q.shape[-1] - 2 * HALO

    def at(j):
        return q[..., HALO + j : HALO + j + n]

    def cell(j):
        if open_cells is None or j == 0:
            return at(j)
        reach, step = (open_cells.right, 1) if j > 0 else (open_cells.left, -1)
        if np.all(reach >= abs(j)):
            return at(j)
        value = at(0)
        for k in range(1, abs(j) + 1):
            value = xp.where(reach >= k, at(step * k), value)
        return value

    return cell


def colella_sekora(q, qL, qR, *, axis=-1, open_cells=None):
    """A limiter that leaves smooth peaks alone: Colella & Sekora (2008), after Sekora & Colella (2009).

    With D_i = q̄_{i−1} − 2q̄_i + q̄_{i+1} and C = ``COLELLA_SEKORA_C`` (equation
    numbers of arXiv:0903.4200):

    1. A face value between its two neighbours is kept. Otherwise its curvature
       3(q̄_i − 2f + q̄_{i+1}) is cut to the smallest of itself, C·D_i and
       C·D_{i+1}, or to 0 where a sign differs (eqs. 56–62).
    2. In a cell at an extremum, of the parabola or of the means, both edges
       move towards q̄ by one factor: the smallest of the parabola's second
       difference 6(q_L − 2q̄ + q_R), C·D_{i−1}, C·D_i and C·D_{i+1}, over the
       first of them, or 0 where a sign differs (eqs. 69–75).
    3. Other cells have the overshoot rule of ``ppm_monotone`` (eq. 27).

    At a well-resolved peak the second differences agree and nothing is cut.
    Waves of fewer than about 16 cells still lose some, less than with
    "monotone": the edges of a wave of 8 cells move by up to 0.12 of its
    amplitude, against 0.21, those of 16 cells by 0.002, against 0.05. ``q``
    is padded by ``HALO`` along ``axis``. The second differences reach two
    cells from i; with ``open_cells`` (as in ``reconstruct.edge_pairs``) none
    looks past a closed face, beyond which the last cell is repeated.

    What it does not hold, unlike "monotone":

    - Values can leave the initial range near sharp edges: up to 7 % of the
      range in the slotted cylinders of the validation suite.
    - A tracer that starts at 0 or above can become slightly negative (−1.2 %
      of the total in the chemistry test). Use "positive" or "monotone" for a
      tracer that must not.
    - Sums of tracers are kept to about 1e-4, not to rounding, as an edge can
      jump when the data change by a rounding error. Use "monotone" for tracers
      whose sum matters.
    - With ``walls="extrapolate"`` a tracer does not stay in its range next to
      the walls; nor does it with "monotone".

    Gradients under JAX are those on one side of such a jump."""
    xp = namespace(q, qL, qR)
    cell = _cells(q, axis, open_cells)
    D = {j: cell(j - 1) - 2.0 * cell(j) + cell(j + 1) for j in (-1, 0, 1)}

    def smallest(own, *others):
        """(sign of ``own``, the smallest of all in that direction or 0)"""
        sign = xp.sign(own)
        least = functools.reduce(xp.minimum, [sign * COLELLA_SEKORA_C * d for d in others], sign * own)
        return sign, xp.maximum(least, 0.0)

    def face(f, j):  # between cells j and j + 1
        a, b = cell(j), cell(j + 1)
        sign, size = smallest(3.0 * (a - 2.0 * f + b), D[j], D[j + 1])
        return xp.where((f - a) * (b - f) < 0, 0.5 * (a + b) - sign * size / 6.0, f)

    qbar = cell(0)
    left = face(xp.moveaxis(qL, axis, -1), -1) - qbar
    right = face(xp.moveaxis(qR, axis, -1), 0) - qbar
    extremum = (left * right >= 0) | ((cell(1) - qbar) * (qbar - cell(-1)) <= 0)
    own = 6.0 * (left + right)
    _, size = smallest(own, D[-1], D[0], D[1])
    curved = xp.abs(own) > _LEAST
    factor = xp.where(curved, size / xp.where(curved, xp.abs(own), 1.0), 0.0)
    newL = xp.where(extremum, factor * left, xp.where(xp.abs(left) > 2.0 * xp.abs(right), -2.0 * right, left))
    newR = xp.where(extremum, factor * right, xp.where(xp.abs(right) > 2.0 * xp.abs(left), -2.0 * left, right))
    return xp.moveaxis(qbar + newL, -1, axis), xp.moveaxis(qbar + newR, -1, axis)


def _apply_each(q, qL, qR, names, axis, open_cells):
    """``apply_limiter`` with ``names[i]`` on tracer i: one call for the tracers that share a name."""
    if len(names) != q.shape[0] or axis in (0, -q.ndim):
        raise ValueError(f"limiter must have one name for each tracer along the first axis of q: got {len(names)} "
                         f"names {names} for shape {q.shape}, limited along axis {axis}")
    if not names:
        return qL, qR
    groups = {}
    for i, name in enumerate(names):
        groups.setdefault(name, []).append(i)
    if len(groups) == 1:
        return apply_limiter(q, qL, qR, names[0], axis=axis, open_cells=open_cells)
    xp = namespace(q, qL, qR)
    indices = [np.array(i) for i in groups.values()]
    parts = [apply_limiter(q[i], qL[i], qR[i], name, axis=axis, open_cells=open_cells)
             for name, i in zip(groups, indices)]
    back = np.argsort(np.concatenate(indices))
    return tuple(xp.concatenate(edges)[back] for edges in zip(*parts))


def apply_limiter(q, qL, qR, limiter, *, axis=-1, open_cells=None):
    """Apply ``limiter`` ∈ {None, "monotone", "positive", "colella_sekora"} to edge pairs.

    ``q`` is padded by ``HALO`` along ``axis``. "monotone" clips the edges to
    the neighbouring means, then applies ``ppm_monotone``; "positive" applies
    ``positive_parabola``; "colella_sekora" applies ``colella_sekora``, which
    spares smooth peaks. If ``edge_pairs`` was given ``open_cells``, because
    there are closed faces between the cells, give them here too:
    "colella_sekora" would look across. The others do not, as the edge at a
    closed face is the mean of its cell.

    A tuple or list has one name for each tracer, in the order of the first
    axis of ``q``, which must not be ``axis``: each tracer gets exactly what
    it would get alone with its own limiter. **Tracers whose sum matters must
    share "monotone" or None;** nothing checks this."""
    if isinstance(limiter, (tuple, list)):
        return _apply_each(q, qL, qR, tuple(limiter), axis, open_cells)
    if limiter is None:
        return qL, qR
    if limiter == "colella_sekora":
        return colella_sekora(q, qL, qR, axis=axis, open_cells=open_cells)
    xp = namespace(q, qL, qR)
    qm = xp.moveaxis(q, axis, -1)
    n = qm.shape[-1] - 2 * HALO
    qbar = xp.moveaxis(qm[..., HALO : HALO + n], -1, axis)
    if limiter == "monotone":
        qL, qR = clip_edges_to_neighbours(q, qL, qR, axis=axis)
        return ppm_monotone(qbar, qL, qR)
    if limiter == "positive":
        return positive_parabola(qbar, qL, qR)
    raise ValueError(f"unknown limiter {limiter!r}")
