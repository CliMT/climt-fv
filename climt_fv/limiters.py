"""Monotone and positive limiters for per-cell parabolas (spec §5.5).

Notation for one cell with mean q̄ and edge values (q_L, q_R):
Δq = q_R − q_L, q₆ = 6[q̄ − (q_L + q_R)/2], and the parabola in the local
coordinate ξ ∈ [0, 1] is q(ξ) = q_L + ξ[Δq + q₆(1 − ξ)], whose mean is q̄.

All functions are element-wise per cell, written against ``xp`` (NumPy or
jax.numpy), and use only "safe" ``where``: both branches are finite for
every input, so JAX gradients never become NaN.
"""

from ._xp import namespace
from .reconstruct import HALO


def _dq_q6(qbar, qL, qR):
    return qR - qL, 6.0 * (qbar - 0.5 * (qL + qR))


def parabola_minimum(qbar, qL, qR):
    """Minimum of the cell parabola over ξ ∈ [0, 1].

    It lies at an edge, or at ξ* = (Δq + q₆)/(2q₆) when q₆ < 0 and
    0 < ξ* < 1, where its value is q_L + (Δq + q₆)²/(4q₆)."""
    xp = namespace(qbar, qL, qR)
    dq, q6 = _dq_q6(qbar, qL, qR)
    concave_up = q6 < 0
    q6s = xp.where(concave_up, q6, -1.0)  # guard the divisions
    xi = (dq + q6) / (2.0 * q6s)
    inside = concave_up & (xi > 0) & (xi < 1)
    vertex = qL + (dq + q6) ** 2 / (4.0 * q6s)
    edge = xp.minimum(qL, qR)
    return xp.where(inside, xp.minimum(edge, vertex), edge)


def positive_parabola(qbar, qL, qR):
    """Shrink the parabola towards q̄ until its minimum is 0 (Zhang & Shu 2010 style).

    If q_min < 0 ≤ q̄: θ = q̄/(q̄ − q_min), edges ← q̄ + θ(edge − q̄).
    If q̄ ≤ 0: both edges become q̄. Other cells are returned bit-identical.
    The division is guarded so an all-zero cell (0/0) stays finite."""
    xp = namespace(qbar, qL, qR)
    qmin = parabola_minimum(qbar, qL, qR)
    nonpos = qbar <= 0
    scale = (qmin < 0) & ~nonpos  # here q̄ − q_min > 0
    denom = xp.where(scale, qbar - qmin, 1.0)
    theta = xp.where(scale, qbar / denom, 1.0)
    sL = xp.where(scale, qbar + theta * (qL - qbar), qL)
    sR = xp.where(scale, qbar + theta * (qR - qbar), qR)
    return xp.where(nonpos, qbar, sL), xp.where(nonpos, qbar, sR)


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
    2. Else if Δq·q₆ > Δq², overshoot near the left edge: q_L = 3q̄ − 2q_R.
    3. Else if −Δq² > Δq·q₆, overshoot near the right edge: q_R = 3q̄ − 2q_L.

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


def apply_limiter(q, qL, qR, limiter, *, axis=-1):
    """Apply ``limiter`` ∈ {None, "monotone", "positive"} to edge pairs.

    ``q`` is padded by ``HALO`` along ``axis``. "monotone" clips the edges to
    the neighbouring means, then applies ``ppm_monotone``; "positive" applies
    ``positive_parabola``."""
    if limiter is None:
        return qL, qR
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
