"""Limiters tried for smooth peaks (prototype, NumPy only; design 2026-12-25-peak-limiter).

Each function has the signature of ``climt_fv.limiters.apply_limiter`` without the name: ``q`` padded by HALO = 3
cells along ``axis``, the edge pair of the interior cells, and returns the limited pair. ``use`` puts one of them in
the place of the library's limiter, for tracers only: the air mass keeps the library's "positive".
"""
import numpy as np

import climt_fv.transport as transport
from climt_fv.limiters import apply_limiter
from climt_fv.reconstruct import HALO


def _cells(q, axis):
    """{j: q[i + j]} of the interior cells i, for j = -3 .. 3, cell axis last."""
    q = np.moveaxis(q, axis, -1)
    n = q.shape[-1] - 2 * HALO
    return {j: q[..., HALO + j: HALO + j + n] for j in range(-HALO, HALO + 1)}


def _between(x, *bounds):
    return np.minimum(np.maximum(x, np.minimum.reduce(bounds)), np.maximum.reduce(bounds))


def lin(q, qL, qR, axis):
    """CAM-FV's default (tp_core.F90, iord = 4, "improved and simplified full monotonic constraint").

    Half the limited slope of cell i is s_i; faces are (q_{i-1} + q_i)/2 + (s_{i-1} - s_i)/3 and each edge may
    differ from q_i by at most 2|s_i|, on the side of the slope. The slopes here are the second-order ones that
    CAM-FV uses in latitude. The given edges are not used."""
    c = _cells(q, axis)

    def s(j):
        half = 0.25 * (c[j + 1] - c[j - 1])
        up = np.maximum.reduce([c[j - 1], c[j], c[j + 1]]) - c[j]
        down = c[j] - np.minimum.reduce([c[j - 1], c[j], c[j + 1]])
        return np.sign(half) * np.minimum.reduce([np.abs(half), up, down])

    left = 0.5 * (c[-1] + c[0]) + (s(-1) - s(0)) / 3
    right = 0.5 * (c[0] + c[1]) + (s(0) - s(1)) / 3
    d = 2 * s(0)
    sign, size = np.sign(d), np.abs(d)
    L = c[0] - sign * np.minimum(size, np.abs(left - c[0]))
    R = c[0] + sign * np.minimum(size, np.abs(right - c[0]))
    return np.moveaxis(L, -1, axis), np.moveaxis(R, -1, axis)


def huynh(q, qL, qR, axis):
    """Huynh's second constraint as CAM-FV has it (tp_core.F90, subroutine huynh, iord = 7; not its default).

    With d_i = q_i - q_{i-1}, q_R must lie between q_i, q_i + 2 d_i and q_i + 2 d_i - (3/2) d_{i-1}; q_L mirrors it."""
    c = _cells(q, axis)
    L, R = np.moveaxis(qL, axis, -1), np.moveaxis(qR, axis, -1)
    a = c[0] + 2 * (c[0] - c[-1])
    R = _between(R, c[0], a, a - 1.5 * (c[-1] - c[-2]))
    b = c[0] - 2 * (c[1] - c[0])
    L = _between(L, c[0], b, b + 1.5 * (c[2] - c[1]))
    return np.moveaxis(L, -1, axis), np.moveaxis(R, -1, axis)


def huynh_both(q, qL, qR, axis):
    """``huynh`` with each edge first moved into the range that the cell on the other side of the face gives it.

    Beside a jump that catches the edge that faces away from the jump as well; on smooth data neither range acts."""
    c = _cells(q, axis)
    L, R = np.moveaxis(qL, axis, -1), np.moveaxis(qR, axis, -1)

    def from_left(x, j):  # the range of the right edge of cell j
        a = c[j] + 2 * (c[j] - c[j - 1])
        return _between(x, c[j], a, a - 1.5 * (c[j - 1] - c[j - 2]))

    def from_right(x, j):  # the range of the left edge of cell j
        b = c[j] - 2 * (c[j + 1] - c[j])
        return _between(x, c[j], b, b + 1.5 * (c[j + 2] - c[j + 1]))

    L, R = from_right(from_left(L, -1), 0), from_left(from_right(R, 1), 0)
    return np.moveaxis(L, -1, axis), np.moveaxis(R, -1, axis)


def _smallest(sign, *curvatures):
    """The smallest of the curvatures in the direction ``sign``, 0 where one of them has the other sign."""
    return np.maximum(np.minimum.reduce([sign * x for x in curvatures]), 0.0)


def colella_sekora(q, qL, qR, axis, C=1.25):
    """Colella & Sekora (2008) in the form of arXiv:0903.4200, eqs. (56)-(75), with the overshoot rule (27).

    A face value outside its two neighbours, and the parabola of a cell at an extremum, keep their size where the
    second differences around them agree in sign and are cut to C times the smallest of them otherwise."""
    c = _cells(q, axis)
    D = {j: c[j + 1] - 2 * c[j] + c[j - 1] for j in range(-2, 3)}
    L, R = np.moveaxis(qL, axis, -1), np.moveaxis(qR, axis, -1)

    def face(f, j):  # between cells j and j + 1
        lo, hi = c[j], c[j + 1]
        own = 3 * (lo - 2 * f + hi)
        sign = np.sign(own)
        new = 0.5 * (lo + hi) - sign * _smallest(sign, C * D[j], own, C * D[j + 1]) / 6
        return np.where((f - lo) * (hi - f) < 0, new, f)

    minus, plus = face(L, -1) - c[0], face(R, 0) - c[0]
    extremum = (plus * minus >= 0) | ((c[1] - c[0]) * (c[0] - c[-1]) <= 0)
    own = 6 * (plus + minus)
    sign = np.sign(own)
    small = _smallest(sign, own, C * D[-1], C * D[0], C * D[1])
    ratio = np.where(own != 0, small / np.where(own != 0, np.abs(own), 1.0), 0.0)
    m = np.where(extremum, ratio * minus, np.where(np.abs(minus) > 2 * np.abs(plus), -2 * plus, minus))
    p = np.where(extremum, ratio * plus, np.where(np.abs(plus) > 2 * np.abs(minus), -2 * minus, plus))
    return np.moveaxis(c[0] + m, -1, axis), np.moveaxis(c[0] + p, -1, axis)


TRIED = {"lin": lin, "huynh": huynh, "huynh_both": huynh_both, "colella_sekora": colella_sekora}


def use(name):
    """Make the library limit tracers with ``name``: one of TRIED, "monotone", "positive" or "none"."""

    def limiter(q, qL, qR, lim, *, axis=-1):
        if lim != "monotone":  # the air mass
            return apply_limiter(q, qL, qR, lim, axis=axis)
        if name in TRIED:
            return TRIED[name](q, qL, qR, axis)
        return apply_limiter(q, qL, qR, None if name == "none" else name, axis=axis)

    transport.apply_limiter = limiter
