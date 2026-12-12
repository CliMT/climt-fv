"""Edge-value reconstructions from cell means (spec §5.3).

Every kernel takes cell means padded by ``HALO`` cells on each side of the
transport axis and returns the edge pair ``(qL, qR)`` of the n interior
cells: ``qL[i]`` is the value at the west (lower) face of cell i and
``qR[i]`` the value at its east (upper) face.
"""

from climt_fv._xp import namespace

HALO = 3

# Upwind-biased (odd order): q_R[i] = sum_j c_j * q[i+j]; q_L is the mirror
# image (offset j -> -j). Offsets are relative to cell i.
_UPWIND_R = {
    "upwind1": {0: 1.0},
    "upwind3": {-1: -1 / 6, 0: 5 / 6, 1: 2 / 6},
    "upwind5": {-2: 2 / 60, -1: -13 / 60, 0: 47 / 60, 1: 27 / 60, 2: -3 / 60},
}

# Centred (even order): value at face k = sum_j c_j * q[k+j], offsets relative
# to cell k (face k lies between cells k-1 and k).
_CENTRED = {
    "centred2": {-1: 1 / 2, 0: 1 / 2},
    "centred4": {-2: -1 / 12, -1: 7 / 12, 0: 7 / 12, 1: -1 / 12},
    "centred6": {
        -3: 1 / 60, -2: -8 / 60, -1: 37 / 60, 0: 37 / 60, 1: -8 / 60, 2: 1 / 60,
    },
}

SCHEMES = tuple(_UPWIND_R) + tuple(_CENTRED)


def _combine(q, coeffs, start, count):
    """sum_j c_j * q[..., start + j : start + j + count] (q has the axis last)."""
    return sum(c * q[..., start + j : start + j + count] for j, c in coeffs.items())


def _upwind_pairs(q, coeffs, n):
    qR = _combine(q, coeffs, HALO, n)
    qL = _combine(q, {-j: c for j, c in coeffs.items()}, HALO, n)
    return qL, qR


def _centred_pairs(q, coeffs, n):
    faces = _combine(q, coeffs, HALO, n + 1)  # faces k = 0 .. n
    return faces[..., :-1], faces[..., 1:]


def edge_pairs(q, scheme, *, axis=-1, open_cells=None, eps=None, p=2):
    """Edge pair ``(qL, qR)`` of the interior cells of ``q`` along ``axis``.

    ``q`` is padded by ``HALO`` cells on each side of ``axis`` (length n+6);
    the outputs have length n there. ``scheme`` is one of ``SCHEMES``.
    ``open_cells``, ``eps`` and ``p`` are reserved for per-cell order
    reduction and WENO schemes.
    """
    xp = namespace(q)
    if scheme in _UPWIND_R:
        build, coeffs = _upwind_pairs, _UPWIND_R[scheme]
    elif scheme in _CENTRED:
        build, coeffs = _centred_pairs, _CENTRED[scheme]
    else:
        raise ValueError(f"unknown reconstruction scheme {scheme!r}; expected one of {SCHEMES}")
    qm = xp.moveaxis(q, axis, -1)
    n = qm.shape[-1] - 2 * HALO
    qL, qR = build(qm, coeffs, n)
    return xp.moveaxis(qL, -1, axis), xp.moveaxis(qR, -1, axis)
