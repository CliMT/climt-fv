"""Static open-cell counts for order reduction at closed faces (spec §5.4).

Host-side NumPy only: these arrays are computed once from the grid's closed
faces and enter the kernels as constants, so the per-cell scheme selection is
trace-safe and has no effect on gradients.
"""

from typing import NamedTuple

import numpy as np

from climt_fv.reconstruct import HALO


class OpenCells(NamedTuple):
    """Consecutive open cells left/right of each cell before a closed face,
    capped at ``HALO``. Integer arrays with the cell axis last."""

    left: np.ndarray
    right: np.ndarray


def open_cells_from_closed(closed_faces, *, periodic) -> OpenCells:
    """``OpenCells`` from a bool array of closed faces along the last axis.

    Bounded axis: n+1 faces (face k between cells k-1 and k); faces 0 and n
    must be closed. Periodic axis: n faces, face 0 between cells n-1 and 0.
    """
    closed = np.asarray(closed_faces, dtype=bool)
    if periodic:
        n = closed.shape[-1]

        left_face = lambda k: np.roll(closed, k, axis=-1)  # noqa: E731  face i-k
        right_face = lambda k: np.roll(closed, -(1 + k), axis=-1)  # noqa: E731  face i+1+k
    else:
        n = closed.shape[-1] - 1
        if n < 1 or not (np.all(closed[..., 0]) and np.all(closed[..., -1])):
            raise ValueError("bounded axis needs n+1 faces with faces 0 and n closed")
        # Faces beyond the walls are never reached (the walls stop the run),
        # so pad with closed faces.
        padded = np.concatenate(
            [np.ones(closed.shape[:-1] + (HALO,), bool), closed,
             np.ones(closed.shape[:-1] + (HALO,), bool)], axis=-1)
        left_face = lambda k: padded[..., HALO - k : HALO - k + n]  # noqa: E731
        right_face = lambda k: padded[..., HALO + 1 + k : HALO + 1 + k + n]  # noqa: E731
    left = np.zeros(closed.shape[:-1] + (n,), int)
    right = np.zeros_like(left)
    run_l = np.ones_like(left, dtype=bool)
    run_r = np.ones_like(run_l)
    for k in range(HALO):
        run_l &= ~left_face(k)
        run_r &= ~right_face(k)
        left += run_l
        right += run_r
    return OpenCells(left, right)


def check_wet(wet) -> np.ndarray:
    """A read-only bool copy of a mask that is 1 or True where a cell is wet and 0 or False on land."""
    wet = np.asarray(wet)
    if not np.all((wet == 0) | (wet == 1)):
        raise ValueError("a mask of wet cells must be 0 or 1 everywhere, or False and True; a cell cannot be partly land")
    wet = wet.astype(bool)
    wet.flags.writeable = False
    return wet


def open_faces(wet, axis, *, periodic) -> np.ndarray:
    """True on the faces along ``axis`` that have a wet cell on both sides, from the bool mask ``wet`` of cells.

    Face k lies between cells k-1 and k: n faces on a periodic axis, and n+1 on a bounded one, whose end faces are
    closed."""
    wet = np.moveaxis(wet, axis, -1)
    if periodic:
        is_open = wet & np.roll(wet, 1, axis=-1)
    else:
        end = np.zeros(wet.shape[:-1] + (1,), bool)
        is_open = np.concatenate([end, wet[..., 1:] & wet[..., :-1], end], axis=-1)
    return np.moveaxis(is_open, -1, axis)


def cell_half_width(oc) -> np.ndarray:
    """Per-cell stencil half-width min(left, right, 2) (upwind and WENO)."""
    return np.minimum(np.minimum(oc.left, oc.right), 2)


def edge_half_widths(oc):
    """Per-cell centred half-widths ``(hL, hR)`` of the west and east faces.

    hR[i] = 0 if right[i] == 0 else min(1 + left[i], right[i], 3);
    hL[i] = 0 if left[i] == 0 else min(left[i], 1 + right[i], 3).
    Both cells adjacent to an open face get the same value.
    """
    left, right = np.asarray(oc.left), np.asarray(oc.right)
    hR = np.where(right == 0, 0, np.minimum(np.minimum(1 + left, right), 3))
    hL = np.where(left == 0, 0, np.minimum(np.minimum(left, 1 + right), 3))
    return hL, hR
