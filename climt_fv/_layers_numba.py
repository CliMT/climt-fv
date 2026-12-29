"""numba kernels of ``climt_fv.layers``, which defines what they compute.

Arrays are float64 and contiguous, in the shapes of ``layered_transport``. They run on one thread: the transport of a
2-layer ocean of 128 x 256 cells takes a few tenths of a millisecond.
"""

import numpy as np

from climt_fv._air_column_numba import _compile


@_compile()
def _sum_over_processes(flux, k, j, total):
    for i in range(total.size):
        total[i] = flux[0, k, j, i]
    for p in range(1, flux.shape[0]):
        for i in range(total.size):
            total[i] += flux[p, k, j, i]


@_compile()
def _face_value(before, after, total, centred):
    if centred or total == 0.:
        return 0.5 * (before + after)
    return before if total > 0. else after


@_compile()
def transport(q, flux_x, flux_y, centred_x, centred_y, inflow, upward):
    """``layered_transport`` into ``inflow`` and ``upward``."""
    processes, layers, nlat, nlon = flux_x.shape
    total, value = np.empty(nlon), np.empty(nlon + 1)
    for k in range(layers):
        above_bottom = k < layers - 1
        for j in range(nlat):
            _sum_over_processes(flux_x, k, j, total)
            value[0] = value[nlon] = _face_value(q[k, j, nlon - 1], q[k, j, 0], total[0], centred_x)
            for i in range(1, nlon):
                value[i] = _face_value(q[k, j, i - 1], q[k, j, i], total[i], centred_x)
            for p in range(processes):
                flux = flux_x[p, k, j]
                for i in range(nlon - 1):
                    inflow[p, k, j, i] = flux[i] * value[i] - flux[i + 1] * value[i + 1]
                inflow[p, k, j, nlon - 1] = flux[nlon - 1] * value[nlon - 1] - flux[0] * value[nlon]
                if above_bottom:                                        # what leaves, until it is summed below
                    for i in range(nlon - 1):
                        upward[p, k, j, i] = flux[i + 1] - flux[i]
                    upward[p, k, j, nlon - 1] = flux[0] - flux[nlon - 1]
        for j in range(1, nlat):
            _sum_over_processes(flux_y, k, j, total)
            for i in range(nlon):
                value[i] = _face_value(q[k, j - 1, i], q[k, j, i], total[i], centred_y)
            for p in range(processes):
                flux = flux_y[p, k, j]
                for i in range(nlon):
                    inflow[p, k, j - 1, i] -= flux[i] * value[i]
                    inflow[p, k, j, i] += flux[i] * value[i]
                if above_bottom:
                    for i in range(nlon):
                        upward[p, k, j - 1, i] += flux[i]
                        upward[p, k, j, i] -= flux[i]
    for k in range(layers - 1):
        for j in range(nlat):
            if k > 0:
                for p in range(processes):
                    for i in range(nlon):
                        upward[p, k, j, i] += upward[p, k - 1, j, i]
            _sum_over_processes(upward, k, j, total)
            for i in range(nlon):
                value[i] = q[k + 1, j, i] if total[i] > 0. else q[k, j, i]
            for p in range(processes):
                for i in range(nlon):
                    lifted = upward[p, k, j, i] * value[i]
                    inflow[p, k, j, i] += lifted
                    inflow[p, k + 1, j, i] -= lifted


@_compile()
def sizes(flux, left):
    """The largest size in ``flux``, NaN if one is not finite. ``left``, by process, is raised to that of what is
    left of a face's flux when it is summed over the layers."""
    processes, layers, rows, nlon = flux.shape
    largest, not_finite, over_layers = 0., 0, np.empty(nlon)
    for p in range(processes):
        for j in range(rows):
            for i in range(nlon):
                over_layers[i] = 0.
            for k in range(layers):
                for i in range(nlon):
                    x = flux[p, k, j, i]
                    not_finite += x - x != 0.
                    largest = max(largest, abs(x))
                    over_layers[i] += x
            for i in range(nlon):
                left[p] = max(left[p], abs(over_layers[i]))
    return np.nan if not_finite else largest
