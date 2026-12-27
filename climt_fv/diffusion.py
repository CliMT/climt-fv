"""Implicit mixing between the layers of a column, along axis 0, returning the fluxes that did it."""

import numpy as np

from climt_fv import tridiagonal
from climt_fv._compiled import kernels, numpy_only, ready, single
from climt_fv._xp import namespace


def column_diffusion(c, mass, conductance, flux, dt, first=(0., 0.), last=(0., 0.)):
    """One backward-Euler step of the diffusion of ``c``: ``(new_c, fluxes)``.

    With k along axis 0, "above" the higher index, and all other axes independent columns::

        mass[k] (new_c[k] - c[k]) / dt = fluxes[k] - fluxes[k + 1]

    and, on the interfaces between layers, ``fluxes = flux - conductance (new_c_above - new_c_below)``. A flux is
    positive towards increasing index, so each layer changes by what enters through one face minus what leaves through
    the other, both as returned: the column's content changes only by what crosses its two ends.

    ``c`` and ``mass`` have the shape ``(n, ...)``, ``conductance`` ``(n - 1, ...)``, and ``flux`` and ``fluxes``
    ``(n + 1, ...)``. ``mass`` is the storage of a layer: for air its mass in kg m-2, for heat in a solid
    rho c dz. ``conductance`` is rho K / dz between the centres of two layers (K / dz for heat in a solid).
    ``flux`` is the part known beforehand, on all n + 1 interfaces, the two ends included.

    ``first`` and ``last`` are ``(exchange, target)``, scalars or one value for every column, for the face below
    layer 0 and the face above layer n - 1. Each adds ``exchange * (target - new_c)`` of its end layer into the
    column, implicitly: a surface drag (target 0), or a linearised surface flux. With ``exchange`` 0, the default,
    only ``flux`` crosses the face.

    A large ``exchange`` holds the end layer's value at ``target``: ``1e6 * (conductance + mass / dt)``, both of the
    end layer, is enough to hold it to about one part in 1e6 of its difference from the values before the step. Do not
    go far beyond. The two ends of ``fluxes`` are rebuilt from ``target - new_c``, so they carry a rounding error of
    about ``exchange * eps * |c|`` (the interior ones ``conductance * eps * |c|``, with eps the float64 round-off),
    and with a huge ``exchange`` they are wrong or zero although ``new_c`` is right. To hold the face itself, half a
    layer beyond the centre, give that half layer's conductance as ``exchange``.

    ``mass`` must be positive and ``conductance`` and ``exchange`` not negative. NumPy and JAX arrays are accepted,
    and the inputs are not changed. With NumPy arrays of one or two dimensions and numba installed, a compiled kernel
    does the same.
    """
    (first_exchange, first_target), (last_exchange, last_target) = first, last      # refuses what is not a pair
    given = (c, mass, conductance, flux, dt, first_exchange, first_target, last_exchange, last_target)
    if _fits(*given) and kernels() is not None:
        return _compiled_step(*given)
    xp = namespace(*given)
    # one in the end layer, to add each end's terms there; with a single layer both ends are that layer
    bottom = xp.concatenate([xp.ones_like(c[:1], dtype=float), xp.zeros_like(c[1:], dtype=float)])
    top = bottom[::-1]
    between = dt * conductance
    zero = xp.zeros_like(c[:1], dtype=float)
    below = xp.concatenate([zero, between])
    above = xp.concatenate([between, zero])
    diagonal = mass + below + above + dt * (first_exchange * bottom + last_exchange * top)
    right = (mass * c + dt * (flux[:-1] - flux[1:])
             + dt * (first_exchange * first_target * bottom + last_exchange * last_target * top))
    new = tridiagonal.solve(-below, diagonal, -above, right)

    # rebuilt from the new values, so that the budget above is that of the returned fluxes
    fluxes = xp.concatenate([flux[:1] + first_exchange * (first_target - new[:1]),
                             flux[1:-1] - conductance * (new[1:] - new[:-1]),
                             flux[-1:] - last_exchange * (last_target - new[-1:])])
    return new, fluxes


def _fits(c, mass, conductance, flux, dt, *ends):
    """Whether the kernel can take these arguments; the array code broadcasts the rest, or refuses it."""
    if not numpy_only(c, mass, conductance, flux, dt, *ends) or np.ndim(c) not in (1, 2) or not single(dt):
        return False
    n, columns = c.shape[0], c.shape[1:]
    if not (c.shape == np.shape(mass) and np.shape(conductance) == (n - 1, *columns)
            and np.shape(flux) == (n + 1, *columns)):
        return False
    for end in ends:
        if type(end) is not float and np.shape(end) not in ((), columns):
            return False
    return True


def _compiled_step(c, mass, conductance, flux, dt, *ends):
    shape, columns = c.shape, c.shape[1:]
    if c.ndim == 1:
        c, mass, conductance, flux = c[:, None], mass[:, None], conductance[:, None], flux[:, None]
    n, ncol = c.shape
    by_column = np.empty((4, ncol))
    for row, end in zip(by_column, ends, strict=True):
        row[:] = end
    new, fluxes = np.empty((n, ncol)), np.empty((n + 1, ncol))
    kernels().diffuse(ncol)(
        ready(c, (n, ncol)), ready(mass, (n, ncol)), ready(conductance, (n - 1, ncol)), ready(flux, (n + 1, ncol)),
        float(dt), by_column, new, fluxes)
    return new.reshape(shape), fluxes.reshape((n + 1, *columns))
