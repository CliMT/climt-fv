"""The divergence of a C-grid wind in the Boussinesq box, and the pressure projection that removes it.

The Poisson equation is solved for the discrete second differences themselves, by a Fourier transform in x and y and a
cosine transform in z, so the projection is exact to round-off and no solver tolerance enters the budgets.
"""

import numpy as np

from climt_fv._xp import namespace


def _horizontal_divergence(xp, u, v, config):
    _, dy, dx = config.spacing
    return (xp.roll(u, -1, -1) - u) / dx + (xp.roll(v, -1, -2) - v) / dy


def divergence(u, v, w, config):
    """The divergence in each cell, shape (..., nz, ny, nx); ``w`` has nz + 1 levels."""
    xp = namespace(u, v, w)
    dz = config.spacing[0]
    return _horizontal_divergence(xp, u, v, config) + (w[..., 1:, :, :] - w[..., :-1, :, :]) / dz


def _inverse(eigenvalues):
    """1 / eigenvalues, and 0 for the mean mode, whose eigenvalue is 0."""
    return np.where(eigenvalues > 0, 1.0 / np.where(eigenvalues > 0, eigenvalues, 1.0), 0.0)


def _horizontal_eigenvalues(config):
    """Of minus the second differences in y and x, shape (ny, nx // 2 + 1) as ``rfft2`` orders the modes."""
    _, ny, nx = config.shape
    _, dy, dx = config.spacing
    kx = (2 - 2 * np.cos(2 * np.pi * np.arange(nx // 2 + 1) / nx)) / dx**2
    ky = (2 - 2 * np.cos(2 * np.pi * np.arange(ny) / ny)) / dy**2
    return ky[:, None] + kx


def _solve(xp, rhs, config):
    """phi with a discrete Laplacian of ``rhs``, with no flux through the plates and no mean.

    A ``rhs`` with one level is solved in y and x only."""
    nz, ny, nx = config.shape
    k2 = _horizontal_eigenvalues(config)
    if rhs.shape[-3] == 1:
        return xp.fft.irfft2(xp.fft.rfft2(rhs) * -_inverse(k2), s=(ny, nx))
    # The orthonormal cosine matrix makes the second difference with no flux at the plates diagonal.
    c = np.sqrt(2 / nz) * np.cos(np.pi * np.outer(np.arange(nz), np.arange(nz) + 0.5) / nz)
    c[0] /= np.sqrt(2)
    kz = (2 - 2 * np.cos(np.pi * np.arange(nz) / nz)) / config.spacing[0]**2
    hat = xp.fft.rfft2(xp.einsum("mk,...kji->...mji", c, rhs)) * -_inverse(kz[:, None, None] + k2)
    return xp.einsum("mk,...mji->...kji", c, xp.fft.irfft2(hat, s=(ny, nx)))


def project(u, v, w, config):
    """(u, v, w) with the divergence removed.

    Non-hydrostatic: the gradient of a pressure is subtracted from all three components, which does no work on a
    divergence-free wind. Hydrostatic: one pressure per column is subtracted from u and v, which leaves the column mean
    of their divergence 0, and w follows from continuity, upward from the lower plate; the input ``w`` is not used.
    ``w`` is 0 on the plates, on input and on output."""
    xp = namespace(u, v, w)
    dz, dy, dx = config.spacing
    if config.hydrostatic:
        rhs = xp.mean(_horizontal_divergence(xp, u, v, config), axis=-3, keepdims=True)
    else:
        rhs = divergence(u, v, w, config)
    phi = _solve(xp, rhs, config)
    u = u - (phi - xp.roll(phi, 1, -1)) / dx
    v = v - (phi - xp.roll(phi, 1, -2)) / dy
    if config.hydrostatic:
        inner = -dz * xp.cumsum(_horizontal_divergence(xp, u, v, config), axis=-3)[..., :-1, :, :]
    else:
        inner = w[..., 1:-1, :, :] - (phi[..., 1:, :, :] - phi[..., :-1, :, :]) / dz
    plate = xp.zeros_like(w[..., :1, :, :])
    return u, v, xp.concatenate([plate, inner, plate], axis=-3)
