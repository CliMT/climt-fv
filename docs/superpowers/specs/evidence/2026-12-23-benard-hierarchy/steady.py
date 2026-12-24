"""Nusselt number of steady two-dimensional rolls between no-slip plates, by Newton's method on a spectral expansion.

Reference values for the Rayleigh-Benard hierarchy, independent of any finite-volume code. Units as in onset.py. The
streamfunction is a sine series in x and the buoyancy a cosine series, with Chebyshev points in z; u = -dpsi/dz,
w = dpsi/dx. Run: python steady.py"""

import jax
import jax.numpy as jnp
import numpy as np
from onset import cheb

jax.config.update("jax_enable_x64", True)


def solve(Ra, Pr, k, nx=12, nz=28, guess=None, hydrostatic=False):
    """Nu, and the solution as a starting point for another Ra. nx waves in x."""
    nu, kappa = (Pr / Ra)**.5, (Ra * Pr)**-.5
    z, D = cheb(nz)
    D2 = D @ D
    x = np.pi * (np.arange(2 * nx) + .5) / (2 * nx) / k * 1.                          # half a wavelength
    j = np.arange(nx + 1)
    S, C = np.sin(np.outer(k * x, j)), np.cos(np.outer(k * x, j))
    to_s, to_c = np.linalg.pinv(S[:, 1:]), np.linalg.pinv(C)
    K = k * j

    def residual(y):
        psi = jnp.concatenate([jnp.zeros((nz + 1, 1)), y[:(nz + 1) * nx].reshape(nz + 1, nx)], 1)
        b = y[(nz + 1) * nx:].reshape(nz + 1, nx + 1)
        zeta = D2 @ psi - (0 if hydrostatic else 1) * psi * K**2                     # dw/dx - du/dz, or -du/dz
        u, w = -(D @ psi) @ S.T, (psi * K) @ C.T
        r_z = -to_s @ (u * ((zeta * K) @ C.T) + w * ((D @ zeta) @ S.T) - (-b * K) @ S.T).T
        r_z = r_z.T + nu * (D2 @ zeta - zeta * K**2)[:, 1:]
        r_b = -(to_c @ (u * ((-b * K) @ S.T) + w * ((D @ b) @ C.T)).T).T + kappa * (D2 @ b - b * K**2)
        plates = jnp.zeros(nx + 1).at[0].set(.5)                                     # z[0] = 1, z[-1] = 0
        r_z = r_z.at[0].set(psi[0, 1:]).at[-1].set(psi[-1, 1:])
        r_z = r_z.at[1].set((D @ psi)[0, 1:]).at[-2].set((D @ psi)[-1, 1:])
        r_b = r_b.at[0].set(b[0] + plates).at[-1].set(b[-1] - plates)
        return jnp.concatenate([r_z.ravel(), r_b.ravel()])

    if guess is None:
        psi, b = np.zeros((nz + 1, nx)), np.zeros((nz + 1, nx + 1))
        psi[:, 0], b[:, 0], b[:, 1] = .1 * np.sin(np.pi * z)**2, .5 - z, .2 * np.sin(np.pi * z)
        guess = np.r_[psi.ravel(), b.ravel()]
    y, jac = jnp.asarray(guess), jax.jit(jax.jacfwd(residual))
    for _ in range(30):
        dy = jnp.linalg.solve(jac(y), residual(y))
        y = y - dy
        if jnp.max(jnp.abs(dy)) < 1e-11:
            break
    b = y[(nz + 1) * nx:].reshape(nz + 1, nx + 1)
    return -float((D @ b)[-1, 0]), y


if __name__ == "__main__":
    print("Nu with (waves, points) = (12, 28), (16, 36)")
    for Pr, k, hydro, numbers in ((.71, 3.117, False, (2500., 5e3, 1e4, 2e4, 5e4)),
                                  (1., 2 * np.pi, False, (5e3, 1e4, 2e4)),
                                  (1., 2 * np.pi, True, (1500., 2e3))):
        old = [None, None]
        for Ra in numbers:
            row = []
            for i, (nx, nz) in enumerate(((12, 28), (16, 36))):
                value, old[i] = solve(Ra, Pr, k, nx, nz, old[i], hydro)
                row.append(value)
            print(f"  Pr {Pr} k {k:.3f} hydrostatic={hydro!s:6s} Ra {Ra:7.0f}   {row[0]:.6f}  {row[1]:.6f}", flush=True)
