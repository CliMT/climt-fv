"""Linear waves in an isothermal atmosphere at rest under a lid of constant pressure: the reference for the vertical slice.

Independent of the finite-volume code. The unknowns are the displacements of air parcels, X sin(kx) along x and Z cos(kx) upward. To second
order the energy per unit area, averaged over x and times 2, is

    kinetic      integral of rho0 (X_t^2 + delta Z_t^2)/2 dz
    potential    integral of [gamma p0 (kX + Z')^2/2 - rho0 g k X Z - (p0/c_v) sigma' (kX + Z')] dz,    Z = 0 at the ground,

where sigma' is the disturbance of entropy that a parcel keeps. The constant pressure at the lid has cancelled a boundary term, so the lid needs no
condition of its own. Legendre polynomials in z turn this into M q_tt = -K q - f with K symmetric, so no mode can grow through the discretisation.
Because the background temperature is uniform, T', u and w are the same to first order on any coordinate surface.

    python linear_waves.py      # checks (seconds)
"""

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import eigh

G, R, CP = 9.81, 287., 1004.
CV = CP - R
GAMMA = CP / CV


def matrices(k, T0, p_ground, p_top, n):
    """(M_X, M_Z, K, heights and weights of the quadrature, values and slopes of the basis), s = z/depth from 0 to 1."""
    H = R * T0 / G
    depth = H * np.log(p_ground / p_top)
    x, wt = legendre.leggauss(2 * n + 16)
    z, wt = (x + 1) / 2 * depth, wt * depth / 2
    P = legendre.legvander(x, n - 1)
    dP = np.stack([legendre.legval(x, legendre.legder(np.eye(n)[i])) for i in range(n)], 1) * 2 / depth
    norm = np.sqrt(2 * np.arange(n) + 1)
    P, dP = P * norm, dP * norm
    B, dB = P * (z / depth)[:, None], dP * (z / depth)[:, None] + P / depth         # vanish at the ground
    p0 = p_ground * np.exp(-z / H)
    rho = p0 / (R * T0)

    def inner(a, weight, b):
        return a.T @ ((wt * weight)[:, None] * b)

    K = np.block([[k * k * inner(P, GAMMA * p0, P), k * inner(P, GAMMA * p0, dB) - k * G * inner(P, rho, B)],
                  [k * inner(dB, GAMMA * p0, P) - k * G * inner(B, rho, P), inner(dB, GAMMA * p0, dB)]])
    return inner(P, rho, P), inner(B, rho, B), K, z, wt, p0, P, B, dB


def evolve(k, T, time, T0, p_ground, p_top, hydrostatic, n):
    """T', u (times i), w at the quadrature heights, from T' there and undisturbed mass in each layer."""
    M_X, M_Z, K, z, wt, p0, P, B, dB = matrices(k, T0, p_ground, p_top, n)
    sigma = CP * T / T0
    f = -np.r_[k * P.T @ (wt * p0 / CV * sigma), dB.T @ (wt * p0 / CV * sigma)]
    # hydrostatic start: Z' = T'/T0, in the metric of the potential energy
    Z0 = np.linalg.solve(K[n:, n:], dB.T @ (wt * GAMMA * p0 * T / T0))
    if hydrostatic:
        slave = -np.linalg.solve(K[n:, n:], np.c_[K[n:, :n], f[n:, None]])
        L, z_f = slave[:, :-1], slave[:, -1]
        reduced, force = K[:n, :n] + K[:n, n:] @ L, -(f[:n] + K[:n, n:] @ z_f)
        square, V = eigh((reduced + reduced.T) / 2, M_X)
        X0 = np.zeros(n)
    else:
        mass = np.zeros_like(K)
        mass[:n, :n], mass[n:, n:] = M_X, M_Z
        square, V = eigh((K + K.T) / 2, mass)
        X0 = np.r_[np.zeros(n), Z0]
        force = -(f + K @ X0)
    omega = np.sqrt(np.maximum(square, 0))
    amplitude = V.T @ force
    turn = omega * time
    q = X0 + V @ (amplitude * .5 * time**2 * np.sinc(turn / 2 / np.pi)**2)          # (1 - cos)/omega^2
    v = V @ (amplitude * time * np.sinc(turn / np.pi))                              # sin/omega
    if hydrostatic:
        X, X_t, Z, Z_t = q, v, L @ q + z_f, L @ v
    else:
        X, Z, X_t, Z_t = q[:n], q[n:], v[:n], v[n:]
    D = k * P @ X + dB @ Z
    return T0 * (sigma / CP + R / CP * (sigma / CV - GAMMA * D)), P @ X_t, B @ Z_t, np.sqrt(np.abs(square)), square.min() / square.max()


def solve(T_start, length, time, heights, nx, *, T0=250., p_ground=1e5, p_top=2.5e4, hydrostatic=False, wind=0., n=24):
    """T' and w at the cell centres (i + 1/2) length/nx and u at the western faces i length/nx, each (heights, x).

    ``T_start(x, s)`` is T' at the start, s = z/depth; ``heights`` in m."""
    s = (legendre.leggauss(2 * n + 16)[0] + 1) / 2
    depth = R * T0 / G * np.log(p_ground / p_top)
    to = legendre.legvander(2 * np.asarray(heights) / depth - 1, n + 8)
    fit = to @ np.linalg.pinv(legendre.legvander(2 * s - 1, n + 8))
    x = (np.arange(nx) + .5) * length / nx
    Th = np.fft.rfft(T_start(x[None], s[:, None]), axis=1)
    k = 2 * np.pi * np.fft.rfftfreq(nx, length / nx)
    out = np.zeros((3, len(s), len(k)), complex)
    for i, ki in enumerate(k):
        if np.abs(Th[:, i]).max() < 1e-12 * np.abs(Th).max():
            continue
        real, imag = [evolve(ki, part, time, T0, p_ground, p_top, hydrostatic, n)[:3] for part in (Th[:, i].real, Th[:, i].imag)]
        T, u, w = [a + 1j * b for a, b in zip(real, imag)]
        out[:, :, i] = np.stack([T, -1j * u * np.exp(-.5j * ki * length / nx), w]) * np.exp(-1j * ki * wind * time)
    return tuple(fit @ np.fft.irfft(f, nx, axis=1) for f in out)


def bubble(x, s, centre=8e4, width=5e3, size=.01):
    return size * np.sin(np.pi * s) / (1 + ((x - centre) / width)**2)


if __name__ == "__main__":
    print("smallest over largest omega^2 (not below round-off: no growth), and the fastest hydrostatic speed; without a lid",
          f"the Lamb wave has {np.sqrt(GAMMA * R * 250):.2f} m/s")
    for hydrostatic in (True, False):
        for wavelength in (2e5, 4e3):
            k = 2 * np.pi / wavelength
            *_, omega, least = evolve(k, np.ones(64), 0., 250., 1e5, 2.5e4, hydrostatic, 24)
            print(hydrostatic, wavelength, f"{least:.1e}", f"{omega.max() / k:.3f}" if hydrostatic else "")
    z = np.linspace(0, 1, 41) * R * 250 / G * np.log(4)
    for hydrostatic in (True, False):
        start = solve(bubble, 1.6e5, 0., z, 160, hydrostatic=hydrostatic)
        exact = bubble((np.arange(160) + .5) * 1e3, (z / z[-1])[:, None])
        print("start: T' reproduced to", f"{np.abs(start[0] - exact).max() / .01:.1e}")
        fine = solve(bubble, 1.6e5, 1200., z, 160, hydrostatic=hydrostatic, n=40)
        print("sizes of T', u, w at 1200 s", *(f"{np.abs(b).max():.4e}" for b in fine))
        for n in (12, 16, 24, 32):
            f = solve(bubble, 1.6e5, 1200., z, 160, hydrostatic=hydrostatic, n=n)
            print(hydrostatic, n, "change against n = 40:", *(f"{np.abs(a - b).max() / np.abs(b).max():.1e}" for a, b in zip(f, fine)))
