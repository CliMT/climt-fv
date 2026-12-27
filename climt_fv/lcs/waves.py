"""Equatorial wave theory and the Ch. 7–8 initial states of the LCS model.

Free waves of one vertical mode (McCreary & Shetye, Ch. 8) on the
equatorial β-plane obey u_t − βy v = −p_x, v_t + βy u = −p_y and
p_t + c²(u_x + v_y) = 0. With v = Vψⱼ(y/R₀)e^{i(kx − ωt)}, R₀ = (c/β)^{1/2},
the dispersion relation is (8.13a), ω²/c² − k² − βk/ω = (2j + 1)β/c, i.e.
the cubic ω³/c² − (k² + (2j + 1)β/c)ω − βk = 0.

Book checks (recorded for the plan):

- (15.3b): kⱼ⁽¹⁾, kⱼ⁽²⁾ are the two roots of (15.3a) (= 8.13a), "with
  westward and eastward group velocity" respectively. For Rossby waves k⁽¹⁾ is the
  root with the smaller |k| (the long wave), so "long" = smaller |k| = k⁽¹⁾
  agrees with the book (the test checks c_g < 0 for "long" at P = 45 d).
- (8.24): Yanai k = ω/c − β/ω; agrees.
- Amplitudes. The brief wrote (β/ω)cV/g, which is not dimensionless × m;
  the book's (8.12b) scales u and p/c by σ₀/ω, σ₀ = (βc)^{1/2} (text after
  Fig. 8.2: "multiplying the Φ structures by σ₀/σ"), and the Video 8.1a
  caption reads p₀/g = (σ₀/σ)cV₁/g = 10 cm. We follow the book: Rossby
  V = g·d0·ω/(σ₀c). For the Yanai wave (8.25) gives u₀ = i(ω/σ₀)Vψ₁/√2,
  p₀ = cu₀ (derived here from the x-momentum and continuity equations); so
  p₀/g = (ω/σ₀)cV/(√2 g) = d0, V = √2 g d0 σ₀/(ωc). The Video 8.2a caption
  reads p₀/g = (σ₀/σ)cV₀/(√2 g), which is inconsistent with (8.25); the two
  differ in V by (σ₀/ω)² ≈ 2.6 at P = 15 d. Ruling: follow (8.25) (to be
  confirmed by Joy). The text's factor 0.64 at P = 15 d is not settled by
  this: ω/σ₀ = 0.62, while the peak of ψ₁, √2·π^{−1/4}e^{−1/2} = 0.644,
  matches it more closely.
- d0 is the coefficient p₀/g, not the peak sea level of a packet. The
  meridional structures peak below 1, so (measured at 0.25°, mode 1, no
  envelope) the peak sea level is 0.21·d0 for the j = 1 Rossby packet at
  P = 45 d and 0.64·d0 = max ψ₁·d0 for the Yanai packet (any P). The
  dynamics are linear, so this sets only the amplitude, not the solution's
  shape. ``cosine_bump`` and the Kelvin states do peak at d0.

Initial states return an ``SWState`` (h = H + pH/c²) at C-grid positions in
the extended domain. The velocity through a closed wall is 0, whatever the wave
of the unbounded plane has there.
"""

import math

import numpy as np

from climt_fv.lcs.domain import BETA_EQ, G, RE, Domain, Mode, h_from_p
from climt_fv.shallow_water import SWState, geometry

__all__ = ["coastal_kelvin", "cosine_bump", "equatorial_kelvin", "free_wave_fields", "group_velocity",
           "hermite_function", "k_of_omega", "omega_of_k", "rossby_packet", "yanai_k", "yanai_packet"]

_DAY = 86400.0
_M_PER_DEG = RE * math.pi / 180.0


# ------------------------------------------------------------------ theory


def hermite_function(j, eta):
    """ψⱼ(η) = Hⱼ(η)e^{−η²/2}/(2ʲ j! √π)^{1/2}, by the three-term recursion
    ψⱼ₊₁ = (2/(j+1))^{1/2} η ψⱼ − (j/(j+1))^{1/2} ψⱼ₋₁."""
    eta = np.asarray(eta, dtype=np.float64)
    prev = np.zeros_like(eta)
    cur = math.pi ** -0.25 * np.exp(-0.5 * eta**2)
    for n in range(j):
        prev, cur = cur, math.sqrt(2.0 / (n + 1)) * eta * cur - math.sqrt(n / (n + 1)) * prev
    return cur


def _hermite_prime(j, eta):
    """dψⱼ/dη = (j/2)^{1/2}ψⱼ₋₁ − ((j+1)/2)^{1/2}ψⱼ₊₁."""
    out = -math.sqrt((j + 1) / 2.0) * hermite_function(j + 1, eta)
    if j > 0:
        out = out + math.sqrt(j / 2.0) * hermite_function(j - 1, eta)
    return out


def _need_j(j):
    """At j = 0 (8.13a) is (ω + ck)(ω²/c² − kω/c − β/c) = 0, and its first root is no wave: it grows with |y|."""
    if j < 1:
        raise ValueError(f"needs j ≥ 1, got {j}; the wave of j = 0 is the Yanai wave: yanai_k, yanai_packet")


def omega_of_k(k, j, c, beta, branch):
    """ω(k) of the jth meridional mode: a real root of
    ω³/c² − (k² + (2j+1)β/c)ω − βk = 0 (8.13a), via ``numpy.roots``.

    The three roots at fixed k are the gravity root with ω > 0, the Rossby
    root and the gravity root with ω < 0 (the same wave as ω > 0 at −k). With
    the convention ω > 0: "rossby" is the middle root (positive for k < 0);
    "gravity_east" and "gravity_west" both return the largest root, the
    ω > 0 gravity wave, and require k ≥ 0 and k ≤ 0 respectively; "rossby"
    requires k ≤ 0. j ≥ 1: for the Yanai wave see ``yanai_k``."""
    _need_j(j)
    roots = np.sort(np.roots([1.0 / c**2, 0.0, -(k**2 + (2 * j + 1) * beta / c), -beta * k]).real)
    if branch == "rossby":
        if k > 0:
            raise ValueError(f"rossby needs k ≤ 0 (its phase moves westward), got {k:g}")
        return float(roots[1])
    if branch in ("gravity_east", "gravity_west"):
        if (branch == "gravity_east" and k < 0) or (branch == "gravity_west" and k > 0):
            raise ValueError(f"{branch} needs k {'≥' if branch == 'gravity_east' else '≤'} 0, got {k:g}")
        return float(roots[2])
    raise ValueError(f"branch must be 'rossby', 'gravity_east' or 'gravity_west', got {branch!r}")


def k_of_omega(omega, j, c, beta, branch):
    """k(ω) = [−β/ω ± (β²/ω² + 4(ω²/c² − (2j+1)β/c))^{1/2}]/2 (15.3b);
    ``branch`` "long" is the root with the smaller |k| (k⁽¹⁾ for Rossby
    waves, westward group velocity), "short" the other. ValueError when the
    wave is evanescent at this ω, and for j = 0 (``yanai_k`` is for that)."""
    _need_j(j)
    disc = beta**2 / omega**2 + 4.0 * (omega**2 / c**2 - (2 * j + 1) * beta / c)
    if disc < 0:
        raise ValueError(f"no trigonometric j={j} wave at ω={omega:g} s⁻¹ (evanescent)")
    r = math.sqrt(disc)
    ks = sorted(((-beta / omega + r) / 2.0, (-beta / omega - r) / 2.0), key=abs)
    if branch == "long":
        return ks[0]
    if branch == "short":
        return ks[1]
    raise ValueError(f"branch must be 'long' or 'short', got {branch!r}")


def yanai_k(omega, c, beta):
    """Yanai (mixed Rossby-gravity) wavenumber k = ω/c − β/ω (8.24)."""
    return omega / c - beta / omega


def group_velocity(omega, k, j, c, beta):
    """c_g = (2k + β/ω)/(2ω/c² + βk/ω²), from implicit differentiation of
    (8.13a). For j = 0, the Yanai wave with k = ``yanai_k``, it is cω²/(ω² + βc):
    the same, but not 0/0 at ω² = βc/2, where k = −ω/c."""
    if j == 0:
        return c * omega**2 / (omega**2 + beta * c)
    return (2.0 * k + beta / omega) / (2.0 * omega / c**2 + beta * k / omega**2)


def free_wave_fields(xp, y, t, V, k, omega, j, c, beta):
    """Real (u, v, p) of the free wave v = Vψⱼ(y/R₀)e^{i(kx′ − ωt)} at x′ = ``xp``
    and y (m from the equator), with û = (−iωβy v̂/c² + ik v̂′)/D and
    p̂ = (iω v̂′ − ikβy v̂)/D, D = k² − ω²/c² (x-momentum and continuity).
    For j = 0, the Yanai wave with k = ``yanai_k``, that is û = i(ω/c)y v̂ and
    p̂ = cû (8.25), also at ω² = βc/2, where D = 0."""
    R0 = math.sqrt(c / beta)
    eta = y / R0
    vh = V * hermite_function(j, eta)
    if j == 0:
        uh = 1j * omega / c * y * vh
        ph = c * uh
    else:
        vph = V * _hermite_prime(j, eta) / R0
        D = k**2 - omega**2 / c**2
        uh = (-1j * omega * beta * y * vh / c**2 + 1j * k * vph) / D
        ph = (1j * omega * vph - 1j * k * beta * y * vh) / D
    e = np.exp(1j * (k * xp - omega * t))
    return (uh * e).real, (vh * e).real, (ph * e).real


# ------------------------------------------------------------------ helpers


def _need_equatorial(domain, what):
    if domain.coriolis != "equatorial":
        raise ValueError(f"{what} uses β = BETA_EQ and needs domain.coriolis == 'equatorial', "
                         f"got {domain.coriolis!r}")


def _grid(domain, mode):
    p = domain.params(mode)
    return p, geometry(p)


def _x_rel(domain, p, x, lon_m):
    """x − x_m, wrapped into [−L/2, L/2) on a cyclic domain."""
    d = x - domain.x_of(lon_m)
    if domain.periodic_x:
        d = (d + 0.5 * p.Lx) % p.Lx - 0.5 * p.Lx
    return d


def _cos_window(d, width):
    return np.where(np.abs(d) < width / 2, np.cos(np.pi * d / width), 0.0)


def _state(mode, g, u, v, pc):
    """The state, with no flow through the closed walls of ``g``. The free waves are those of an unbounded plane; what
    they carry through a wall the model would neither change nor stop."""
    u = np.where(g.wall_u[None, :], 0.0, np.asarray(u, dtype=np.float64))
    v = np.where(g.wall_v[:, None], 0.0, np.asarray(v, dtype=np.float64))
    return SWState(u, v, h_from_p(pc, mode))


# ------------------------------------------------------------------ Ch. 7


def cosine_bump(domain: Domain, mode: Mode, lon_m, lat_m, R_deg, d0=0.10):
    """p = g·d0·(1 + cos πr/R)/2 for r < R (r in degrees from (lon_m, lat_m)),
    u = v = 0 (7.1, 7.2b)."""
    p, g = _grid(domain, mode)
    dxd = _x_rel(domain, p, g.x_c, lon_m)[None, :] / _M_PER_DEG
    dyd = (g.y_c - domain.y_of(lat_m))[:, None] / _M_PER_DEG
    r = np.hypot(dxd, dyd)
    pc = np.where(r < R_deg, G * d0 * 0.5 * (1.0 + np.cos(np.pi * r / R_deg)), 0.0)
    return _state(mode, g, np.zeros((p.ny, g.x_f.size)), np.zeros((g.y_f.size, p.nx)), pc)


def coastal_kelvin(domain: Domain, mode: Mode, lon_m, dlon, d0=0.10, with_u=True):
    """Kelvin wave on the southern wall (7.4a): p = g·d0·X(x)e^{−(y − y_wall)/R},
    u = p/c, R = c/|f| at the wall, X = cos(π(x − x_m)/Δx) for |x − x_m| < Δx/2."""
    p, g = _grid(domain, mode)
    f_wall = p.f0 + p.beta * (0.0 - p.y0)
    if not f_wall > 0:
        raise ValueError("a southern-wall Kelvin wave needs f > 0 at the wall (Northern Hemisphere)")
    R = mode.c / f_wall
    dx = dlon * _M_PER_DEG

    def field(x, y):
        return G * d0 * _cos_window(_x_rel(domain, p, x, lon_m), dx)[None, :] * np.exp(-y / R)[:, None]

    pc = field(g.x_c, g.y_c)
    u = field(g.x_f, g.y_c) / mode.c if with_u else np.zeros((p.ny, g.x_f.size))
    return _state(mode, g, u, np.zeros((g.y_f.size, p.nx)), pc)


# ------------------------------------------------------------------ Ch. 8


def equatorial_kelvin(domain: Domain, mode: Mode, lon_m, dlon, d0=0.102, with_u=True):
    """Equatorial Kelvin wave (8.3a): p = g·d0·X(x)e^{−η²/2}, η = y/R₀,
    R₀ = (c/β)^{1/2}, u = p/c, X the compact cosine of ``coastal_kelvin``."""
    _need_equatorial(domain, "equatorial_kelvin")
    p, g = _grid(domain, mode)
    R0 = math.sqrt(mode.c / BETA_EQ)
    dx = dlon * _M_PER_DEG
    ye = g.y_c - p.y0

    def field(x):
        return G * d0 * _cos_window(_x_rel(domain, p, x, lon_m), dx)[None, :] * np.exp(-0.5 * (ye / R0) ** 2)[:, None]

    pc = field(g.x_c)
    u = field(g.x_f) / mode.c if with_u else np.zeros((p.ny, g.x_f.size))
    return _state(mode, g, u, np.zeros((g.y_f.size, p.nx)), pc)


def _packet(domain, mode, lon_m, dlon, V, k, omega, j, t, envelope):
    p, g = _grid(domain, mode)
    c, beta = mode.c, BETA_EQ
    dx = dlon * _M_PER_DEG

    def at(x, y):
        xr = _x_rel(domain, p, x, lon_m)[None, :]
        fields = free_wave_fields(xr, (y - p.y0)[:, None], t, V, k, omega, j, c, beta)
        if envelope:
            X = _cos_window(xr, dx)
            fields = tuple(f * X for f in fields)
        return fields

    u = at(g.x_f, g.y_c)[0]
    v = at(g.x_c, g.y_f)[1]
    pc = at(g.x_c, g.y_c)[2]
    return _state(mode, g, u, v, pc)


def rossby_packet(domain: Domain, mode: Mode, period_days=45.0, lon_m=90.0, dlon=100.0, j=1,
                  branch="long", d0=0.10, t=0.0, envelope=True):
    """Equatorial Rossby packet of Video 8.1a: the real parts of (8.12) with
    ω = 2π/P, k = k⁽¹⁾ ("long") or k⁽²⁾ ("short") from (15.3b), amplitude
    p₀/g = (σ₀/ω)cV/g = d0 (σ₀ = (βc)^{1/2}; see the module docstring), times
    the envelope cos(π(x − x_m)/Δx) for |x − x_m| < Δx/2 if ``envelope``.
    d0 is a coefficient: the peak sea level is 0.21·d0 at P = 45 d, j = 1."""
    _need_equatorial(domain, "rossby_packet")
    omega = 2.0 * math.pi / (period_days * _DAY)
    k = k_of_omega(omega, j, mode.c, BETA_EQ, branch)
    sigma0 = math.sqrt(BETA_EQ * mode.c)
    V = G * d0 * omega / (sigma0 * mode.c)
    return _packet(domain, mode, lon_m, dlon, V, k, omega, j, t, envelope)


def yanai_packet(domain: Domain, mode: Mode, period_days=15.0, lon_m=30.0, dlon=60.0, d0=0.10, t=0.0,
                 envelope=True):
    """Yanai packet of Video 8.2a: (8.25) with k from (8.24) and
    p₀/g = (ω/σ₀)cV/(√2 g) = d0 (see the module docstring), times the
    envelope if ``envelope``. d0 is a coefficient: the peak sea level is
    max ψ₁·d0 = 0.644·d0."""
    _need_equatorial(domain, "yanai_packet")
    omega = 2.0 * math.pi / (period_days * _DAY)
    k = yanai_k(omega, mode.c, BETA_EQ)
    sigma0 = math.sqrt(BETA_EQ * mode.c)
    V = math.sqrt(2.0) * G * d0 * sigma0 / (omega * mode.c)
    return _packet(domain, mode, lon_m, dlon, V, k, omega, 0, t, envelope)
