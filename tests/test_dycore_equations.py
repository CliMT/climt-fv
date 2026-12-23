"""The dycore's continuous equations, checked with sympy before any of them is discretised.

The system is written out in docs/superpowers/specs/2026-12-23-dycore-equation-set.md; section numbers below are its.
Every field is an arbitrary function of (longitude, latitude, eta, t), so an identity that simplifies to zero holds for
any flow. Nothing here imports climt_fv: these tests are about the equations, not about code.

Notation: m is mass per unit area of the reference sphere per unit eta (positive; eta increases downward), z height,
V(z) the volume below z per unit reference area, Phi(z) the geopotential, R(eta) the fixed radius profile of the
rejected alternative, etadot the coordinate velocity, C the rate at which condensation removes mass per unit mass of
air.
"""

import pytest

sp = pytest.importorskip("sympy")

lam, phi, eta, t = X = sp.symbols("lam phi eta t", real=True)
a, Om, g0 = sp.symbols("a Omega g0", positive=True)
u, v, w, z, m, p, etadot, C, PhiHat = [
    sp.Function(n)(*X) for n in ("u", "v", "w", "z", "m", "p", "etadot", "C", "PhiHat")]
c, s = sp.cos(phi), sp.sin(phi)
D = sp.diff
R_PROFILE = sp.Function("R")(eta)


def zero(expr):
    return sp.simplify(sp.expand(expr)) == 0


class Model:
    """The equations of §3 for one setting of the switches.

    ``radius``: "true" (r = a + z, the chosen system), "shallow" (r = a) or "profile" (the rejected alternative, §9).
    ``volume``: "true", or "profile" for the rejected variant whose cell volumes also use the profile.
    ``rdot``: what the metric and Coriolis terms use for Dr/Dt, "etadot" (R' etadot) or "w"."""

    def __init__(self, radius="true", volume="true", rdot="etadot", nonhydrostatic=True):
        self.radius, self.volume = radius, volume
        self.R = {"profile": R_PROFILE, "true": a + z, "shallow": a}[radius]
        deep = radius != "shallow"
        self.V = ((a + z)**3 - a**3) / (3 * a**2) if deep else z
        self.Vz = ((a + z) / a)**2 if deep else sp.Integer(1)
        self.g = g0 * a**2 / (a + z)**2 if deep else g0
        self.Phi = g0 * a * z / (a + z) if deep else g0 * z
        self.lamdot, self.phidot = u / (self.R * c), v / self.R
        if radius == "shallow":
            self.rdot = sp.Integer(0)
        elif radius == "true" or rdot == "w":
            self.rdot = w
        else:
            self.rdot = D(self.R, eta) * etadot
        self.Gamma = (u**2 + v**2) / self.R + 2 * Om * c * u if deep else sp.Integer(0)
        self.PhiHat = PhiHat if radius == "profile" else sp.Integer(0)
        self.nonhydrostatic = nonhydrostatic

    def gx(self, q):
        return D(q, lam) / (self.R * c)

    def gy(self, q):
        return D(q, phi) / self.R

    def adv(self, q):
        """(u . grad + etadot d/deta) q at constant t."""
        return self.lamdot * D(q, lam) + self.phidot * D(q, phi) + etadot * D(q, eta)

    def div(self, q):
        """Divergence of the flux of q with the flow, per unit eta and reference area."""
        return D(q * self.lamdot, lam) + D(c * q * self.phidot, phi) / c + D(q * etadot, eta)

    @property
    def alpha(self):
        """Specific volume, from the mass and the volume of a cell."""
        if self.volume == "profile":
            return -(self.R / a)**2 * D(z, eta) / m
        return -D(self.V, eta) / m

    def pressure_force(self, grad):
        """Horizontal pressure force per unit mass."""
        if self.volume == "profile":
            return -self.alpha * grad(p) - (self.R / a)**2 * D(p, eta) * grad(z) / m
        return -self.alpha * grad(p) - D(p, eta) * grad(self.V) / m

    def Du(self):
        return (u * v * s / (c * self.R) + 2 * Om * s * v - (2 * Om * c + u / self.R) * self.rdot
                + self.pressure_force(self.gx) - self.gx(self.PhiHat))

    def Dv(self):
        return (-u**2 * s / (c * self.R) - 2 * Om * s * u - v / self.R * self.rdot
                + self.pressure_force(self.gy) - self.gy(self.PhiHat))

    def vertical_force(self):
        """Dw/Dt, or the residual that is zero in the (quasi-)hydrostatic models."""
        gamma = self.Gamma if self.radius == "true" else 0
        return -self.g + self.Vz * D(p, eta) / m + gamma

    def zt(self):
        """dz/dt at constant eta, from Dz/Dt = w."""
        return w - self.adv(z)

    def mt(self):
        return -self.div(m) - m * C


# ------------------------------------------------------------------ White et al. (2005)


def at_constant_height(q):
    """Gradients (lam, phi, r) at constant height of a field given on eta surfaces."""
    qz = D(q, eta) / D(z, eta)
    return D(q, lam) - qz * D(z, lam), D(q, phi) - qz * D(z, phi), qz


def test_true_radius_is_the_deep_nonhydrostatic_model():
    """With r = a + z the momentum equations are White et al.'s (2.17)-(2.19)."""
    M, r = Model("true"), a + z
    pl, pp, pr = at_constant_height(p)
    al = M.alpha
    assert zero(M.Du() - (-u * w / r + u * v * s / (r * c) + 2 * Om * v * s - 2 * Om * w * c - al * pl / (r * c)))
    assert zero(M.Dv() - (-v * w / r - u**2 * s / (r * c) - 2 * Om * u * s - al * pp / r))
    assert zero(M.vertical_force() - (u**2 / r + v**2 / r + 2 * Om * u * c - M.g - al * pr))


@pytest.mark.parametrize("radius", ["true", "shallow"])
def test_continuity_in_the_mass_coordinate_is_exact(radius):
    """dm/dt + div(m u) + d(m etadot)/deta is (r/a)^2 |dz/deta| times White et al.'s (2.6), or (3.16) if shallow."""
    M = Model(radius)
    r = a + z if radius == "true" else a
    rho = 1 / M.alpha
    rl, rp, rr = at_constant_height(rho)
    rho_t = D(rho, t) - D(rho, eta) / D(z, eta) * D(z, t)
    # w is Dz/Dt; eliminate it by the kinematic relation.
    W = D(z, t) + M.adv(z)
    ul, vp = at_constant_height(u)[0], at_constant_height(c * v)[1]
    wr = at_constant_height(W)[2]
    div3 = ul / (r * c) + vp / (r * c) + wr + (2 * W / r if radius == "true" else 0)
    white = rho_t + u * rl / (r * c) + v * rp / r + W * rr + rho * div3
    ours = D(m, t) + M.div(m)
    assert zero(ours + M.Vz * D(z, eta) * white)


def test_true_radius_in_wood_and_staniforths_mass_coordinate():
    """The deep models are Wood & Staniforth's (2003) (4.4)-(4.6), (4.9), (4.11) and (4.13), with their Pi_eta = g0 m,
    G = g0 and no sink."""
    M, r = Model("true"), a + z
    Pi_eta, rho = g0 * m, 1 / M.alpha
    ratio = (r / a)**2 * D(p, eta) / Pi_eta
    assert zero(g0 * D(r**3, eta) / (3 * a**2) + Pi_eta / rho)                                    # (4.11), d/deta
    assert zero(D(M.zt(), etadot) + D(r, eta))                                                    # (4.13)
    assert zero(M.zt() - (w - u / (r * c) * D(r, lam) - v / r * D(r, phi) - etadot * D(r, eta)))  # (4.13)
    assert zero(g0 * M.mt().subs(C, 0) + (D(u / r * Pi_eta, lam) + D(v * c / r * Pi_eta, phi)) / c
                + D(etadot * Pi_eta, eta))                                                        # (4.9)
    assert zero(M.Du() - (u * v * s / (r * c) - u * w / r + 2 * Om * v * s - 2 * Om * w * c
                          - (D(p, lam) / rho + ratio * D(g0 * r, lam)) / (r * c)))                # (4.4)
    assert zero(M.Dv() - (-u**2 * s / (r * c) - v * w / r - 2 * Om * u * s
                          - (D(p, phi) / rho + ratio * D(g0 * r, phi)) / r))                      # (4.5)
    assert zero(M.vertical_force() - ((u**2 + v**2) / r + 2 * Om * u * c - M.g * (1 - g0 / M.g * ratio)))  # (4.6)


def test_carried_momentum_in_tort_et_als_curl_form():
    """In quasi-hydrostatic balance A and B obey Tort et al.'s (2015) (14) and (15). Off balance the two differ by the
    vertical force times the slope of the surface."""
    M, r = Model("true"), a + z
    A, B = r * c * (u + Om * r * c), r * v
    curl, K = D(B, lam) - D(A, phi), (u**2 + v**2) / 2
    force = [-M.alpha * D(p, x) - D(p, eta) / m * D(M.V, x) for x in (lam, phi)]                  # (2), (3)
    A_t = force[0] - M.adv(A)
    B_t = force[1] - s / c * (u**2 + 2 * Om * r * c * u) - M.adv(B)
    tort_A = -etadot * D(A, eta) + M.phidot * curl - D(M.Phi + K, lam) - M.alpha * D(p, lam)      # (14)
    tort_B = -etadot * D(B, eta) - M.lamdot * curl - D(M.Phi + K, phi) - M.alpha * D(p, phi)      # (15)
    assert zero(A_t - tort_A + M.vertical_force() * D(z, lam))
    assert zero(B_t - tort_B + M.vertical_force() * D(z, phi))


def test_shallow_is_the_shallow_model():
    """deep=False gives White et al.'s (3.8), (3.9) and (3.26); without Dw/Dt, (3.10)."""
    M = Model("shallow")
    pl, pp, pr = at_constant_height(p)
    al = M.alpha
    assert zero(M.Du() - (u * v * s / (a * c) + 2 * Om * v * s - al * pl / (a * c)))
    assert zero(M.Dv() - (-u**2 * s / (a * c) - 2 * Om * u * s - al * pp / a))
    assert zero(M.vertical_force() - (-g0 - al * pr))


def test_profile_differs_from_the_true_radius_only_in_the_centrifugal_term():
    """Where surfaces are flat and at rest at the profile's own heights, the profile system is White et al.'s, except
    that Gamma = (u^2 + v^2)/r + 2 Omega cos(phi) u acts through grad(PhiHat) instead of in the vertical equation."""
    P, T = Model("profile"), Model("true")
    Z = sp.Function("Z")(eta)

    def flat(expr):
        expr = expr.subs(R_PROFILE, a + Z).subs(z, Z).doit()
        return expr.subs(w, etadot * D(Z, eta)).doit()

    assert zero(flat(P.Du() + P.gx(PhiHat)) - flat(T.Du()))
    assert zero(flat(P.Dv() + P.gy(PhiHat)) - flat(T.Dv()))
    assert zero(flat(T.vertical_force() - P.vertical_force()) - flat(T.Gamma))


# ------------------------------------------------------------------ conservation


def angular_momentum_residual(M):
    """m D(axial angular momentum)/Dt minus the divergence of the pressure torque, less PhiHat dm/dlam."""
    # How fast the parcel's R really changes, whatever M.rdot assumes.
    rate = w if M.radius == "true" else D(M.R, eta) * etadot
    DA = M.R * c * M.Du() + (u + 2 * Om * M.R * c) * (rate * c - M.R * s * M.phidot)
    if M.volume == "true":
        torque = D(p * D(M.V, eta), lam) - D(p * D(M.V, lam), eta)
    else:
        S = (M.R / a)**2
        torque = D(S * p * D(z, eta), lam) - D(S * p * D(z, lam), eta)
    return m * DA - torque + D(m * M.PhiHat, lam) - M.PhiHat * D(m, lam)


@pytest.mark.parametrize("radius", ["true", "shallow", "profile"])
def test_angular_momentum_is_conserved(radius):
    """The torque is a divergence, plus PhiHat dm/dlam for the profile, whose column integral vanishes
    (test_hybrid_closure)."""
    assert zero(angular_momentum_residual(Model(radius)))


@pytest.mark.parametrize("radius", ["true", "shallow"])
def test_equations_for_the_carried_momentum(radius):
    """§3.3: A = r cos(phi)(u + Omega r cos(phi)) and B = r v obey equations without w or dz/dt: the pressure force, and
    for B the curvature and Coriolis term."""
    M = Model(radius)
    dA = M.R * c * M.Du() + (u + 2 * Om * M.R * c) * (M.rdot * c - M.R * s * M.phidot)
    dB = M.R * M.Dv() + v * M.rdot
    force = [-M.alpha * D(p, x) - D(p, eta) / m * D(M.V, x) for x in (lam, phi)]
    assert zero(dA - force[0])
    assert zero(dB + s / c * (u**2 + 2 * Om * M.R * c * u) - force[1])


def test_centrifugal_term_is_the_derivative_of_kinetic_energy():
    """§3.3: Gamma = -dK/dr at fixed A and B, so hydrostatic balance is d(energy)/dz = 0; d2K/dr2 is not negative."""
    A, B, r = sp.symbols("A B r", positive=True)
    K = ((A / (r * c) - Om * r * c)**2 + (B / r)**2) / 2
    Gamma = -D(K, r).subs({A: r * c * (u + Om * r * c), B: r * v})
    assert zero(Gamma - Model("true").Gamma.subs(z, r - a))
    assert zero(D(K, r, 2) - 3 * A**2 / (r**4 * c**2) - Om**2 * c**2 - 3 * B**2 / r**4)


def test_angular_momentum_needs_etadot_not_w():
    """Negative control: with w for Dr/Dt a torque -m r cos(phi)(2 Omega cos(phi) + u/r)(w - R' etadot) is left."""
    residual = angular_momentum_residual(Model("profile", rdot="w"))
    expected = -m * R_PROFILE * c * (2 * Om * c + u / R_PROFILE) * (w - D(R_PROFILE, eta) * etadot)
    assert not zero(residual)
    assert zero(residual - expected)


def test_profile_volumes_have_a_spurious_torque():
    """Negative control: with the profile in the cell volumes too, a torque p dz/dlam d(R^2/a^2)/deta is left over."""
    residual = angular_momentum_residual(Model("profile", volume="profile"))
    assert zero(residual - D((R_PROFILE / a)**2, eta) * p * D(z, lam))


@pytest.mark.parametrize("radius", ["true", "shallow", "profile"])
@pytest.mark.parametrize("nonhydrostatic", [True, False])
def test_energy_is_conserved_and_the_sink_carries_enthalpy(radius, nonhydrostatic):
    """d/dt of m(K + Phi + e) is a divergence, minus m C (K + Phi + h_c + PhiHat), minus PhiHat dm/dt, whose
    column integral vanishes (test_hybrid_closure). Without Dw/Dt, w^2/2 is absent from K."""
    M = Model(radius)
    e, h_c = sp.symbols("e h_c")
    Vt = M.Vz * M.zt()
    m_Dalpha = -(D(Vt, eta) + M.div(D(M.V, eta))) + m * M.alpha * C
    m_De = -p * m_Dalpha + m * C * (e + p * M.alpha - h_c)  # §5: first law with condensate leaving at h_c
    if nonhydrostatic:
        vertical = w * M.vertical_force() + M.g * w
    else:
        # Balance says g = Vz dp/deta / m, plus Gamma with the true radius.
        vertical = w * (M.Vz * D(p, eta) / m + (M.Gamma if radius == "true" else 0))
    m_DE = m * (u * M.Du() + v * M.Dv() + vertical) + m_De
    flux = M.div(p * D(M.V, eta)) + D(p * Vt, eta) - M.div(m * M.PhiHat)
    left = m_DE - flux + M.PhiHat * (M.mt() + m * C) - m * C * (e - h_c)
    left = left.subs(D(PhiHat, eta), D(R_PROFILE, eta) * M.Gamma)
    assert zero(left)


def test_hybrid_closure():
    """§9, the fixed profile: with m = A' p0 + B' pi_s, B(0) = 0, B(1) = 1, the choice
    PhiHat(eta) = c0 - int_eta^1 R' Gamma, c0 = int_0^1 B R' Gamma, makes int B' PhiHat vanish. Dropping c0 does not."""
    x, b, k0, k1, k2 = sp.symbols("x b k0 k1 k2")
    B = b * eta + (1 - b) * eta**2
    G = k0 + k1 * eta + k2 * eta**2  # R' Gamma, any quadratic
    c0 = sp.integrate(B * G, (eta, 0, 1))
    partial = -sp.integrate(G.subs(eta, x), (x, eta, 1))
    assert zero(sp.integrate(D(B, eta) * (c0 + partial), (eta, 0, 1)))
    assert not zero(sp.integrate(D(B, eta) * partial, (eta, 0, 1)))


@pytest.mark.parametrize("radius", ["true", "profile"])
def test_potential_vorticity_is_conserved(radius):
    """The momentum one-form P obeys (d/dt + Lie derivative) P = dB - alpha dp, so for uniform composition, where
    alpha dp = dh - T d(sigma), the Ertel potential vorticity dP ^ d(sigma) / m is conserved along the flow."""
    M = Model(radius)
    R = M.R
    vel = (M.lamdot, M.phidot, etadot)
    P = (R * c * (u + Om * R * c) + w * D(z, lam), R * v + w * D(z, phi), w * D(z, eta))
    B = (u**2 + v**2 + w**2) / 2 + Om * R * c * u - M.Phi - M.PhiHat
    tend = {D(u, t): M.Du() - M.adv(u), D(v, t): M.Dv() - M.adv(v), D(w, t): M.vertical_force() - M.adv(w)}
    zt = M.zt()
    for i, xi in enumerate((lam, phi, eta)):
        Pt = D(P[i], t).subs(D(z, xi, t), D(zt, xi)).subs(D(z, t, xi), D(zt, xi)).subs(tend).subs(D(z, t), zt)
        lie = Pt + sum(vel[j] * D(P[i], xj) + P[j] * D(vel[j], xi) for j, xj in enumerate((lam, phi, eta)))
        left = lie - D(B, xi) + M.alpha * D(p, xi)
        left = left.subs(D(PhiHat, eta), D(R, eta) * M.Gamma)
        assert zero(left), f"component {i}"


def test_atmosphere_at_rest():
    """An isothermal atmosphere at rest, p = ps exp(-Phi/RT), has no tendency on any coordinate surfaces. With the
    profile in the cell volumes, the pressure force that exerts no spurious torque, d(R^2 p/a^2)/deta / m, would
    accelerate it by -2RT/r where z is on the profile."""
    RT, ps = sp.symbols("RT p_s", positive=True)
    M = Model("true")
    pz = ps * sp.exp(-M.Phi / RT)
    mz = -pz / RT * D(M.V, eta)

    def rest(expr):
        return expr.subs({u: 0, v: 0, w: 0}).subs(m, mz).subs(p, pz).doit()

    assert zero(rest(M.vertical_force()))
    assert zero(rest(M.pressure_force(M.gx)))
    Z = sp.Function("Z")(eta)
    S = ((a + Z) / a)**2
    pZ, gZ = pz.subs(z, Z), M.g.subs(z, Z)
    # The conservative form with profile volumes: Dw/Dt = -g + d(S p)/deta / m.
    wrong = -gZ + D(S * pZ, eta) / (-pZ / RT * S * D(Z, eta))
    assert zero(wrong + 2 * RT / (a + Z))


# ------------------------------------------------------------------ thermodynamics and the sink (§4, §5)

T0, p0, cpd, cpv, Rd, Rv = sp.symbols("T0 p0 c_pd c_pv R_d R_v", positive=True)


def cp(q):
    return (1 - q) * cpd + q * cpv


def Rgas(q):
    return (1 - q) * Rd + q * Rv


def sigma(T, P, q):
    return cp(q) * sp.log(T / T0) - Rgas(q) * sp.log(P / p0)


def test_equation_of_state_is_explicit():
    """§4: c_v ln(p/p0) = sigma + c_p ln(R T0/(p0 alpha)) inverts sigma without iteration."""
    T, P, q = sp.symbols("T P q", positive=True)
    al = Rgas(q) * T / P
    lnp = (sigma(T, P, q) + cp(q) * sp.log(Rgas(q) * T0 / (p0 * al))) / (cp(q) - Rgas(q))
    assert sp.simplify(sp.expand_log(lnp - sp.log(P / p0), force=True)) == 0


def test_sigma_is_the_conjugate_of_temperature():
    """de = T d(sigma) - p d(alpha) at fixed composition, so sigma serves as the entropy in every energy argument."""
    T, P, q = sp.symbols("T P q", positive=True)
    e, al, sg = (cp(q) - Rgas(q)) * T, Rgas(q) * T / P, sigma(T, P, q)
    for x in (T, P):
        assert sp.simplify(D(e, x) - T * D(sg, x) + P * D(al, x)) == 0


def test_dry_limit_is_potential_temperature():
    T, P = sp.symbols("T P", positive=True)
    theta = T * (p0 / P)**(Rd / cpd)
    assert sp.simplify(sp.expand_log(sigma(T, P, 0) - cpd * sp.log(theta / T0), force=True)) == 0


def test_linearised_pressure():
    """§6: the acoustic step's p'' from departures of m, m sigma and V_eta at fixed composition."""
    q, M_, Th, Ve = sp.symbols("q m Theta W", positive=True)  # W = -dV/deta, so alpha = W/m
    dm, dTh, dW, eps = sp.symbols("dm dTheta dW epsilon")
    cv = cp(q) - Rgas(q)

    def P(mm, th, ww):
        return p0 * sp.exp((th / mm + cp(q) * sp.log(Rgas(q) * T0 * mm / (p0 * ww))) / cv)

    exact = D(P(M_ + eps * dm, Th + eps * dTh, Ve + eps * dW), eps).subs(eps, 0)
    ours = P(M_, Th, Ve) / cv * ((dTh - Th / M_ * dm) / M_ + cp(q) * dm / M_ - cp(q) * dW / Ve)
    assert sp.simplify(exact - ours) == 0


def _sink_parcel():
    """T, p, q of a parcel that loses condensate at the rate C, with latent heat L."""
    T, P, q = [sp.Function(n, positive=True)(t) for n in ("T", "P", "q")]
    C_, L = sp.symbols("C L", positive=True)
    return T, P, q, C_, L, -C_ * (1 - q)


def test_sink_heats_the_air_that_stays():
    """§5: with d(m sigma)/dt = m L C/T - m C sigma_v, sigma_v = c_pv ln(T/T0) - R_v ln(p/p0), the temperature
    obeys c_p dT/dt = L C + alpha dp/dt: removing the condensate itself changes no temperature."""
    T, P, q, C_, L, qt = _sink_parcel()
    sigma_v = cpv * sp.log(T / T0) - Rv * sp.log(P / p0)
    sg = sigma(T, P, q)
    dsigma = L * C_ / T - C_ * sigma_v + C_ * sg  # from the flux form with dm/dt = -m C
    Tt = sp.solve(sp.expand(D(sg, t)).subs(D(q, t), qt) - dsigma, D(T, t))[0]
    assert sp.simplify(cp(q) * Tt - L * C_ - Rgas(q) * T / P * D(P, t)) == 0


def test_sink_first_law():
    """§5: the same heating follows from d(m h)/dt - m alpha dp/dt = -m C h_c, with h_c = h_v - L."""
    T, P, q, C_, L, qt = _sink_parcel()
    h_d, h_v = cpd * T, cpv * T + sp.Symbol("h_v0")
    h = (1 - q) * h_d + q * h_v
    dT = (L * C_ + Rgas(q) * T / P * D(P, t)) / cp(q)
    dh = D(h, t).subs(D(q, t), qt).subs(D(T, t), dT)
    assert sp.simplify(dh - C_ * h - Rgas(q) * T / P * D(P, t) + C_ * (h_v - L)) == 0
