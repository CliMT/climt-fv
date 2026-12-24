"""Double-ramp sponges of book eq. (C.3): σ(d) = c·Σⱼ rateⱼ (xⱼ − d)/xⱼ for
d < xⱼ, d the distance from the sponged wall, c = √(g′H). They damp u and
h − H, not v."""

import dataclasses
import math

import numpy as np
import pytest

from climt_fv.shallow_water import SpongeSpec, SWParams, geometry, max_stable_dt, rest_state, tendency

BOOK = ((5.0e5, 1.0 / 8.62e4), (1.5e6, 1.0 / 7.5e5))


def _basin(side="east", **kw):
    # Δx = 50 km: faces fall on d = 0, 500 km, 1500 km exactly.
    base = dict(nx=60, ny=6, Lx=3.0e6, Ly=3.0e5, f0=0.0, beta=0.0, gprime=0.0254, H=278.6,
                r=0.0, A=0.0, wind="none", sponges=(SpongeSpec(side, BOOK),))
    base.update(kw)
    return SWParams(**base)


@pytest.mark.parametrize("side", ["west", "east"])
def test_sponge_profile(side):
    p = _basin(side)
    g = geometry(p)
    d = g.x_f if side == "west" else p.Lx - g.x_f
    su = g.sponge_u[0]

    def at(dist):
        return su[np.argmin(np.abs(d - dist))]

    assert at(0.0) == pytest.approx(1 / 8.62e4 + 1 / 7.5e5, rel=1e-14)
    assert at(5.0e5) == pytest.approx((1 / 7.5e5) * (1 - 500 / 1500), rel=1e-14)
    assert np.all(su[d >= 1.5e6] == 0.0)
    assert g.sponge_u.shape == (1, p.nx + 1) and g.sponge_h.shape == (1, p.nx)
    # h is measured at centres.
    dc = g.x_c if side == "west" else p.Lx - g.x_c
    want = sum(np.where(dc < xj, r * (xj - dc) / xj, 0.0) for xj, r in BOOK)
    np.testing.assert_allclose(g.sponge_h[0], want, rtol=1e-14)


def test_sponge_tendency():
    """u = v = 0 and uniform h − H: dh = −c·sponge_h·(h − H) exactly."""
    p = _basin()
    g = geometry(p)
    c = math.sqrt(p.gprime * p.H)
    s = rest_state(p)
    eta = 0.7
    s = s._replace(h=s.h + eta)
    tend = tendency(s, p)[0]
    want_h = np.broadcast_to(-c * g.sponge_h * ((p.H + eta) - p.H), tend.h.shape)
    np.testing.assert_allclose(tend.h, want_h, rtol=1e-15, atol=0)
    # u = 1 inside: du = −c·sponge_u (walls 0); v untouched.
    s2 = rest_state(p)
    u = np.where(g.wall_u[None, :], 0.0, 1.0) * np.ones_like(s2.u)
    tend2 = tendency(s2._replace(u=u), p)[0]
    want = np.where(g.wall_u[None, :], 0.0, -c * g.sponge_u * u)
    np.testing.assert_allclose(tend2.u, want, rtol=1e-14, atol=1e-30)
    np.testing.assert_array_equal(tend2.v, 0.0)


def test_sponge_rate_scales_with_phys():
    p = _basin()
    pb = dataclasses.replace(p, gprime=4 * p.gprime)  # c doubles
    s = rest_state(p)
    s = s._replace(h=s.h + 1.0)
    a = tendency(s, p)[0].h
    b = tendency(s, p, phys=pb.phys())[0].h
    mask = a != 0
    assert mask.any()
    np.testing.assert_allclose(b[mask] / a[mask], 2.0, rtol=1e-14)


def test_sponge_validation():
    with pytest.raises(ValueError, match="periodic_x"):
        _basin(periodic_x=True)
    with pytest.raises(ValueError, match="one sponge per side"):
        _basin(sponges=(SpongeSpec("east", BOOK), SpongeSpec("east", BOOK)))
    with pytest.raises(ValueError, match="side"):
        SpongeSpec("north", BOOK)
    with pytest.raises(ValueError, match="ramp"):
        SpongeSpec("west", ((0.0, 1.0),))


def test_max_stable_dt_sponge():
    """The sponge's wall rate, c(1/86.2 km + 1/750 km) ≈ 1.1e-3 s⁻¹ at
    c = 2.66 m/s, adds to r for u (and to γ_h for h)."""
    p = _basin(r=1.0e-6)
    c = math.sqrt(p.gprime * p.H)
    g = geometry(p)
    rate = max(p.r + c * g.sponge_u.max(), c * g.sponge_h.max())
    s = 1 / g.dx**2 + 1 / g.dy**2
    w = math.sqrt(4 * p.gprime * p.H * s)
    want = 0.9 * min(math.sqrt(3) / w, 2.51 / rate)
    assert max_stable_dt(p) == pytest.approx(want, rel=1e-15)
    # Without the sponge the limit is the gravity-wave one.
    q = dataclasses.replace(p, sponges=())
    assert max_stable_dt(q) == pytest.approx(0.9 * math.sqrt(3) / w, rel=1e-15)
