"""Gate 2 and the sponge under JAX: parity with the NumPy run, t traced."""

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.shallow_water import (  # noqa: E402
    SpongeSpec,
    SWParams,
    SWState,
    WindSpec,
    max_stable_dt,
    rest_state,
    run,
)
from tests.helpers import assert_tree_allclose  # noqa: E402

OMEGA = 7.292e-5
F30 = 2.0 * OMEGA * math.sin(math.radians(30.0))


def _to_jax(s):
    return SWState(*(jnp.asarray(x) for x in s))


@pytest.mark.parametrize("time,period", [("step", None), ("sin", 2 * 86400.0)])
def test_ekman_inertial_jax(time, period):
    """The gate-2 run under JAX (t traced in the scan) matches the
    NumPy run to 1e-12 of U_E (measured 6e-15); the step case also meets the
    NumPy test's bars against the analytic solution (u: n·(fΔt)⁴/24 ± 5%,
    RK3's amplitude damping; v: 3e-6 of U_E)."""
    p = SWParams(nx=8, ny=6, Lx=1.6e4, Ly=1.2e4, periodic_x=True, periodic_y=True,
                 f0=F30, beta=0.0, H=278.6, r=0.0, A=0.0, wind="none",
                 winds=(WindSpec("y", 0.15, time=time, period=period),))
    dt = max_stable_dt(p)
    n = int(round(3 * 2 * math.pi / p.f0 / dt))
    got = run(_to_jax(rest_state(p)), p, dt, n)
    ref = run(rest_state(p), p, dt, n)
    scale = 0.15 / (p.rho0 * p.H * p.f0)  # U_E; v ≈ 0 at ft = 6π, so compare to it
    for a, b in zip(got.state[:3], ref.state[:3]):
        assert np.max(np.abs(np.asarray(a) - b)) <= 1e-12 * max(scale, np.max(np.abs(b)))
    if time == "step":
        f, UE = p.f0, 0.15 / (p.rho0 * p.H * p.f0)
        t = n * dt
        err_u = np.max(np.abs(np.asarray(got.state.u) - UE * (1 - np.cos(f * t)))) / UE
        assert err_u == pytest.approx(n * (f * dt) ** 4 / 24, rel=0.05)
        assert np.max(np.abs(np.asarray(got.state.v) - UE * np.sin(f * t))) / UE < 3e-6


def test_sponge_parity_jax():
    """A sponged, wind-driven basin: JAX matches NumPy with phys traced, to
    1e-12 relative plus 1e-12·max|field| absolute (measured max difference
    2.9e-15 m/s on max|u| = 1.1e-2 m/s, i.e. 3e-13 of the field)."""
    p = SWParams(nx=24, ny=10, Lx=2.4e6, Ly=1.0e6, f0=0.0, beta=2.29e-11, y0=5.0e5,
                 gprime=0.0254, H=278.6, r=0.0, A=1.0e3, wind="none",
                 winds=(WindSpec("x", 0.05, x_m=1.2e6, dx=1.0e6),),
                 sponges=(SpongeSpec("east", ((5.0e5, 1 / 8.62e4), (1.5e6, 1 / 7.5e5))),))
    dt = max_stable_dt(p)
    got = run(_to_jax(rest_state(p)), p, dt, 60, check_every=20)
    ref = run(rest_state(p), p, dt, 60, check_every=20)
    assert_tree_allclose(got.state, ref.state, rtol=1e-12, atol_scale=1e-12)
    assert np.max(np.abs(ref.state.u)) > 0
