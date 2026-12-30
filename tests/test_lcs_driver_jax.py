"""climt_fv.lcs.driver under JAX: float64 enforced, one compilation per
distinct steps-per-frame, and parity with the NumPy path."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = pytest.mark.jax
jax.config.update("jax_enable_x64", True)

from climt_fv.driver import _jax_chunk  # noqa: E402
from climt_fv.lcs import MODE1, Domain, Mode  # noqa: E402
from climt_fv.lcs.driver import run_modes  # noqa: E402
from tests.helpers import compiled_chunks  # noqa: E402

DAY = 86400.0
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_x64_disabled_raises():
    """Review Focus 1: a Colab runtime restarted without the x64 cell."""
    code = textwrap.dedent("""
        import jax
        jax.config.update("jax_enable_x64", False)
        from climt_fv import JaxPrecisionError
        from climt_fv.lcs import MODE1, Domain
        from climt_fv.lcs.driver import run_modes
        d = Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta")
        try:
            run_modes(d, [MODE1], frame_interval=86400.0, n_frames=1, backend="jax")
        except JaxPrecisionError as err:
            print("RAISED", err)
    """)
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=REPO_ROOT, env=env, check=True).stdout
    assert "RAISED" in out and "jax_enable_x64" in out


def test_compiles_once_per_distinct_k():
    """Three modes with two distinct steps per frame compile at most twice."""
    # A grid no other test uses, so these runs compile here.
    d = Domain(0.0, 9.0, -4.5, 4.0, 0.5, "beta")
    modes = [MODE1, Mode(2.6, 300.0), Mode(1.0, 500.0)]
    before = compiled_chunks()
    res = run_modes(d, modes, frame_interval=DAY, n_frames=2, backend="jax")
    ks = res.steps_per_frame
    assert len(set(ks)) == 2 and ks[0] == ks[1]
    assert _jax_chunk()._cache_size() - before <= 2


def test_jax_matches_numpy():
    """The whole state in float64 (``book_frame`` rounds to float32): bar 1e-12 of each field's maximum."""
    d = Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta", open_east=True)
    w = d.wind("x", lon_m=5.0, dlon=6.0, lat_m=0.0, dlat=6.0)
    kw = dict(winds=(w,), frame_interval=DAY, n_frames=2)
    a, b = (run_modes(d, [MODE1], backend=backend, snapshot=lambda s: s, **kw).frames[0]
            for backend in ("jax", "numpy"))
    for name, scale in (("u", None), ("v", None), ("h", MODE1.H)):
        got, want = getattr(a, name), getattr(b, name)
        assert isinstance(got, np.ndarray) and got.dtype == np.float64
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * (scale or np.abs(want).max()))
    assert np.abs(b.u).max() > 0


def test_book_frame_is_the_same_from_both():
    """In float32, so to 1e-6."""
    d = Domain(0.0, 10.0, -5.0, 5.0, 0.5, "beta", open_east=True)
    w = d.wind("x", lon_m=5.0, dlon=6.0, lat_m=0.0, dlat=6.0)
    a, b = (run_modes(d, [MODE1], backend=backend, winds=(w,), frame_interval=DAY, n_frames=1).frames[0]
            for backend in ("jax", "numpy"))
    for key in ("p", "d", "u", "v"):
        assert isinstance(a[key], np.ndarray)
        np.testing.assert_allclose(a[key], b[key], rtol=1e-6, atol=1e-6 * np.abs(b[key]).max())
