"""The split step, with sub-steps for sound, should let no disturbance grow to speak of, at rest or in a uniform wind.

The largest amplification by one whole step of any Fourier mode that varies along the box (tests/dycore_modes.py), in
e-foldings per hour, for dry air of 288 K over flat ground in 12 cells: upwind3, 4 sub-steps, a step of 6 s per km of
cell width. The horizontally uniform mode is not among them; the runs from noise in tests/test_dycore_acoustic_jax.py
contain it. Between extremely uneven layers a mode still grows in cells of 250 m: a known limitation, held by an
expected failure."""

import numpy as np
import pytest

from tests.dycore_modes import Modes, climts_layers


def split(p, layer, n):
    """The interfaces ``p`` with the layer number ``layer``, from the top, cut into ``n`` of equal mass."""
    inside = p[layer] + (p[layer + 1] - p[layer]) * np.arange(1, n) / n
    return np.concatenate([p[:layer + 1], inside, p[layer + 1:]])


EQUAL = np.linspace(1e3, 1e5, 11)       # 10 layers of equal mass under a lid at 10 hPa
GRIDS = {"equal": EQUAL, "top": split(EQUAL, 0, 4), "ground": split(EQUAL, 9, 4), "climt": climts_layers()}
winds = pytest.mark.parametrize("wind", (0., 20., 60.))


def growth(p, spacing, wind=0., off_centring=.1):
    """E-foldings per hour of the mode that grows most on the interfaces ``p`` (Pa) in cells of ``spacing`` m."""
    rate, cells, frequency = Modes(p, spacing, wind, off_centring=off_centring).growth(6. * spacing / 1e3, 4)
    print(f"{p.size - 1} layers, {spacing / 1e3:g} km, {wind:g} m/s, off-centring {off_centring:g}: "
          f"{rate:.2e} per hour (wave of {cells:.1f} cells, {frequency:.1e} rad/s)")
    return rate


@pytest.mark.parametrize("grid", ("equal", "top", "ground"))
@winds
def test_no_mode_grows(grid, wind):
    assert growth(GRIDS[grid], 1e3, wind) < 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("spacing", (1e3, 1e4, 1e5))
@winds
def test_no_mode_grows_in_climts_layers(spacing, wind):
    assert growth(GRIDS["climt"], spacing, wind) < 1e-4


@pytest.mark.slow
def test_without_off_centring_sound_grows_in_wind():
    """Negative control: a centred vertical solve damps nothing of what the stages of the advection amplify."""
    assert growth(GRIDS["climt"], 1e3, 60., off_centring=0.) > 1.


@pytest.mark.jax
@pytest.mark.parametrize("spacing", (1e3, pytest.param(250., marks=pytest.mark.xfail(
    strict=True, raises=AssertionError, reason="known limitation: extremely uneven layers"))))
def test_no_mode_grows_in_extremely_uneven_layers(spacing):
    """At rest. The damping of sound cures cells of 1 km, where a mode grew by 0.10 per hour, but not of 250 m."""
    pytest.importorskip("jax")          # the module that holds the layers needs it
    from tests.test_dycore_stability import EXTREME
    assert growth(100. * np.array(EXTREME), spacing) < 1e-4
