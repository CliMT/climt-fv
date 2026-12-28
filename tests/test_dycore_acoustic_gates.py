"""The benchmarks of the box with four acoustic sub-steps, at longer steps than the explicit gates.

The steps are about four times the explicit ones and are those of docs/acoustic_substeps.md, section 4, except for
the waves with 40 layers (see ``test_waves``). The bars on errors are those of the explicit gates
(tests/test_dycore_gates.py) and those on the unaccounted energy, the change of total energy less the integrated
energy that the sources state, are 1.25 x the losses measured there; most of that loss is from off-centring.
Where a run is compared with the explicit step's, that is run here at its own longest step. ``-s`` shows the scores.
"""

import functools
import time
from dataclasses import replace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = [pytest.mark.slow, pytest.mark.gate, pytest.mark.jax]
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.dycore.cases.slice import density_current, diffusion, hill, wave  # noqa: E402
from climt_fv.dycore.energy import total_energy  # noqa: E402
from climt_fv.dycore.model import run  # noqa: E402
from climt_fv.dycore.sources import raining_out  # noqa: E402
from tests.dycore_modes import PLANET, Modes, climts_layers  # noqa: E402
from tests.test_dycore_gates import (WAVE_BARS, _accounted, _advance, _assert_waves, _bubble_on,  # noqa: E402
                                     _condensation, _current_scores, _rest, _stating, _steps, _to_jax, _wave_errors)


def _split(case):
    """``case`` with four acoustic sub-steps."""
    config, *rest = case
    return (replace(config, n_acoustic=4), *rest)


def _energy_change(start, end, config, planet, column):
    """J/m2."""
    return float(total_energy(end, config, planet, column) - total_energy(start, config, planet, column))


def test_waves():
    """The step of 40 layers is half of what halving the cells alone would give, for accuracy, not stability: at 1.5 s
    the errors of T', u and w are .0101, .0175 and .0492, and T' falls by only 2.6 from 20 layers. Off-centring and the
    damping of sound are errors in time, and the scheme's error in space falls faster. At .75 s they are .0081, .0148
    and .0400, where the explicit step has .0072, .0134 and .0380, so u and w have bars of their own at 40 layers."""
    pytest.importorskip("scipy")
    errors = []
    for nz, dt in ((10, 6.), (20, 3.), (40, .75)):
        case = _split(wave(nz))
        config, planet, column, state = case
        end, _, _ = _advance(case, 1200., dt=dt)
        errors.append(_wave_errors(end, case, False))
        print(f"waves {nz} layers, step {dt} s: rms error T', u, w = "
              + ", ".join(f"{e:.5f}" for e in errors[-1])
              + f"; unaccounted {_energy_change(_to_jax(state), end, config, planet, column):.2e} J/m2")
    _assert_waves(errors, {**WAVE_BARS[False], 40: (.008875, .0155, .042)})


def test_rest_for_three_hours():
    case = _split(hill(10))
    config, planet, column, state = case
    three, first, last = _rest(case, dt=6.)
    print(f"rest, step 6 s: largest |u| {first:.3f} m/s after 1 h, {last:.3f} after 3 h; unaccounted "
          f"{_energy_change(_to_jax(state), three, config, planet, column):.2e} J/m2")
    assert first < .70 and last < .70
    assert last < 1.2 * first


def _timed_current(case, dt=None):
    """(end, unaccounted in J/m2, dt, seconds) of the density current with its diffusion after 900 s.

    The seconds are those of the steps alone: one step before them compiles.
    """
    config, planet, column, state = case
    dt, n = _steps(state, config, planet, 900., column, dt)
    start = _to_jax(state)
    advance = _stating(config, planet, column, diffusion(75.))
    advance(start, dt)[0].mass.block_until_ready()
    began = time.perf_counter()
    end, stated = _accounted(advance, start, 900., n)
    end.mass.block_until_ready()
    seconds = time.perf_counter() - began
    return end, _energy_change(start, end, config, planet, column) - float(stated), dt, seconds


@pytest.mark.parametrize("spacing, dt, position, loss", ((400., 2.4, 15239., 395.), (200., 1.2, 15282., 225.)))
def test_density_current(spacing, dt, position, loss):
    case = _split(density_current(spacing))
    config, planet, _, state = case
    end, unaccounted, dt, seconds = _timed_current(case, dt)
    got, lowest, asymmetry, mass = _current_scores(end, state, config, planet)
    print(f"density current {spacing:.0f} m, step {dt:.3g} s, {seconds:.1f} s of computing: front {got:.0f} m, "
          f"lowest theta' {lowest:.2f} K, asymmetry {asymmetry:.1e} K, mass {mass:.1e}, unaccounted "
          f"{unaccounted:.1f} J/m2")
    if spacing == 200.:
        _, its_unaccounted, its_dt, its_seconds = _timed_current(density_current(spacing))
        print(f"  explicit, step {its_dt:.3g} s, {its_seconds:.1f} s of computing: unaccounted "
              f"{its_unaccounted:.2f} J/m2")
    assert abs(got - position) < 20
    assert asymmetry < 1e-2         # K: rounding tips switches in colella_sekora; 2e-3 measured
    assert abs(mass) < 1e-13
    assert -loss < unaccounted < 0


def test_density_current_is_symmetric():
    """To rounding, with a limiter that does not jump."""
    config, planet, column, state = _split(density_current(400.))
    case = replace(config, limiter="monotone"), planet, column, state
    end, *_ = _timed_current(case, 2.4)
    assert _current_scores(end, state, config, planet)[2] < 1e-6


@functools.lru_cache(maxsize=None)
def _largest_w(lattice, n_acoustic=None, dt=None):
    """(largest w in m/s, step in s) of the warm bubble after 300 s; run once."""
    config, *rest = _bubble_on(lattice)
    end, dt, _ = _advance((replace(config, n_acoustic=n_acoustic), *rest), 300., dt=dt)
    return float(end.w.max()), dt


def test_warm_bubble():
    (split, dt), (explicit, its_dt) = _largest_w(None, 4, 1.5), _largest_w(None)
    print(f"warm bubble: largest w {split:.4f} m/s at {dt:.3g} s, explicit {explicit:.4f} at {its_dt:.3g} s, "
          f"difference {100 * (split / explicit - 1):+.3f} %")
    assert abs(split / explicit - 1) < .005


def test_rain():
    unaccounted, budgets, split = _condensation(raining_out, 4, 1.5)
    _, _, explicit = _condensation(raining_out)
    print(f"rain: largest w {split:.4f} m/s at 1.5 s, explicit {explicit:.4f}, difference "
          f"{100 * (split / explicit - 1):+.3f} %; unaccounted {unaccounted[0]:.1f} J/m2 at 1.5 s, "
          f"{unaccounted[1]:.1f} at half; largest budget error "
          f"{max(abs(error) / column_mass for error, column_mass in budgets):.1e} of the column's mass")
    assert abs(split / explicit - 1) < .005
    for error, column_mass in budgets:
        assert abs(error) < 1e-12 * column_mass
    assert -51. < unaccounted[0] < 0
    assert abs(unaccounted[0]) > 1.5 * abs(unaccounted[1])


def test_hexagons_and_squares_agree():
    largest = {}
    for lattice in ("squares", "hexagons"):
        (split, dt), (explicit, its_dt) = _largest_w(lattice, 4), _largest_w(lattice)
        largest[lattice] = split
        print(f"{lattice}: largest w {split:.4f} m/s at {dt:.3g} s, explicit {explicit:.4f} at {its_dt:.3g} s, "
              f"difference {100 * (split / explicit - 1):+.3f} %")
        assert abs(split / explicit - 1) < .01
    difference = largest["hexagons"] / largest["squares"] - 1
    print(f"hexagons against squares {100 * difference:+.2f} %")
    assert abs(difference) < .05


def test_climts_layers_quieten():
    """Noise of 1 m/s in a wind of 20 m/s on climt's 28 layers, cells of 10 km, for a day."""
    modes = Modes(climts_layers(), 1e4, wind=20., columns=16)
    config, column, state = replace(modes.config, n_acoustic=4), modes.column, modes.state
    noise = np.random.default_rng(0).standard_normal(config.shape)
    state = _to_jax(state._replace(wind=(state.wind[0] + noise,)))
    end = run(state, config, PLANET, column, 60., 1440).state
    first, last = (float(jnp.abs(s.wind[0] - s.wind[0].mean()).max()) for s in (state, end))
    print(f"climt's layers, step 60 s: largest |u - mean| {first:.3f} m/s at the start, {last:.3f} after a day; "
          f"largest |w| {float(jnp.abs(end.w).max()):.3f} m/s; unaccounted "
          f"{_energy_change(state, end, config, PLANET, column):.2e} J/m2")
    assert last < first
