"""Published cases of shallow water on the sphere, as in section 6 of
docs/superpowers/specs/2026-12-25-shallow-water-sphere-design.md. Bars marked "measured" come from runs of the
prototype (evidence/2026-12-25-shallow-water-sphere/results) and guard against getting worse; the others follow from
the equations. ``-rP`` prints the numbers of docs/shallow_water_sphere.md."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = [pytest.mark.jax, pytest.mark.slow, pytest.mark.gate]
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv.shallow_water import cases  # noqa: E402
from climt_fv.shallow_water.sphere import (  # noqa: E402
    SphereState, energy, from_winds, max_stable_dt, run, total_angular_momentum, vorticity, winds)
from tests.sphere_helpers import hot_jupiter  # noqa: E402


def _run(case, days):
    """The state after ``days`` as NumPy arrays; prints the changes of energy and of the winds' angular momentum."""
    model = case.config, case.planet
    # The winds of these cases grow by less than a fifth over the run.
    dt = max_stable_dt(case.state, *model, safety=.7)
    steps = int(np.ceil(days * cases.DAY / dt))
    end = run(jax.tree.map(jnp.asarray, case.state), *model, days * cases.DAY / steps, steps,
              ground=case.ground).state
    end = jax.tree.map(np.asarray, end)
    (kinetic, potential), after = energy(case.state, *model, case.ground), energy(end, *model, case.ground)
    before, turning = (sum(total_angular_momentum(q, *model)) for q in (case.state, end))
    u, v = winds(case.state, *model)
    size, _ = total_angular_momentum(from_winds(case.state.h, abs(u), v, *model), *model)
    lost = (sum(after) - kinetic - potential) / kinetic
    torque = (turning - before) / size
    print(f"{case.config.rows} rows, {days} days, {steps} steps: energy {lost:+.1e} of the kinetic, "
          f"angular momentum {torque:+.0e} of the winds' size")
    return end, lost, torque


def test_steady_flow_over_the_poles():
    """Williamson's test 2 across the poles of a planet at rest: second order; the largest error falls too."""
    errors = []
    for rows in (32, 64):
        case = cases.steady_flow(rows, over_the_poles=True)
        errors.append(cases.height_error(_run(case, 5)[0].h, case.state.h, case.config))
    print(errors)
    assert errors[0][1] / errors[1][1] > 3.5
    assert errors[1][2] < errors[0][2]


def test_steady_flow_along_the_equator():
    """Exact by construction, so it says nothing about accuracy."""
    case = cases.steady_flow(32)
    assert cases.height_error(_run(case, 5)[0].h, case.state.h, case.config)[2] < 1e-13


def _mountain(rows):
    """(surface height after 15 days of test 5, change of the energy over the kinetic energy of the start)"""
    case = cases.mountain(rows)
    end, lost, _ = _run(case, 15)
    return end.h + case.ground, lost


def _between(coarse, fine):
    """The errors of a surface against that on twice the rows."""
    fine = .5 * (fine[::2] + fine[1::2])[:, ::2]                    # centres coincide along rows
    return cases.height_error(coarse, fine, cases.SphereConfig(len(coarse)))


def test_mountain_converges():
    """Test 5 at 32, 64 and 128 rows. Bars measured: rms 9.7e-3 between the first two and 3.2e-3 between the last two;
    energy -5.7 %, -1.1 % and -0.16 %."""
    surfaces = []
    for rows, bar in ((32, .065), (64, .013), (128, .002)):
        surface, lost = _mountain(rows)
        assert -bar < lost < 0
        surfaces.append(surface)
    first, second = _between(*surfaces[:2]), _between(*surfaces[1:])
    print(first, second)
    assert first[1] < 1.1e-2
    assert second[1] < 3.7e-3 and second[2] < first[2]
    assert first[1] / second[1] > 2.5                               # measured, 3.0


def test_jet_stays_balanced():
    """Galewsky's jet without its bump; bar measured, 3.6e-4."""
    case = cases.jet(64, bump=0.)
    error = cases.height_error(_run(case, 5)[0].h, case.state.h, case.config)
    print(error)
    assert error[1] < 4e-4


def test_unstable_jet_has_no_grid_scale_noise():
    """With the bump. Bar measured, 2e-6; centred faces give 1.6e-3."""
    case = cases.jet(64)
    end, _, torque = _run(case, 6)
    noise = cases.short_waves(winds(end, case.config, case.planet)[0])
    zeta = vorticity(end, case.config, case.planet)[1:-1]
    print(f"short waves {noise:.1e}; vorticity {1e5 * zeta.min():.1f} to {1e5 * zeta.max():.1f}, 13.9 in Thuburn et "
          "al. (2014)")
    assert abs(torque) < 1e-12
    assert noise < 1e-4


def test_rossby_haurwitz_wave():
    """Test 6: angular momentum to round-off, and the wave stays a wave of number 4."""
    case = cases.rossby_haurwitz(64)
    end, _, torque = _run(case, 14)
    power = np.sum(abs(np.fft.rfft(end.h, axis=1))**2 * np.cos(case.config.latitudes)[:, None], 0)[1:]
    share = power[3::4].sum() / power.sum()
    print(f"share of the waves in 4, 8, 12 ...: {share:.6f}")
    assert abs(torque) < 1e-12
    assert share > .999


def test_a_hundred_days_near_the_grid_scale():
    """Bar measured, 3e-7; centred faces give 0.16."""
    case = cases.noise(32)
    end, lost, torque = _run(case, 100)
    noise = cases.short_waves(winds(end, case.config, case.planet)[0])
    print(f"short waves {noise:.1e}")
    assert abs(torque) < 1e-12
    assert lost < 0 and noise < 1e-3


def test_no_cell_beside_a_pole_runs_dry_in_winds_of_1500_m_per_s():
    """While short waves of the depth went undamped there, one ran dry on day 0.58, on 36, 72 and 144 rows alike
    (issue 33). ``run`` stops at a dry cell."""
    config, planet, state = hot_jupiter(36, 2)
    dt = max_stable_dt(state, config, planet, safety=.35)
    end = run(SphereState(*(jnp.asarray(q) for q in state)), config, planet, dt, int(np.ceil(2 * cases.DAY / dt)),
              check_every=10).state
    assert float(end.h.min()) > .1 * float(state.h.mean())
