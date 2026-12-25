"""The dycore against a linear solution, air at rest over a hill, a density current and closed budgets.

The bars of the waves, the rest over a hill and the density current, with their sources, are in docs/vertical_slice.md,
section 4: 1.25 x the prototype's error or wind (one is higher, see ``WAVE_BARS``), the published range of the front
and the prototype's own front. Not there, and from elsewhere: the 5 % between hexagons and squares is a guess of the
plan, which no prototype has run; the fronts that pin the density current are regression values, this package's own,
not a benchmark; and the unaccounted energy falling more than 2 at half the step follows from the sources being held
over a step (``model.step``), more than 5 being the plan's figure. ``-s`` shows the scores.
"""

import functools
import time

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytestmark = [pytest.mark.slow, pytest.mark.gate, pytest.mark.jax]
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore.cases.slice import bubble, density_current, diffusion, front, hill, wave  # noqa: E402
from climt_fv.dycore.energy import total_energy  # noqa: E402
from climt_fv.dycore.model import max_stable_dt, run, step  # noqa: E402
from climt_fv.dycore.sources import leaving, raining_out  # noqa: E402
from climt_fv.dycore.thermo import pressure_temperature  # noqa: E402


def _to_jax(tree):
    return tree_map(jnp.asarray, tree)


def _steps(state, config, planet, duration):
    """(dt, n): the longest step of ``max_stable_dt`` that reaches ``duration`` s in a whole number."""
    n = int(np.ceil(duration / max_stable_dt(state, config, planet)))
    return duration / n, n


def _advance(case, duration, processes=None):
    """(state, dt, n): the case's state after ``duration`` s, under JAX."""
    config, planet, column, state = case
    dt, n = _steps(state, config, planet, duration)
    start = time.perf_counter()
    end = run(_to_jax(state), config, planet, column, dt, n, processes=processes).state
    end.mass.block_until_ready()
    print(f"  {config.shape}, {n} steps of {dt:.3g} s, {time.perf_counter() - start:.1f} s")
    return end, dt, n


def _temperature(state, planet):
    return pressure_temperature(state.mass, state.entropy, state.water, state.z[:-1] - state.z[1:], planet)


# 1.25 x the prototype's rms error over rms value of T', u and, non-hydrostatic, w, for nz = 10, 20, 40. One was raised,
# from .13 to .14: hydrostatic T', nz = 10. The prototype's plain mean of the pressure hid part of the error in the
# waves' speed (docs/vertical_slice.md, section 4)
WAVE_BARS = {True: {10: (.14, .17125), 20: (.0375, .0525), 40: (.009375, .01375)},     # hydrostatic
             False: {10: (.10625, .14375, .34375), 20: (.0325, .05, .145), 40: (.008875, .01375, .04)}}


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_waves_converge(hydrostatic):
    pytest.importorskip("scipy")
    from tests.reference import linear_waves as W

    errors = []
    for nz in (10, 20, 40):
        case = wave(nz, hydrostatic)
        config, planet, column, state = case
        end, _, _ = _advance(case, 1200.)
        nx = config.shape[2]
        depth = planet.r_dry * 250. / planet.g0 * np.log(1e5 / column.p_top)
        z = np.linspace(depth, 0, nz + 1)

        def exact(heights):
            return W.solve(W.bubble, 1.6e5, 1200., heights, nx, hydrostatic=hydrostatic, wind=20., n=32)

        T_r, u_r, _ = exact(.5 * (z[1:] + z[:-1]))
        pairs = [(np.asarray(_temperature(end, planet)[1])[:, 0] - 250., T_r),
                 (np.asarray(end.wind[0])[:, 0] - 20., u_r)]
        if not hydrostatic:
            pairs.append((np.asarray(end.w)[:, 0], exact(z[:-1])[2]))
        errors.append([float(np.sqrt(((a - r)**2).mean() / (r**2).mean())) for a, r in pairs])
        print(f"waves {'' if hydrostatic else 'non'}hydrostatic {nz}x{nx}: rms error T', u, w = "
              + ", ".join(f"{e:.4f}" for e in errors[-1]))
    for nz, got in zip((10, 20, 40), errors):
        assert all(e < bar for e, bar in zip(got, WAVE_BARS[hydrostatic][nz], strict=True)), (nz, got)
    for coarse, fine in zip(errors, errors[1:]):
        assert coarse[0] > 3 * fine[0]


@pytest.mark.parametrize("hydrostatic", (False, True))
def test_rest_for_three_hours(hydrostatic):
    bar = 1.03 if hydrostatic else .70       # 1.25 x the prototype's largest wind, 0.82 and 0.56 m/s
    case = hill(10, hydrostatic=hydrostatic)
    config, planet, column, _ = case
    hour, _, _ = _advance(case, 3600.)
    three, _, _ = _advance((config, planet, column, hour), 7200.)
    first, last = (float(jnp.abs(s.wind[0]).max()) for s in (hour, three))
    print(f"rest {'' if hydrostatic else 'non'}hydrostatic: largest |u| {first:.3f} m/s after 1 h, "
          f"{last:.3f} after 3 h")
    assert first < bar and last < bar
    assert last < 1.2 * first


@functools.lru_cache(maxsize=None)
def _density_current(spacing):
    """(front in m, lowest theta' and largest asymmetry in K, relative change of mass) after 900 s; run once."""
    case = density_current(spacing)
    config, planet, column, state = case
    end, _, _ = _advance(case, 900., diffusion(75.))
    p, T = _temperature(end, planet)
    theta = np.asarray(T * (p / planet.p_ref)**(-planet.r_dry / planet.cp_dry)) - 300.
    scores = (front(end, config, planet), float(theta.min()), float(np.abs(theta - theta[:, :, ::-1]).max()),
              float(end.mass.sum()) / state.mass.sum() - 1)
    print("density current {:.0f} m: front {:.0f} m, lowest theta' {:.2f} K, asymmetry {:.1e} K, mass {:.1e}"
          .format(spacing, *scores))
    return scores


def test_density_current():
    for spacing in (400., 200.):
        position, _, asymmetry, mass = _density_current(spacing)
        assert 14533 < position < 17070
        assert asymmetry < 1e-6
        assert abs(mass) < 1e-13


@pytest.mark.parametrize("spacing, position", ((400., 15406.), (200., 15474.)))
def test_density_current_front_has_not_moved(spacing, position):
    """A regression value, this package's own front, not a benchmark: the published range is too wide to see a
    missing or doubled viscosity or another momentum scheme."""
    assert abs(_density_current(spacing)[0] - position) < 20


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="15 289 m is the prototype's score with momentum faces that hold only the dissipative part "
                          "of upwind3; the package uses the whole of it")
def test_density_current_front_is_the_prototypes():
    assert abs(_density_current(200.)[0] - 15289) < 100


@functools.lru_cache(maxsize=None)
def _condensation(treatment):
    """(unaccounted, budgets) of the bubble with a fixed rate of condensation for 600 s, at dt and dt / 2; run once.

    ``unaccounted`` (J/m2) is the change of total energy less the integrated stated energies; ``budgets`` holds, for
    mass and vapour at both steps, (mass lost less the integrated sink, mass of the column) in kg/m2.
    """
    config, planet, column, state = bubble(250., humidity=.01)
    nz, _, nx = config.shape
    height = np.asarray(.5 * (state.z[1:] + state.z[:-1]))
    x = (np.arange(nx) + .5) * config.spacing - .5 * nx * config.spacing
    rate = jnp.asarray(np.where((height > 1000.) & (height < 3000.) & (np.abs(x) < 2000.), 1e-3, 0.))
    duration = 600.
    start = _to_jax(state)
    sink = float(jnp.mean(jnp.sum(rate, axis=0))) * duration

    def processes(state, t):
        if treatment is raining_out:
            return raining_out(rate, state, config, planet)[0]
        return leaving(rate, state, config, planet)

    @jax.jit
    def advance(state, dt):
        sources = processes(state, 0.)
        new, _ = step(state, config, planet, column, dt, sources)
        return new, jnp.mean(jnp.sum(sources.energy, axis=0))

    dt, n = _steps(state, config, planet, duration)
    unaccounted, budgets = [], []
    for steps in (n, 2 * n):
        end, stated = start, 0.
        for _ in range(steps):
            end, power = advance(end, duration / steps)
            stated = stated + power * duration / steps
        before, after = (total_energy(s, config, planet, column) for s in (start, end))
        unaccounted.append(float(after - before - stated))
        for got, was in ((end.mass, start.mass), (end.water[0], start.water[0])):
            lost = float(jnp.mean(jnp.sum(was, axis=0)) - jnp.mean(jnp.sum(got, axis=0)))
            budgets.append((lost - sink, float(jnp.mean(jnp.sum(start.mass, axis=0)))))
        print(f"{treatment.__name__}, {steps} steps: sink {sink:.6f} kg/m2, mass lost - sink "
              f"{float(jnp.mean(jnp.sum(start.mass - end.mass, axis=0))) - sink:.1e}, stated {float(stated):.6e} J/m2, "
              f"unaccounted {unaccounted[-1]:.6e} J/m2")
    return unaccounted, budgets


@pytest.mark.parametrize("treatment", (raining_out, leaving))
def test_prescribed_condensation_closes_the_budgets(treatment):
    unaccounted, budgets = _condensation(treatment)
    for error, column_mass in budgets:
        assert abs(error) < 1e-12 * column_mass     # relative to the column's mass, not the sink: round-off
    assert abs(unaccounted[0]) > 2 * abs(unaccounted[1])       # held sources: first order in time, at least


@pytest.mark.parametrize("treatment", (
    pytest.param(raining_out, marks=pytest.mark.xfail(
        strict=True, raises=AssertionError,
        reason="the design's held sources are first order; > 5 holds only while the third-order adiabatic error "
               "dominates")),
    leaving))
def test_energy_not_accounted_for_falls_fivefold(treatment):
    unaccounted, _ = _condensation(treatment)
    assert abs(unaccounted[0]) > 5 * abs(unaccounted[1])


def test_hexagons_and_squares_agree():
    largest = {}
    for lattice in ("squares", "hexagons"):
        # hexagons of the same area as squares of 250 m
        spacing = 250. if lattice == "squares" else 250. / np.sqrt(np.sqrt(3) / 2)
        end, _, _ = _advance(bubble(spacing, lattice=lattice), 300.)
        largest[lattice] = float(end.w.max())
    difference = largest["hexagons"] / largest["squares"] - 1
    print(f"largest w at 300 s: squares {largest['squares']:.4f}, hexagons {largest['hexagons']:.4f} m/s, "
          f"difference {100 * difference:+.2f} %")
    assert abs(difference) < .05
