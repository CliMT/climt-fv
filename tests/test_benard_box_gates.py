"""Runs of the compressible Bénard box: its energy and entropy budgets against the time step, its limits (a thin layer
is Boussinesq, little vapour is dilute, much vapour still closes the budgets), and what its energy budget says when one
source is wrong.

"Measured" in a docstring is what this file gave when it was written. The prototype's numbers are in
docs/superpowers/specs/evidence/2026-12-25-benard-box/README.md, last part.
"""

import functools

import numpy as np
import pytest

from climt_fv import driver, dycore
from climt_fv._xp import namespace
from climt_fv.benard import box, cases
from climt_fv.benard.physics import Slab, air_planet, physics, slab_temperature
from tests.benard_box_helpers import diagnostics
from tests.benard_helpers import on_jax

pytestmark = [pytest.mark.slow, pytest.mark.jax]

both_models = pytest.mark.parametrize("hydrostatic", (False, True), ids=("full", "hydrostatic"))
# Cubes of 667 m over a warm ground; vigorous rain within minutes.
START = dict(cells=(12, 12, 12), width=8e3, t_ground=305., lapse=9e-3, humidity=.9, exchange=.05,
             tau_rad=40 * 86400., slab_heat=1e6, slab_water=100.)
SPIN_UP, TIME = 1200., 200.                                                         # s


def advance(state, config, params, column, dt, time):
    return box.run(state, config, params, column, dt, round(time / dt)).state


@functools.lru_cache(maxsize=None)
def developed(kind, hydrostatic):
    """(configuration, parameters, column, state) after 1200 s with steps of 0.8 s; "full" non-hydrostatic air keeps the
    entropy budget."""
    config, params, column, state = cases.compressible_box(
        kind, hydrostatic=hydrostatic, entropy=kind == "full" and not hydrostatic, **START)
    return config, params, column, advance(on_jax(state), config, params, column, .8, SPIN_UP)


@functools.lru_cache(maxsize=None)
def further(kind, hydrostatic, dt):
    """(state 200 s later with steps of ``dt``, what its budget does not account for)."""
    config, params, column, before = developed(kind, hydrostatic)
    after = advance(before, config, params, column, dt, TIME)
    gaps = {name: float(gap) for name, gap in box.budget(before, after, config, params, column, TIME).items()}
    assert abs(gaps["mass"]) < 1e-9 and abs(gaps["water"]) < 1e-11
    return after, gaps


@both_models
def test_energy_gap_halves_with_the_step(hydrostatic):
    """The sources are held over a step, so the error is of first order. Measured: 0.0749 and 0.0378 W/m2; hydrostatic
    0.0217 and 0.0111."""
    coarse, fine = (further("full", hydrostatic, dt)[1]["energy"] for dt in (.8, .4))
    assert abs(coarse) < .2                                                         # W/m2
    assert 1.8 < coarse / fine < 2.2


def test_dry_energy_gap():
    """Measured: 3.5e-4 and 2.3e-5 W/m2."""
    coarse, fine = (abs(further("dry", False, dt)[1]["energy"]) for dt in (.8, .4))
    assert coarse < 2e-3                                                            # W/m2
    assert fine < coarse / 5


def test_entropy_gap_halves_with_the_step():
    """Measured: 4.50 and 2.25 mW/m2/K, 2.3e-4 and 1.1e-4 of the sizes of the terms."""
    gaps = []
    before = developed("full", False)[-1].ledger.entropy
    for dt in (.8, .4):
        after, gap = further("full", False, dt)
        size = sum(abs(float(end[name] - start[name])) / TIME
                   for start, end in zip(before, after.ledger.entropy) for name in start)
        assert abs(gap["entropy"]) < 1e-3 * size
        gaps.append(gap["entropy"])
    assert 1.8 < gaps[0] / gaps[1] < 2.2


@functools.lru_cache(maxsize=None)
def nusselt_of_a_thin_layer(hydrostatic):
    """(superadiabatic Nusselt number three quarters through the run, at its end), each from 200 steps."""
    config, params, column, state = cases.thin_layer(2e3 if hydrostatic else 1e4, contrast=.1, cells=24,
                                                     hydrostatic=hydrostatic)
    dt = float(box.max_stable_dt(state, config, params, column))
    depth = config.dycore.spacing * 24
    fall = (depth / (params.planet.g0 * .1))**.5                                    # s
    steps = round((90 if hydrostatic else 60) * fall / dt)
    state = on_jax(state)
    numbers = []
    for n in (3 * steps // 4, steps // 4):
        state = box.run(state, config, params, column, dt, n - 200).state
        after = box.run(state, config, params, column, dt, 200).state
        heat = float(after.ledger.lid_heat - state.ledger.lid_heat) / (200 * dt)
        numbers.append(float(cases.superadiabatic_nusselt(heat, config, params, column, after)))
        state = after
    return tuple(numbers)


@pytest.mark.parametrize("hydrostatic, boussinesq, bar", ((False, 2.3030, .01), (True, 1.6325, .025)),
                         ids=("full", "hydrostatic"))
def test_thin_layer_gives_the_boussinesq_heat_flux(hydrostatic, boussinesq, bar):
    """Against steady ``cases.rolls`` on the same 24 levels with the same "centred2" faces, at Ra 1e4 (full) and 2e3.
    Measured: 2.3132 and 1.6583."""
    earlier, nusselt = nusselt_of_a_thin_layer(hydrostatic)
    assert abs(earlier / nusselt - 1) < 1e-3                                        # steady
    assert abs(nusselt / boussinesq - 1) < bar


def dilute_and_full(e_ref, lapse):
    """(rms difference of T between dilute and "full" air after 300 s from one start, largest vapour share of the
    latter)."""
    changed = dict(START, e_ref=e_ref, lapse=lapse, entropy=False)
    config, params, column, full = cases.compressible_box("full", **changed)
    diluted, *_, dilute = cases.compressible_box("dilute", **changed)
    air = full.air
    _, p, T, _ = diagnostics(air, "full", params)
    # The same mass, vapour, temperature and pressure; the entropy and the heights are those of dilute air.
    planet, vapour = air_planet("dilute", params.planet), air.water[:1]
    entropy = air.mass * dycore.thermo.sigma(T, p, air.mass, vapour, planet)
    z = dycore.balanced_heights(air.mass, entropy, vapour, air.z[-1], planet, column)
    dilute = dilute._replace(air=dilute.air._replace(mass=air.mass, entropy=entropy, water=vapour, z=z))
    ends = [advance(on_jax(state), c, params, column, .8, 300.).air
            for c, state in ((config, full), (diluted, dilute))]
    T_full, T_dilute = (np.asarray(diagnostics(end, kind, params)[2]) for end, kind in zip(ends, ("full", "dilute")))
    return np.sqrt(np.mean((T_dilute - T_full)**2)), float(np.max(ends[0].water[0] / ends[0].mass))


@pytest.mark.parametrize("lapse", (
    pytest.param(9e-3, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "6.46 and 5.00 K per unit of vapour, 29 % apart; with less vapour the values settle: 5.00, 4.82 and 4.74 K at "
        "250, 125 and 62.5 Pa. Without condensation (tau 1e9 s) the two differ by 0.5 %, so the miss needs it; that it "
        "acts through stronger updraughts (9.1 m/s at 1000 Pa, 7.3 at 250 Pa and less) is an inference. An unexpected "
        "pass is no improvement: with half or none of the dilute heat of condensation the two are 8 and 9 % apart"))),
    6.5e-3))
def test_dilute_differs_in_proportion_to_vapour(lapse):
    """9 K/km is the start of the other gates; 6.5 K/km was added after that one had missed the bar.

    An error in proportion to the vapour cancels in the ratio of the two values, so at 6.5 K/km each must also be near
    4.9 K per unit of vapour. That was measured with this code (4.84 and 4.93): it guards against a change and is no
    reference from outside. What checks the latent heat of dilute air independently is its energy budget, in
    tests/test_benard_box.py: test_the_energy_not_accounted_for_is_small_and_shrinks_with_the_step and
    test_the_budget_counts_each_term."""
    per_vapour = [difference / vapour for difference, vapour in (dilute_and_full(e_ref, lapse)
                                                                 for e_ref in (1000., 250.))]
    assert abs(per_vapour[0] / per_vapour[1] - 1) < .2
    if lapse == 6.5e-3:
        assert all(abs(value / 4.9 - 1) < .2 for value in per_vapour), per_vapour


@both_models
@pytest.mark.parametrize("t_ground", (305., 320.))
def test_nearly_pure_vapour(t_ground, hydrostatic):
    """600 s of a violent start with up to 23 % and 63 % of vapour (saturation pressure 3e4 Pa at 300 K). Measured, with
    steps of 1/4 and 1/8 s: 6.07 and 3.04, 10.2 and 5.1 W/m2; hydrostatic 26.2 and 13.0, 30.0 and 15.0."""
    config, params, column, state = cases.compressible_box(
        "full", hydrostatic=hydrostatic, entropy=False, e_ref=3e4, **dict(START, t_ground=t_ground))
    gaps = []
    for dt in (.25, .125):
        after = advance(on_jax(state), config, params, column, dt, 600.)        # raises unless all fields are finite
        gap = box.budget(state, after, config, params, column, 600.)
        assert abs(gap["mass"]) < 1e-9 and abs(gap["water"]) < 1e-11
        gaps.append(abs(gap["energy"]))
    assert gaps[1] < .6 * gaps[0]           # halves: a source that is wrong would leave a part that does not


# The first: rain arrives with the height of the layer it enters, so the heat of its drag is missing. To leave g z out
# of its energy flux altogether is another mistake, which no energy budget can show: the terms cancel from layer to
# layer and the ground is at 0 (gap 0.0855 W/m2, against 0.0749 of the right model).
MISTAKES = ("rain without the heat of its drag", "latent heat of 300 K", "vapour at the air's temperature",
            "vapour from the layer's height")


def _mistaken(state, out, ground, config, params):
    """For each of ``MISTAKES`` (process, its energy stated wrongly, W/m2 per layer, what that leaves out of the column,
    W/m2).

    What is left out is no independent value: for the layer's height it is the term added, with its sign changed; for
    the latent heat the same expression written out; for the rain the same flux summed in another way. What is
    independent is the gap that ``box.budget`` finds from the states."""
    air, planet = state.air, params.planet
    xp = namespace(air.mass)
    _, T = dycore.thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], planet)
    middle = .5 * (air.z[1:] + air.z[:-1])

    def lowest(flux):
        return xp.concatenate([xp.zeros_like(air.mass[:-1]), flux[None]])

    # Rain that arrives with the height of the layer it enters, not of the interface it crosses: no heat of its drag.
    # What is left out is the weight of the rain times its way from layer to layer, and to the ground at 0.
    rain = out["falling rain"]
    flux = xp.concatenate([xp.zeros_like(rain.mass[:1]), xp.cumsum(-rain.mass, axis=0)])        # at the interfaces
    crossing = flux * planet.g0 * air.z
    unmoved = rain.energy - (crossing[:-1] - crossing[1:]) + rain.mass * planet.g0 * middle
    way = middle - xp.concatenate([middle[1:], xp.zeros_like(middle[:1])])
    fallen = xp.sum(planet.g0 * flux[1:] * way, axis=0)

    # Condensation that heats by latent_ref; the dycore, told of no energy, heats by the latent heat at T.
    condensing = out["condensation"].water[1] + out["rain evaporating"].water[1]
    constant = condensing * (planet.latent_ref - dycore.thermo.latent_heat(T, planet))
    varying = xp.sum(condensing * (planet.cp_cond - planet.cp_vap) * (planet.t_ref - T), axis=0)

    vapour = ground.evaporation
    colder = dycore.sources.from_ground(vapour, T[-1], air, config.dycore, planet).energy
    warmth = vapour * planet.cp_vap * (slab_temperature(state.slab, "full", params) - T[-1])
    higher = out["evaporation"].energy + lowest(vapour * planet.g0 * middle[-1])
    return (("falling rain", unmoved, fallen), ("condensation", constant, varying), ("evaporation", colder, warmth),
            ("evaporation", higher, -vapour * planet.g0 * middle[-1]))


def _step_with_mistakes(carry, t, dt, traced, static):
    """``box.step`` of non-hydrostatic "full" air over a slab, with each of ``MISTAKES`` made to the extent of its
    weight, 0 or 1; carried on: what they left out, J/m2, box means. The slab loses and gains what is right."""
    (state, left_out), (params, column, weights), (config,) = carry, traced, static
    out, ground = physics(state.air, state.slab, dt, config.kind, config.surface, config.dycore, params)
    wrong = dict(out)
    xp = namespace(state.air.mass)
    for weight, (process, energy, missing) in zip(weights, _mistaken(state, out, ground, config, params)):
        wrong[process] = wrong[process]._replace(
            energy=wrong[process].energy + weight * (energy - out[process].energy))
        left_out = left_out + dt * weight * xp.mean(missing)
    brings = dycore.sources.add(*wrong.values())
    air, returned = dycore.step(state.air, config.dycore, params.planet, column, dt, brings)
    brought = (xp.mean(xp.sum(out["radiation"].energy, axis=0)), 0., xp.mean(ground.rain),
               xp.mean(ground.evaporation), returned)
    slab = Slab(state.slab.energy + dt * ground.energy, state.slab.water + dt * ground.water)
    ledger = box.Ledger(*(total + dt * rate for total, rate in zip(state.ledger[:-1], brought)), ())
    return (box.BoxState(air, slab, ledger), left_out), ()


def _health(xp, carry):
    return box._health(xp, carry[0])


@functools.lru_cache(maxsize=None)
def with_mistakes(weights):
    """(energy gap of a run of 200 s with the mistakes of ``weights``, what they left out), W/m2."""
    config, params, column, state = developed("full", False)
    config = box.BoxConfig(config.dycore, kind="full")
    state = state._replace(ledger=on_jax(box.zero_ledger(config)))
    result = driver.run(_step_with_mistakes, (state, on_jax(0.)), .8, round(TIME / .8), health=_health,
                        guard=box._guard, traced=(params, column, weights), static=(config,))
    after, left_out = result.state
    return float(box.budget(state, after, config, params, column, TIME)["energy"]), float(left_out) / TIME


def test_a_step_without_mistakes_is_that_of_the_box():
    gap, left_out = with_mistakes((0., 0., 0., 0.))
    assert left_out == 0.
    assert abs(gap / further("full", False, .8)[1]["energy"] - 1) < 1e-6


@pytest.mark.parametrize("mistake", range(len(MISTAKES)), ids=MISTAKES)
def test_the_energy_gap_shows_a_mistake(mistake):
    """Negative control: the gap falls by what the wrong source left out. Measured: 833, -36.6, 7.03 and -2.95 W/m2."""
    right, _ = with_mistakes((0., 0., 0., 0.))
    gap, left_out = with_mistakes(tuple(float(i == mistake) for i in range(len(MISTAKES))))
    assert abs(left_out) > 10 * abs(right)
    assert abs((right - gap) / left_out - 1) < .05
