"""Runs of the dry Boussinesq box against linear theory and spectral Nusselt numbers, and the energy budget of steady
flows. The reference values and their sources are in ``climt_fv.benard.cases.REFERENCES``."""

import functools

import numpy as np
import pytest

from climt_fv.benard import budget, cases, kinetic_energy, max_stable_dt, run, tendency
from tests.benard_helpers import on_jax

pytestmark = [pytest.mark.slow, pytest.mark.jax]

both_models = pytest.mark.parametrize("hydrostatic", (False, True))
AIR = {"ra": 1e4, "pr": .71, "wavenumber": 3.117}


def advance(state, config, params, time):
    steps = int(np.ceil(time / max_stable_dt(config, params)))
    return run(state, config, params, time / steps, steps).state


def growth_rate(ra, hydrostatic):
    """Of the wind of a wave of amplitude 1e-6 from t = 5, when the fastest mode has outgrown the others, to 6."""
    config, params, state = cases.rolls(ra, hydrostatic=hydrostatic)
    conduction = .5 - ((np.arange(32) + .5) / 32)[:, None, None]
    small = state._replace(b=conduction + 1e-5 * (state.b - conduction))
    before = advance(on_jax(small), config, params, 5.)
    after = advance(before, config, params, 1.)
    return np.log(kinetic_energy(after, config) / kinetic_energy(before, config)) / 2


@functools.lru_cache(maxsize=None)
def steady(**case):
    """(configuration, parameters, state after 120 time units, budget of the next one) of ``cases.rolls``."""
    config, params, state = cases.rolls(**case)
    before = advance(on_jax(state), config, params, 120.)
    after = advance(before, config, params, 1.)
    return config, params, after, budget(before, after, config, params, 1.)


@pytest.mark.gate
@both_models
def test_growth_rates_match_linear_theory(hydrostatic):
    reference = cases.REFERENCES["growth_hydrostatic" if hydrostatic else "growth_full"].value
    assert abs(growth_rate(1e4, hydrostatic) / reference - 1) < .01


@pytest.mark.gate
@both_models
def test_no_convection_below_onset(hydrostatic):
    critical = cases.REFERENCES["critical_cube_hydrostatic" if hydrostatic else "critical_cube_full"].value
    below, above = (1175., 1300.) if hydrostatic else (3600., 4000.)
    assert below < critical < above
    assert growth_rate(below, hydrostatic) < 0 < growth_rate(above, hydrostatic)


@pytest.mark.gate
@pytest.mark.parametrize("case, reference", (
    (AIR, cases.REFERENCES["nusselt_air"].value[1e4]),
    ({"ra": 1e4}, cases.REFERENCES["nusselt_full"].value),
    ({"ra": 2e3, "hydrostatic": True}, cases.REFERENCES["nusselt_hydrostatic"].value)),
    ids=("air", "full", "hydrostatic"))
def test_nusselt_number_converges(case, reference):
    """At second order, so that the values on 16 and 32 levels extrapolate to the spectral one.

    The factor 1/3 is that of halving the spacing. It is exact in z, but not in x where the number of columns does not
    double (from 32 to 65, not 64, at wavenumber 3.117); the effect on the extrapolated value is at most 2e-4."""
    coarse, fine = (steady(levels=levels, **case)[-1]["nusselt_lower"] for levels in (16, 32))
    extrapolated = fine + (fine - coarse) / 3
    assert abs(extrapolated / reference - 1) < 1e-3
    assert abs(fine / reference - 1) < .01


@pytest.mark.parametrize("case", (AIR, {"ra": 2e3, "hydrostatic": True}), ids=("full", "hydrostatic"))
def test_the_three_nusselt_numbers_agree(case):
    terms = steady(levels=16, **case)[-1]
    lower = terms["nusselt_lower"]
    assert lower > 1.5
    for name in ("nusselt_upper", "nusselt_work", "nusselt_friction"):
        assert abs(terms[name] / lower - 1) < 1e-6, name


@both_models
def test_upwind_faces_open_the_gap_they_dissipate(hydrostatic):
    config, params, state, terms = steady(ra=1e4, levels=16, scheme="upwind3", hydrostatic=hydrostatic)
    scheme_loss = tendency(state, config, params).ledger.scheme_loss
    kappa = 1e-2                                                 # 1/sqrt(Ra Pr)
    gap = (terms["nusselt_work"] - terms["nusselt_friction"]) * kappa
    assert scheme_loss > 1e-3 * kappa
    assert abs(gap - scheme_loss) < 1e-6 * abs(scheme_loss)


@both_models
def test_another_face_value_breaks_the_energy_budget(hydrostatic):
    """Negative control: the work of a buoyancy force with the plain mean of b, on "upwind3" faces, is not the
    potential energy lost; the work of the face value that the flux of b carries is."""
    config, params, state, _ = steady(ra=1e4, levels=16, scheme="upwind3", hydrostatic=hydrostatic)
    rate = tendency(state, config, params)
    heights = ((np.arange(16) + .5) / 16)[:, None, None]
    lost = np.mean(rate.b * heights) + rate.ledger.potential_source
    inner = state.w[1:-1]
    plain = np.sum(inner * (state.b[1:] + state.b[:-1]) / 2) / state.b.size
    assert abs(rate.ledger.work - lost) < 1e-12 * abs(lost)
    assert abs(plain - lost) > 1e-3 * abs(lost)
