"""Tracers in the box: the promises of every model with tracers, the box's sources, and the cut that keeps them at or
above 0."""

from dataclasses import replace

import numpy as np
import pytest

import climt_fv.dycore as dycore
from climt_fv.dycore import sources as S
from climt_fv.dycore.config import DycoreConfig
from climt_fv.dycore.model import max_stable_dt, run, step, tendency
from climt_fv.dycore.motion import no_more_than
from climt_fv.planet import Planet
from tests import tracer_promises as promises
from tests.dycore_helpers import held_source, rough_state

PLANET = Planet.earth()
SHAPES = (((4, 1, 6), "squares"), ((4, 5, 6), "squares"), ((4, 5, 6), "hexagons"))
IDS = ("slice", "squares", "hexagons")
every_lattice = pytest.mark.parametrize("shape, lattice", SHAPES, ids=IDS)


def flows(shape, lattice, seed=0):
    """(across, down, lattice): random flows of either sign, none through the lid and the ground."""
    rng = np.random.default_rng(seed)
    geometry = DycoreConfig(shape, 2e3, lattice).geometry
    down = rng.uniform(-1, 1, (shape[0] + 1, *shape[1:]))
    down[0] = down[-1] = 0.
    return tuple(rng.uniform(-2e3, 2e3, shape) for _ in geometry.shifts), down, geometry


def leaves_and_enters(across, down, geometry):
    """(what leaves, what enters) each cell per area, face by face."""
    out, into = np.zeros(across[0].shape), np.zeros(across[0].shape)
    nz, ny, nx = out.shape
    for k, j, i in np.ndindex(nz, ny, nx):
        for flow, (dy, dx) in zip(across, geometry.shifts):
            amount = geometry.per_area * flow[k, j, i]
            behind = k, (j - dy) % ny, (i - dx) % nx
            source, target = (behind, (k, j, i)) if amount > 0 else ((k, j, i), behind)
            out[source] += abs(amount)
            into[target] += abs(amount)
        if k > 0:
            amount = down[k, j, i]
            source, target = ((k - 1, j, i), (k, j, i)) if amount > 0 else ((k, j, i), (k - 1, j, i))
            out[source] += abs(amount)
            into[target] += abs(amount)
    return out, into


@every_lattice
def test_no_cell_loses_more_than_its_room(shape, lattice):
    across, down, geometry = flows(shape, lattice)
    before, _ = leaves_and_enters(across, down, geometry)
    room = before * np.random.default_rng(1).choice([0., .3, .9, 1.5], shape)
    out, _ = leaves_and_enters(*no_more_than(room, across, down, geometry), geometry)
    assert (out <= room).all()
    np.testing.assert_allclose(out, np.minimum(room, before), rtol=1e-12)


def test_the_flows_of_a_short_cell_shrink_alike_and_the_others_stay():
    geometry = DycoreConfig((3, 1, 4), 2e3).geometry
    across, down = np.zeros((3, 1, 4)), np.zeros((4, 1, 4))
    across[1, 0, 2], across[1, 0, 3] = -200., 400.      # both out of the cell (1, 0, 2): 0.1 and 0.2 per area
    down[2, 0, 2], down[1, 0, 2] = .3, -.4              # and these: 1 per area in all
    across[0, 0, 1] = 600.                              # out of (0, 0, 0), which has enough
    room = np.full((3, 1, 4), 5.)
    room[1, 0, 2] = .25
    (cut,), sunk = no_more_than(room, (across,), down, geometry)
    np.testing.assert_allclose(cut[1, 0, 2:], [-50., 100.], rtol=1e-12)
    np.testing.assert_allclose([sunk[2, 0, 2], sunk[1, 0, 2]], [.075, -.1], rtol=1e-12)
    assert cut[0, 0, 1] == 600.


def test_nothing_leaves_a_cell_with_less_than_nothing():
    across, down, geometry = flows((4, 5, 6), "hexagons")
    out, _ = leaves_and_enters(*no_more_than(np.full((4, 5, 6), -1.), across, down, geometry), geometry)
    assert (out == 0).all()


# ------------------------------------------------------------------ the promises of every model with tracers


BOXES = {"slice": DycoreConfig((6, 1, 9), 2e3),
         "hydrostatic": DycoreConfig((6, 5, 6), 2e3, hydrostatic=True),
         "hexagons": DycoreConfig((6, 5, 6), 2e3, "hexagons"),
         "slice-sub-steps": DycoreConfig((6, 1, 9), 2e3, n_acoustic=4),
         "squares-sub-steps": DycoreConfig((6, 5, 6), 2e3, n_acoustic=4),
         "hexagons-sub-steps": DycoreConfig((6, 5, 6), 2e3, "hexagons", n_acoustic=4)}
every_box = pytest.mark.parametrize("name", BOXES)


def box(name, share=.8, **choices):
    """(Model, config, column, dt): moist air over hills, rough in every field, at ``share`` of its longest step.
    ``choices`` replace fields of the config."""
    config = replace(BOXES[name], **choices)
    state, column = rough_state(config, PLANET, 1, hills=200.)
    dt = float(max_stable_dt(state, config, PLANET, safety=share, column=column))

    def advance(state, limiter, positive):
        options = replace(config, tracers=promises.carried(limiter, positive))
        return step(state, options, PLANET, column, dt)[0]

    return promises.Model(state, lambda s: s.mass, 1., advance, tapered_ends=True), config, column, dt


@every_box
@pytest.mark.parametrize("positive", (False, True))
def test_a_uniform_tracer_stays_uniform(name, positive):
    promises.uniform(box(name)[0], positive=positive)


@every_box
@pytest.mark.parametrize("positive", (False, True))
def test_the_total_is_kept(name, positive):
    promises.conserved(box(name)[0], positive=positive)


@every_box
def test_the_air_does_not_notice(name):
    promises.air_unchanged(box(name)[0])


@every_box
def test_a_tracer_is_the_same_alone_and_in_company(name):
    promises.alone(box(name)[0])


@every_box
def test_no_tracer_falls_below_zero(name):
    promises.never_negative(box(name)[0])


@every_box
def test_monotone_keeps_the_range_in_every_layer(name):
    promises.limited(box(name)[0])


@pytest.mark.parametrize("name", ("slice", "slice-sub-steps"))
def test_a_bad_value_stops_the_run(name):
    model, config, column, dt = box(name)
    promises.bad_value(model, lambda state: run(state, config, PLANET, column, dt, 2))


@every_box
def test_each_tracer_has_its_own_choice(name):
    model, config, column, dt = box(name)
    promises.each_as_alone(model)
    promises.checked_by_its_own(
        model, lambda state, how: run(state, replace(config, tracers=how), PLANET, column, dt, 2))


# ------------------------------------------------------------------ the box's own


@pytest.mark.parametrize("name", ("slice", "hydrostatic", "hexagons"))
def test_a_tracer_equal_to_the_vapour_follows_it(name):
    """Without sub-steps and limiters, both moving with the same fluxes and the same face values."""
    model, _, _, _ = box(name, limiter=None)
    state = model.state._replace(tracers=np.stack(model.state.water))
    for _ in range(10):
        state = model.step(state, None, False)
    np.testing.assert_allclose(state.tracers[0], state.water[0], rtol=1e-13)
    assert np.max(np.abs(state.water[0] / model.state.water[0] - 1)) > .02


@every_box
def test_a_tracer_that_arrives_with_the_mass_stays_uniform(name):
    model, config, column, dt = box(name)
    state = model.state._replace(tracers=.7 * model.state.mass[None])
    source = held_source(state)._replace(tracers=.7 * held_source(state).mass[None])
    for _ in range(5):
        state, _ = step(state, config, PLANET, column, dt, source)
    np.testing.assert_allclose(state.tracers[0] / state.mass, .7, rtol=1e-12)


@every_box
def test_rain_leaves_the_tracers_where_they_are(name):
    """The water that falls takes mass along, but no tracer: ``Sources`` without tracers bring and take none."""
    model, config, column, dt = box(name)
    state = promises.with_tracers(model, promises.ratios(model))
    before = state.tracers.sum(axis=(1, 2, 3))
    for _ in range(5):
        rain, _ = S.raining_out(1e-4 * state.water[0], state, config, PLANET)
        state, _ = step(state, config, PLANET, column, dt, rain)
    assert state.mass.sum() < model.state.mass.sum() * (1 - 1e-7)
    np.testing.assert_allclose(state.tracers.sum(axis=(1, 2, 3)), before, rtol=1e-12)


@every_box
def test_the_totals_change_by_what_arrives(name):
    model, config, column, dt = box(name)
    state = promises.with_tracers(model, promises.ratios(model))
    before = dycore.totals(state, config, PLANET, column).tracers
    np.testing.assert_allclose(before, state.tracers.sum(axis=1).mean(axis=(1, 2)), rtol=1e-14)
    ground = np.zeros(config.shape)
    ground[-1] = 1e-2
    source = S.Sources.zero(state)._replace(tracers=(ground, 2e-3, 0.))        # a scalar goes into every layer
    end = run(state, config, PLANET, column, dt, 4, processes=lambda *args: source).state
    gained = dycore.totals(end, config, PLANET, column).tracers - before
    np.testing.assert_allclose(gained, 4 * dt * np.array([1e-2, 2e-3 * config.shape[0], 0.]), atol=1e-12 * before.max())


@pytest.mark.parametrize("name", ("slice", "hexagons-sub-steps"))
def test_a_sink_may_take_all_that_a_cell_held(name):
    """dt x (amount / dt) is the amount but for rounding, of either sign; a run must go on from what is left."""
    model, config, column, longest = box(name)
    config = replace(config, tracer_positive=True)
    state = promises.with_tracers(model, promises.ratios(model))
    for dt in longest * np.linspace(.5, 1, 10):
        sink = S.Sources.zero(state)._replace(tracers=-state.tracers / dt)
        end, _ = step(state, config, PLANET, column, dt, sink)
        assert end.tracers.min() >= 0
        np.testing.assert_allclose(end.tracers.sum(axis=(1, 2, 3)), 0, atol=1e-12 * state.tracers.sum())
    run(end, config, PLANET, column, dt, 1)


def test_a_sink_that_takes_more_than_there_was_is_seen():
    model, config, column, dt = box("slice")
    state = promises.with_tracers(model, promises.ratios(model))
    sink = S.Sources.zero(state)._replace(tracers=-(1 + 1e-9) * state.tracers / dt)
    end, _ = step(state, replace(config, tracer_positive=True), PLANET, column, dt, sink)
    assert end.tracers.min() < 0


@every_box
def test_the_tendency_holds_the_rates_of_the_tracers(name):
    model, config, column, _ = box(name, limiter=None)
    config = replace(config, tracer_limiter=None, tracer_positive=True)         # it has no step, so it cuts nothing
    state = model.state._replace(tracers=np.stack([.7 * model.state.mass, *model.state.water]))
    source = held_source(state)._replace(tracers=np.stack([.7 * held_source(state).mass, *held_source(state).water]))
    rates, _ = tendency(state, config, PLANET, column, source)
    np.testing.assert_allclose(rates.tracers[0], .7 * rates.mass, rtol=0, atol=1e-13 * np.abs(rates.mass).max())
    np.testing.assert_allclose(rates.tracers[1], rates.water[0], rtol=0, atol=1e-13 * np.abs(rates.water[0]).max())
    assert tendency(model.state, config, PLANET, column)[0].tracers == ()


def test_sources_with_and_without_tracers_add_up():
    model, config, column, _ = box("slice")
    state = promises.with_tracers(model, promises.ratios(model, 2))
    none, field = S.Sources.zero(state), np.random.default_rng(3).random(config.shape)
    both = np.stack([field, 2 * field])
    assert S.add(none, none).tracers == ()
    np.testing.assert_array_equal(S.add(none, none._replace(tracers=both), none).tracers, both)
    np.testing.assert_array_equal(S.add(none._replace(tracers=both), none._replace(tracers=both)).tracers, 2 * both)
    mixed = S.add(none._replace(tracers=(1., field)), none._replace(tracers=both)).tracers
    np.testing.assert_array_equal(np.stack(mixed), np.stack([1 + field, 3 * field]))


@pytest.mark.parametrize("name", ["slice", "hexagons-sub-steps"])
def test_no_tracers_come_back_as_the_kind_that_was_given(name):
    """A JAX scan over step needs it: an empty array is another structure than ()."""
    model, config, column, dt = box(name)
    for nothing in ((), np.zeros((0, *config.shape))):
        state = model.state._replace(tracers=nothing)
        for after in (step(state, config, PLANET, column, dt)[0], tendency(state, config, PLANET, column)[0]):
            assert after.tracers is nothing


@pytest.mark.parametrize("n", [2, 9], ids=["other_length", "as_many_as_columns"])
def test_one_rate_per_tracer_adds_to_a_field_per_tracer(n):
    model, config, _, _ = box("slice")
    none, shape = S.Sources.zero(model.state), config.shape
    rates, fields = np.arange(1., n + 1), np.random.default_rng(0).uniform(-1, 1, (n, *shape))
    wanted = np.stack([rate + field for rate, field in zip(rates, fields)])
    for first, second in ((rates, fields), (fields, rates)):
        summed = S.add(none._replace(tracers=first), none._replace(tracers=second)).tracers
        np.testing.assert_array_equal(summed, wanted)
    np.testing.assert_array_equal(S.add(none._replace(tracers=rates), none._replace(tracers=rates)).tracers, 2 * rates)


def test_sources_that_do_not_fit_the_tracers_are_refused():
    model, config, column, dt = box("slice")
    state = promises.with_tracers(model, promises.ratios(model, 2))
    none = S.Sources.zero(state)
    for wrong, message in (((1., 1., 1.), "3 tracers.*2"), (np.zeros((2, 6, 9)), r"tracers\[0\].*\(6, 9\)"),
                           ((0., np.zeros((1, 9))), r"tracers\[1\].*\(1, 9\)"), (1., "tracers.*scalar")):
        with pytest.raises(ValueError, match=message):
            step(state, config, PLANET, column, dt, none._replace(tracers=wrong))
    with pytest.raises(ValueError, match="1 tracers.*0"):
        step(model.state, config, PLANET, column, dt, none._replace(tracers=(1.,)))
    with pytest.raises(ValueError, match="tracers"):
        S.add(none._replace(tracers=(1.,)), none._replace(tracers=(1., 2.)))


def test_tracers_of_another_shape_are_refused():
    model, config, column, dt = box("slice")
    bad = model.state._replace(tracers=np.zeros(config.shape))
    for call in (lambda: tendency(bad, config, PLANET, column), lambda: step(bad, config, PLANET, column, dt),
                 lambda: run(bad, config, PLANET, column, dt, 1)):
        with pytest.raises(ValueError, match="tracers must have the shape"):
            call()


def test_run_refuses_a_negative_tracer_only_with_tracer_positive():
    model, config, column, dt = box("slice")
    state = model.state._replace(tracers=-model.state.mass[None])
    run(state, config, PLANET, column, dt, 1)
    with pytest.raises(ValueError, match="tracer 0 is -"):
        run(state, replace(config, tracer_positive=True), PLANET, column, dt, 1)


def test_a_tracer_that_a_process_spoils_is_named_with_the_step():
    model, config, column, dt = box("slice")
    state = promises.with_tracers(model, promises.ratios(model))

    def processes(state, t, *args):
        return S.Sources.zero(state)._replace(tracers=(0., np.nan if t > 1.5 * dt else 0., 0.))

    with pytest.raises(FloatingPointError, match="^step 4: .*tracer"):
        run(state, config, PLANET, column, dt, 6, processes=processes, check_every=2)


def test_run_takes_a_list_of_tracers_and_none():
    model, config, column, dt = box("slice")
    fields = [model.state.mass, 2 * model.state.mass]
    result = run(model.state._replace(tracers=fields), config, PLANET, column, dt, 2, save_every=1)
    assert result.state.tracers.shape == (2, *config.shape)
    assert result.snapshots.tracers.shape == (2, 2, *config.shape)
    for nothing in ((), [], np.zeros(0)):
        assert run(model.state._replace(tracers=nothing), config, PLANET, column, dt, 2).state.tracers == ()


@pytest.mark.parametrize("wrong", ({"tracer_limiter": "positive"}, {"tracer_limiter": ("monotone", None)},
                                   {"tracer_positive": 1}))
def test_options_that_the_box_does_not_have_are_refused(wrong):
    with pytest.raises(ValueError, match=next(iter(wrong))):
        DycoreConfig((4, 1, 6), 2e3, **wrong)


def test_the_ratio_to_dry_air_is_public():
    model, _, _, _ = box("slice")
    state = model.state._replace(tracers=(model.state.mass - model.state.water[0])[None])
    np.testing.assert_allclose(dycore.per_dry_air(state), 1., rtol=1e-14)
