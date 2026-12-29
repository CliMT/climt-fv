"""``Transport``, which says how a field is carried, and the old names of the configurations."""

import copy
import functools
import inspect
import pickle
import re
import warnings
from dataclasses import InitVar, dataclass, replace

import numpy as np
import pytest

from climt_fv import BOUNDED, SMOOTH, UNLIMITED, Transport, benard
from climt_fv._transport_options import Allowed, OldName, settle
from climt_fv.dycore import DycoreConfig, tendency
from climt_fv.dycore import sphere as hydrostatic
from climt_fv.dycore.cases import slice as slice_cases
from climt_fv.dycore.cases import sphere as sphere_cases
from climt_fv.dycore.energy import slopes
from climt_fv.dycore.motion import motion_and_parts
from climt_fv.planet import Planet
from climt_fv.shallow_water import SWParams
from climt_fv.shallow_water import cases as shallow_cases
from climt_fv.shallow_water import sphere as shallow_sphere
from tests import benard_tracer_helpers, dycore_sphere_helpers, sphere_helpers, tracer_promises
from tests.benard_helpers import random_state
from tests.dycore_helpers import rough_state

PLANET = Planet.earth()
LIMITERS = (None, "monotone", "colella_sekora")


def _scheme(fields, value):
    return {name: replace(how, scheme=value) for name, how in fields.items()}


def _limiter(fields, value):
    return {**fields, "entropy": replace(fields["entropy"], limiter=value)}


@dataclass(frozen=True)
class Toy:
    scheme: InitVar[str] = OldName("scheme", "config.entropy.scheme, config.water.scheme")
    limiter: InitVar[str] = OldName("limiter", "config.entropy.limiter")
    entropy: Transport = None
    water: Transport = None

    def __post_init__(self, scheme, limiter):
        settle(self, {"entropy": SMOOTH, "water": BOUNDED},
               {"entropy": Allowed(("upwind3", "upwind5", "centred2"), LIMITERS, False, "entropy has either sign"),
                "water": Allowed(("upwind3", "upwind5", "centred2"), LIMITERS, True)},
               {"scheme": (scheme, _scheme), "limiter": (limiter, _limiter)})


def test_a_transport_is_hashable_and_names_what_it_refuses():
    assert hash(Transport()) == hash(BOUNDED) and Transport() == BOUNDED
    for wrong, words in ((dict(scheme="upwind7"), "scheme must be one of"), (dict(scheme="weno5js"), "eps.*weno5z"),
                         (dict(limiter="lin"), "limiter must be one of"), (dict(positive=1), "positive must be True"),
                         (dict(scheme=["upwind3"]), "scheme must be one of")):
        with pytest.raises(ValueError, match=words):
            Transport(**wrong)


@pytest.mark.parametrize("text", ["Transport()", "Transport('upwind5')", "Transport('upwind3', None)",
                                  "Transport(positive=True)", "Transport('upwind3', None, positive=True)"])
def test_a_transport_prints_the_shortest_call_that_makes_it(text):
    assert repr(eval(text)) == text


def test_new_names_give_no_warning_and_keep_the_defaults():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Toy() == Toy(entropy=SMOOTH, water=BOUNDED)
        config = Toy(water=UNLIMITED)
        assert (config.entropy, config.water) == (SMOOTH, UNLIMITED)
        assert replace(config, entropy=UNLIMITED).water == UNLIMITED
        assert hash(replace(config)) == hash(config)


def test_an_old_name_edits_and_warns_with_the_new_line():
    with pytest.warns(DeprecationWarning, match=r"entropy=Transport\('upwind5', 'colella_sekora'\)") as caught:
        old = Toy(scheme="upwind5")
    assert old == Toy(entropy=Transport("upwind5", "colella_sekora"), water=Transport("upwind5"))
    assert len(caught) == 1 and caught[0].filename == __file__


def test_replace_with_an_old_name_keeps_the_rest_and_warns_here():
    config = Toy(entropy=UNLIMITED, water=Transport("upwind5", positive=True))
    with pytest.warns(DeprecationWarning) as caught:
        assert replace(config, scheme="centred2").water == Transport("centred2", positive=True)
    assert caught[0].filename == __file__


def test_an_old_name_that_changes_nothing_says_to_leave_it_out():
    with pytest.warns(DeprecationWarning, match="changes nothing here, so leave it out"):
        assert Toy(limiter="colella_sekora") == Toy()


@pytest.mark.parametrize("make, old", [
    (lambda: Toy(entropy=Transport("upwind5", "colella_sekora"), water=Transport("upwind5", None)),
     dict(scheme="upwind3")),
    (lambda: Toy(entropy=UNLIMITED, water=UNLIMITED), dict(limiter="colella_sekora")),
    (lambda: SWParams(tracers=SMOOTH), dict(tracer_limiter="monotone")),
    (lambda: hydrostatic.SphereConfig(4, 8, water=UNLIMITED), dict(limiter=(None, "monotone")))])
def test_the_line_of_the_warning_does_what_the_old_name_did(make, old):
    """Also where the old name leads back to the default."""
    config = make()
    with pytest.warns(DeprecationWarning) as caught:
        wanted = replace(config, **old)
    line = re.search(r"\(\.\.\., (.*)\) with", str(caught[0].message)).group(1)
    assert wanted != config and eval(f"replace(config, {line})") == wanted


def test_an_old_name_beside_a_new_one_is_refused():
    with pytest.raises(ValueError, match="scheme.*water"):
        Toy(water=BOUNDED, scheme="upwind5")


def test_an_old_name_cannot_be_read():
    """Handed to another configuration its value would count as not given, and the defaults would come in silence."""
    config = Toy(entropy=UNLIMITED, water=UNLIMITED)
    for read in (lambda: config.limiter, lambda: config.limiter is None, lambda: Toy(limiter=config.limiter)):
        with pytest.raises(AttributeError, match="limiter is an old name.*config.entropy.limiter"):
            read()
    assert not hasattr(config, "limiter")


def test_a_configuration_with_old_names_can_be_copied():
    @dataclass(frozen=True)
    class More(Toy):
        extra: int = 1

    config = SWParams(tracers=SMOOTH)
    for same in (copy.copy(config), copy.deepcopy(config), pickle.loads(pickle.dumps(config)), replace(config)):
        assert same == config and hash(same) == hash(config)
    assert replace(More(water=UNLIMITED), extra=2) == More(water=UNLIMITED, extra=2)
    assert inspect.signature(SWParams) == inspect.signature(SWParams)


def test_a_field_refuses_what_its_model_cannot_do():
    for wrong, words in ((dict(entropy=replace(SMOOTH, positive=True)), "entropy.*positive.*either sign"),
                         (dict(water=Transport("centred6")), "water.*centred6.*upwind3"),
                         (dict(water=Transport("upwind3", "positive")), "water.*'positive'.*monotone"),
                         (dict(water="monotone"), "water must be a .*Transport")):
        with pytest.raises(ValueError, match=words):
            Toy(**wrong)


# ------------------------------------------------------------------ the compressible box

BOX = (6, 1, 8), 2e3


@pytest.mark.parametrize("old, new", [
    (dict(scalar_scheme="upwind5"), dict(entropy=Transport("upwind5", "colella_sekora"), water=Transport("upwind5"),
                                         tracers=Transport("upwind5"))),
    (dict(momentum_scheme="centred2"), dict(momentum=Transport("centred2", None))),
    (dict(limiter=None), dict(entropy=UNLIMITED, water=UNLIMITED)),
    (dict(limiter="monotone"), dict(entropy=BOUNDED)),
    (dict(limiter=[None, "monotone"]), dict(entropy=UNLIMITED)),
    (dict(tracer_limiter=None, tracer_positive=True), dict(tracers=Transport("upwind3", None, positive=True)))])
def test_old_names_of_the_box_are_the_new_ones(old, new):
    with pytest.warns(DeprecationWarning):
        assert DycoreConfig(*BOX, **old) == DycoreConfig(*BOX, **new)


@pytest.mark.parametrize("wrong, words", (
    (dict(entropy=replace(SMOOTH, positive=True)), "entropy.*positive"),
    (dict(water=replace(BOUNDED, positive=True)), "water.*the box cannot cut water yet"),
    (dict(momentum=replace(UNLIMITED, positive=True)), "momentum.*positive"),
    (dict(momentum=BOUNDED), "momentum.*limiter"),
    (dict(tracers=Transport("upwind3", "positive")), "tracers.*limiter")))
def test_the_box_refuses_what_it_cannot_do(wrong, words):
    with pytest.raises(ValueError, match=words):
        DycoreConfig(*BOX, **wrong)


def test_the_box_keeps_its_choices_when_something_else_is_replaced():
    config = DycoreConfig(*BOX, entropy=UNLIMITED, water=Transport("upwind5"), momentum=Transport("centred2", None),
                          tracers=replace(BOUNDED, positive=True))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other = replace(config, hydrostatic=True)
    assert other != config and replace(other, hydrostatic=False) == config


def test_each_field_of_the_box_has_its_own_scheme():
    """Each moves as in a run where all have its choice. Entropy also gets the heat, which depends on all, so what the
    transport alone does is compared."""
    choices = dict(entropy=Transport("upwind5", None), water=Transport("centred4"),
                   tracers=Transport("upwind1", "colella_sekora"))
    state, column = rough_state(DycoreConfig(*BOX), PLANET, 2)
    tracers = np.random.default_rng(1).random((2, *BOX[0])) * state.mass

    def moved(**options):
        config = DycoreConfig(*BOX, **options)
        slope = slopes(state, config, PLANET, column)
        parts = motion_and_parts(state, slope, 0 * state.mass, config, PLANET, column)[2]
        rates = tendency(state._replace(tracers=tracers), config, PLANET, column)[0].tracers
        return parts.carried[0].rate, np.stack([c.rate for c in parts.carried[1:]]), rates

    mixed = moved(**choices)
    for n, how in enumerate(choices.values()):
        np.testing.assert_array_equal(mixed[n], moved(**dict.fromkeys(choices, how))[n])
        assert not np.array_equal(mixed[n], moved()[n])


# ------------------------------------------------------------------ the Boussinesq box


@pytest.mark.parametrize("old, new", [
    (dict(scalar_scheme="upwind5"), dict(b=Transport("upwind5", None), q=Transport("upwind5", None),
                                         tracers=Transport("upwind5"))),
    (dict(momentum_scheme="centred2"), dict(momentum=Transport("centred2", None))),
    (dict(limiter="monotone"), dict(b=BOUNDED, q=BOUNDED)),
    (dict(limiter="positive"), dict(b=UNLIMITED, q=Transport("upwind3", "positive"))),
    (dict(tracer_limiter="positive", tracer_positive=True), dict(tracers=Transport("upwind3", "positive",
                                                                                   positive=True)))])
def test_old_names_of_the_boussinesq_box_are_the_new_ones(old, new):
    with pytest.warns(DeprecationWarning):
        assert benard.BoussinesqConfig((6, 4, 6), **old) == benard.BoussinesqConfig((6, 4, 6), **new)


@pytest.mark.parametrize("wrong, words", (
    (dict(b=Transport("upwind3", "positive")), "b=.*limiter 'positive'"),
    (dict(b=replace(UNLIMITED, positive=True)), "b cannot have positive=True"),
    (dict(q=replace(BOUNDED, positive=True)), "q cannot have positive=True.*limiter"),
    (dict(momentum=SMOOTH), "momentum=.*limiter")))
def test_the_boussinesq_box_refuses_what_it_cannot_do(wrong, words):
    with pytest.raises(ValueError, match=words):
        benard.BoussinesqConfig((6, 4, 6), **wrong)


@pytest.mark.parametrize("check", (tracer_promises.uniform, tracer_promises.conserved))
def test_the_boussinesq_box_moves_smooth_tracers(check):
    check(benard_tracer_helpers.model(), limiter="colella_sekora")


def test_the_boussinesq_box_moves_smooth_buoyancy_and_vapour():
    """"colella_sekora" is new there: it must change the rates, and leave the mean of both to the plates."""
    how = dict(b=SMOOTH, q=SMOOTH)
    config = replace(benard_tracer_helpers.CONFIG, moist=True)
    params = benard_tracer_helpers.PARAMS._replace(q_lower=1., tau=np.inf, gamma=0.)
    state = random_state(config)._replace(q=np.random.default_rng(3).random(config.shape))
    free, smooth = (benard.tendency(state, c, params) for c in (config, replace(config, **how)))
    for name in how:
        a, b = getattr(free, name), getattr(smooth, name)
        assert np.abs(a - b).max() > 1e-3 * np.abs(a).max()
        np.testing.assert_allclose(b.mean(), a.mean(), rtol=0, atol=1e-13 * np.abs(a).max())


def test_the_strictest_scheme_in_use_sets_the_step_of_the_boussinesq_box():
    params = benard.BoussinesqParams(ra=1e9)

    def longest(**options):
        return benard.max_stable_dt(benard.BoussinesqConfig((8, 6, 10), **options), params, speed=4.)

    strict = longest(**dict.fromkeys(("b", "momentum"), Transport("centred6", None)), tracers=Transport("centred6"))
    assert strict < longest()
    for name in ("b", "momentum", "tracers"):
        assert longest(**{name: Transport("centred6", None)}) == strict
    assert longest(q=Transport("centred6", None)) == longest()                          # dry air has no q
    assert longest(q=Transport("centred6", None), moist=True) < longest(moist=True)


# ------------------------------------------------------------------ the shallow-water models

LAYERS = {"plane": SWParams, "sphere": functools.partial(shallow_sphere.SphereConfig, 8)}


@pytest.mark.parametrize("make", LAYERS.values(), ids=LAYERS)
@pytest.mark.parametrize("old, new", [
    (dict(scalar_scheme="upwind5"), Transport("upwind5")),
    (dict(tracer_limiter=None, tracer_positive=True), Transport("upwind3", None, positive=True))])
def test_old_names_of_shallow_water_are_the_new_ones(make, old, new):
    with pytest.warns(DeprecationWarning):
        config = make(**old)
    assert config == make(tracers=new) and config != make() == make(tracers=BOUNDED)
    with pytest.warns(DeprecationWarning):
        assert replace(config, tracer_limiter="colella_sekora").tracers == replace(new, limiter="colella_sekora")


@pytest.mark.parametrize("make", LAYERS.values(), ids=LAYERS)
def test_shallow_water_refuses_a_limiter_that_it_does_not_know(make):
    with pytest.raises(ValueError, match="tracers=.*limiter 'positive'"):
        make(tracers=Transport("upwind3", "positive"))


def test_the_scheme_of_the_tracers_sets_the_step_on_the_sphere_only_if_there_are_any():
    """The wind is so fast that the waves count little, and the limit of the tracers does."""
    config, state, _ = sphere_helpers.random_state(10, 16, wind=3000.)
    strict = replace(config, tracers=Transport("centred6"))

    def longest(config, state):
        return shallow_sphere.max_stable_dt(state, config, sphere_helpers.PLANET)

    assert longest(strict, state) == longest(config, state)
    state = state._replace(tracers=state.h[None])
    assert longest(strict, state) < .8 * longest(config, state)


# ------------------------------------------------------------------ the hydrostatic sphere

WATERTIGHT = replace(BOUNDED, positive=True)


@pytest.mark.parametrize("old, new", [
    (dict(scalar_scheme="upwind5"), dict(entropy=Transport("upwind5", None), water=Transport("upwind5", positive=True),
                                         tracers=Transport("upwind5"))),
    (dict(limiter=None), dict(water=UNLIMITED)),
    (dict(limiter="monotone"), dict(entropy=BOUNDED, water=WATERTIGHT)),
    (dict(limiter=("colella_sekora", None)), dict(entropy=SMOOTH, water=UNLIMITED)),
    (dict(tracer_limiter="colella_sekora", tracer_positive=True), dict(tracers=replace(SMOOTH, positive=True)))])
def test_old_names_of_the_hydrostatic_sphere_are_the_new_ones(old, new):
    with pytest.warns(DeprecationWarning):
        assert hydrostatic.SphereConfig(4, 8, **old) == hydrostatic.SphereConfig(4, 8, **new)


def test_the_old_limiter_of_the_sphere_switches_the_cut_of_the_waters():
    config = hydrostatic.SphereConfig(4, 8)
    assert config.water == WATERTIGHT
    with pytest.warns(DeprecationWarning):
        free = replace(config, limiter=None)
        assert free.water == UNLIMITED and replace(free, limiter=(None, "monotone")) == config


def test_the_sphere_refuses_what_it_cannot_do():
    for wrong, words in ((dict(entropy=replace(UNLIMITED, positive=True)), "entropy cannot have positive=True"),
                         (dict(water=Transport("upwind3", "positive")), "water=.*limiter 'positive'.*")):
        with pytest.raises(ValueError, match=words):
            hydrostatic.SphereConfig(4, 8, **wrong)


def test_a_case_warns_where_it_is_called():
    with pytest.warns(DeprecationWarning) as caught:
        sphere_cases.held_suarez(8, 6, columns=12, limiter=None)
    assert [warning.filename for warning in caught] == [__file__]


@pytest.mark.parametrize("polar_filter", hydrostatic.POLAR_FILTERS)
def test_the_cut_keeps_water_positive_without_a_limiter(polar_filter):
    """Two waters with dry cells. The energy closes with the flows as they are cut."""
    config, state, column = dycore_sphere_helpers.random_state(
        levels=6, rows=12, columns=24, wind=15., water=2, polar_filter=polar_filter)
    config = replace(config, water=UNLIMITED)
    dry = np.random.default_rng(4).random((2, *config.shape)) < .5
    start = state._replace(water=tuple(np.where(d, 0., w) for d, w in zip(dry, state.water)))
    planet = dycore_sphere_helpers.PLANET
    dt = hydrostatic.max_stable_dt(start, config, planet, column)

    def lowest(config):
        state, least = start, 0.
        for _ in range(20):
            state = hydrostatic.step(state, config, planet, column, dt)[0]
            least = min(least, *(w.min() for w in state.water))
        return least

    cut = replace(config, water=replace(UNLIMITED, positive=True))
    assert lowest(config) < 0 and lowest(cut) >= 0
    room = tuple(w / dt for w in start.water)
    rates, free = (hydrostatic.tendency(start, c, planet, column, room=room)[0] for c in (cut, config))
    assert not np.array_equal(rates.water[0], free.water[0])
    whole, size = dycore_sphere_helpers.energy_rate(start, rates, cut, column)
    assert abs(whole) < 1e-13 * size


def test_the_strictest_scheme_in_use_sets_the_step_of_the_sphere():
    """The wind is so fast that the scheme's own limit counts."""
    config, state, column = dycore_sphere_helpers.random_state(wind=3000., water=1)
    planet, strict = dycore_sphere_helpers.PLANET, Transport("centred6", None)

    def longest(state, **options):
        return hydrostatic.max_stable_dt(state, replace(config, **options), planet, column)

    dry = state._replace(water=())
    assert longest(dry, entropy=strict) < .9 * longest(dry)
    assert longest(state, water=strict) == longest(state, entropy=strict) < longest(state)
    assert longest(dry, water=strict) == longest(dry) == longest(dry, tracers=strict)
    assert longest(dry._replace(tracers=state.mass[None]), tracers=strict) == longest(dry, entropy=strict)


# ------------------------------------------------------------------ a choice for each tracer

CONFIGS = {"box": functools.partial(DycoreConfig, (6, 5, 6), 2e3), "between plates":
           functools.partial(benard.BoussinesqConfig, (6, 4, 6)), "hydrostatic sphere":
           functools.partial(hydrostatic.SphereConfig, 4, 8), **LAYERS}


@pytest.mark.parametrize("make", CONFIGS.values(), ids=CONFIGS)
def test_tracers_can_have_a_choice_each(make):
    config = make(tracers=[SMOOTH, UNLIMITED])
    assert config.tracers == (SMOOTH, UNLIMITED) and hash(config) == hash(make(tracers=(SMOOTH, UNLIMITED)))
    with pytest.warns(DeprecationWarning):
        assert replace(config, tracer_positive=True).tracers == tuple(
            replace(how, positive=True) for how in config.tracers)
    with pytest.raises(ValueError, match=r"tracers\[1\] must be a climt_fv.transport.Transport, got 'upwind3'"):
        make(tracers=(SMOOTH, "upwind3"))


def test_only_tracers_can_have_a_choice_each():
    with pytest.raises(ValueError, match=r"tracers\[1\]=.*the limiter 'positive' is not for tracers\[1\]"):
        DycoreConfig((6, 5, 6), 2e3, tracers=(SMOOTH, Transport("upwind3", "positive")))
    with pytest.raises(ValueError, match="water must be a climt_fv.transport.Transport, got \\("):
        DycoreConfig((6, 5, 6), 2e3, water=(BOUNDED, BOUNDED))


# ------------------------------------------------------------------ the library itself

A_CLOUD = benard.physics.Cloud(lambda air, planet, params: air, lambda air, params: None)
CASES = {
    "rolls": lambda: benard.cases.rolls(2e3, levels=4),
    "box": lambda: benard.cases.box(1e4, cells=4),
    "rainy": lambda: benard.cases.rainy(1e4, .1, levels=4),
    "compressible_box": lambda: benard.cases.compressible_box(cells=(6, 1, 8)),
    "thin_layer": lambda: benard.cases.thin_layer(2e3, cells=4),
    "pauluis_held": lambda: benard.cases.pauluis_held("full", columns=4, levels=10),
    "moist_bubble": lambda: benard.cases.moist_bubble(A_CLOUD, cells=(6, 1, 8)),
    "wave": lambda: slice_cases.wave(4), "hill": lambda: slice_cases.hill(4),
    "density_current": lambda: slice_cases.density_current(800.), "bubble": lambda: slice_cases.bubble(1e3),
    **{f"sphere {case.__name__}": functools.partial(case, 8, 6, columns=8) for case in (
        sphere_cases.baroclinic_wave, sphere_cases.held_suarez, sphere_cases.mountain, sphere_cases.tropical_cyclone)},
    **{f"shallow {case.__name__}": functools.partial(case, 8) for case in (
        shallow_cases.steady_flow, shallow_cases.mountain, shallow_cases.rossby_haurwitz, shallow_cases.jet,
        shallow_cases.noise)}}


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("case", CASES)
def test_the_library_uses_no_old_names(case):
    CASES[case]()
