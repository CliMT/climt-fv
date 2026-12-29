"""``Transport``, which says how a field is carried, and the old names of the configurations."""

import warnings
from dataclasses import InitVar, dataclass, replace

import numpy as np
import pytest

from climt_fv import BOUNDED, SMOOTH, UNLIMITED, Transport
from climt_fv._transport_options import Allowed, OldName, settle
from climt_fv.dycore import DycoreConfig, tendency
from climt_fv.dycore.energy import slopes
from climt_fv.dycore.motion import motion_and_parts
from climt_fv.planet import Planet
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


def test_an_old_name_with_its_default_says_to_leave_it_out():
    with pytest.warns(DeprecationWarning, match="leave .*limiter.* out"):
        assert Toy(limiter="colella_sekora") == Toy()


def test_an_old_name_beside_a_new_one_is_refused():
    with pytest.raises(ValueError, match="scheme.*water"):
        Toy(water=BOUNDED, scheme="upwind5")


def test_reading_an_old_name_does_not_pass_for_a_value():
    old = Toy().limiter
    for read in (lambda: old == "monotone", lambda: bool(old), lambda: tuple(old), lambda: {"monotone": 1}[old]):
        with pytest.raises(TypeError, match="config.entropy"):
            read()
    assert "config.entropy" in str(old)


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
