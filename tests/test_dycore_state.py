"""Diagnostics that read a state only."""

from collections import namedtuple

import numpy as np

from climt_fv.dycore.state import per_dry_air

State = namedtuple("State", "mass water tracers")


def test_per_dry_air_leaves_out_all_waters():
    rng = np.random.default_rng(0)
    mass, ratio = 100 + rng.random((3, 4, 5)), rng.random((2, 3, 4, 5))
    water = (.02 * mass, .003 * mass)
    dry = mass - water[0] - water[1]
    np.testing.assert_allclose(per_dry_air(State(mass, water, dry * ratio)), ratio, rtol=1e-14)
    np.testing.assert_allclose(per_dry_air(State(mass, (), mass * ratio)), ratio, rtol=1e-14)
    assert per_dry_air(State(mass, water, ())) == ()
