"""Outputs of the shallow-water core, C-grid operators, LCS driver, RK3
integrators, the dycore and the compressible Bénard box against the fixtures in ``tests/golden`` (made by
``tests.golden.make_golden``), to 1e-12 of each field's maximum."""

import numpy as np
import pytest

from tests.golden import make_golden


def _load(name):
    """The fixture's arrays, without its ``commit`` entry."""
    with np.load(make_golden.HERE / f"{name}.npz") as data:
        return {key: data[key] for key in data.files if key != "commit"}


def _check(new, old):
    assert sorted(new) == sorted(old)
    for key in old:
        np.testing.assert_allclose(new[key], old[key], rtol=0, atol=1e-12 * np.max(np.abs(old[key])),
                                   err_msg=key)


@pytest.fixture(scope="module")
def sw_outputs():
    return make_golden.shallow_water()


@pytest.mark.parametrize("case", list(make_golden.SW_CASES))
def test_sw_golden(case, sw_outputs):
    prefix = f"{case}."
    old = {k: v for k, v in _load("shallow_water").items() if k.startswith(prefix)}
    assert old
    _check({k: v for k, v in sw_outputs.items() if k.startswith(prefix)}, old)


def test_operators_golden():
    _check(make_golden.operators(), _load("operators"))


def test_lcs_golden():
    _check(make_golden.lcs(), _load("lcs"))


def test_integrators_golden():
    _check(make_golden.integrators(), _load("integrators"))


def test_dycore_golden():
    _check(make_golden.dycore(), _load("dycore"))


def test_benard_box_golden():
    _check(make_golden.benard_box(), _load("benard_box"))


@pytest.mark.parametrize("name", sorted(path.stem for path in make_golden.HERE.glob("*.npz")))
def test_fixtures_are_float64(name):
    for key, value in _load(name).items():
        assert value.dtype == np.float64, key
