"""Three steps of every model with tracers against ``tests/golden/transport.npz``, made before ``Transport``, to 1e-12
of each field's maximum."""

import numpy as np
import pytest

from tests.golden.make_transport import CASES, FILE

pytestmark = pytest.mark.filterwarnings("ignore:.*Transport:DeprecationWarning")


@pytest.mark.parametrize("case", CASES)
def test_the_old_options_give_what_they_gave(case):
    new = CASES[case]()
    with np.load(FILE) as data:
        old = {key.removeprefix(f"{case}."): data[key] for key in data.files if key.startswith(f"{case}.")}
    assert sorted(new) == sorted(old)
    for name, value in old.items():
        np.testing.assert_allclose(new[name], value, rtol=0, atol=1e-12 * np.max(np.abs(value)), err_msg=name)
