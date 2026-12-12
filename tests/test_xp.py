import collections

import numpy as np

from climt_fv._xp import namespace, tree_map


def test_namespace_numpy():
    assert namespace(np.zeros(2)) is np and namespace() is np


def test_tree_map_preserves_structure():
    P = collections.namedtuple("P", "a b")
    out = tree_map(lambda x, y: x + y, {"k": (np.ones(2), P(1.0, np.zeros(1)))},
                   {"k": (np.ones(2), P(2.0, np.ones(1)))})
    assert isinstance(out["k"][1], P) and out["k"][1].a == 3.0
