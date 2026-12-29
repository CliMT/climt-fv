"""The names that climt_fv.dycore exports."""

import climt_fv.dycore as dycore

NAMES = ["DycoreConfig", "DycoreState", "Column", "Planet", "Sources", "Forces", "tendency", "step",
         "step_with_forces", "run", "max_stable_dt", "totals", "per_dry_air", "balanced_heights", "namespace",
         "ahead", "behind", "energy", "moist", "sources", "thermo", "cases"]


def test_the_public_names_exist_and_are_listed():
    assert sorted(dycore.__all__) == sorted(NAMES)
    for name in NAMES:
        assert hasattr(dycore, name), name
    assert dycore.__experimental__
