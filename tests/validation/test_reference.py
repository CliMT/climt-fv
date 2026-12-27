import pytest

from validation.reference import REFERENCE_DIR, Bar, judge, load_bars

HEADER = "suite,test,quantity,resolution_deg,cn,variant,time,value,better,tolerance,source\n"
ROW = "1,1a,l2,1.0,1.2,sp,T,2.659e-2,lower,rel:1e-3,conv-CAM-FV-sp-gs-cfl1.2.dat col2"


def test_vendored_files_present():
    lz = REFERENCE_DIR / "lauritzen2014"
    assert len(list((lz / "conv/data").glob("conv-CAM-FV-*.dat"))) == 3
    assert len(list((lz / "lf/data").glob("lf-camfv-*.dat"))) == 9
    assert len(list((lz / "scatter/data").glob("mix-CAM-FV-*.dat"))) == 4
    assert len(list((lz / "contour/data").glob("rough-CAM-FV-*.nc"))) == 8
    assert (lz / "histogram/all.txt").is_file()
    total = sum(p.stat().st_size for p in REFERENCE_DIR.rglob("*") if p.is_file())
    assert total < 10 * 1024 * 1024


def _write(tmp_path, row):
    p = tmp_path / "bars.csv"
    p.write_text(HEADER + row + "\n")
    return p


def test_load_bars_parses_row(tmp_path):
    bars = load_bars(_write(tmp_path, ROW))
    assert len(bars) == 1
    assert isinstance(bars[0], Bar)
    assert bars[0].value == 2.659e-2
    assert bars[0].cn == 1.2


@pytest.mark.parametrize("row", [
    ROW.replace("lower", "sideways"),
    ROW.replace("rel:1e-3", "factor:1.0"),
    ROW.replace("2.659e-2", "nan"),
    ROW.replace("conv-CAM-FV-sp-gs-cfl1.2.dat col2", ""),
])
def test_load_bars_rejects_malformed(tmp_path, row):
    with pytest.raises(ValueError):
        load_bars(_write(tmp_path, row))


def _bar(value, better, tolerance="rel:1e-3"):
    return Bar("1", "1a", "l2", 1.0, None, "sp", "T", value, better, tolerance, "src")


@pytest.mark.parametrize("bar,ours,expected", [
    (_bar(1.0, "lower"), 1.0005, "pass"),
    (_bar(1.0, "lower"), 1.002, "fail"),
    (_bar(-0.13, "magnitude"), 0.12, "pass"),
    (_bar(-0.13, "magnitude"), -0.14, "fail"),
    (_bar(0.0, "zero"), 1e-15, "pass"),
    (_bar(0.0, "zero"), 1e-13, "fail"),
    (_bar(89.46, "toward100"), 95.0, "pass"),
    (_bar(89.46, "toward100"), 80.0, "fail"),
    (_bar(89.46, "toward100"), 111.0, "fail"),
    (_bar(105.34, "toward100"), 100.0, "pass"),
    (_bar(105.34, "toward100"), 104.0, "pass"),
    (_bar(105.34, "toward100"), 94.0, "fail"),
    (_bar(0.033, "threshold"), 0.033, "pass"),
    (_bar(0.033, "threshold"), 0.0331, "fail"),
    (_bar(1e-3, "lower", "factor:1.25"), 7.9e-4, "pass"),
    (_bar(1e-3, "lower", "factor:1.25"), 1.1e-3, "inconclusive"),
    (_bar(1e-3, "lower", "factor:1.25"), 1.3e-3, "fail"),
])
def test_judge_rules(bar, ours, expected):
    assert judge(ours, bar) == expected


def test_a_bar_of_exactly_100_allows_for_rounding():
    """CAM-FV keeps the whole area above the lowest threshold in one run: a relative tolerance of its error is 0."""
    bar = next(b for b in load_bars() if b.better == "toward100" and b.value == 100.0)
    assert [judge(x, bar) for x in (100.0, 100.0 - 5e-14, 100.0 + 5e-14)] == ["pass"] * 3
    assert [judge(x, bar) for x in (100.0 - 1e-9, 100.0 + 1e-9)] == ["fail"] * 2
