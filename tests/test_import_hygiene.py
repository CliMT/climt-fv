import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_import_loads_no_jax_scipy_numba():
    """Every module but the numba kernels, which ``climt_fv._compiled`` loads at the first call that can use them."""
    code = """
import importlib, pkgutil, sys
import climt_fv
kernels = {"climt_fv._air_column_numba", "climt_fv._layers_numba"}
names = {m.name for m in pkgutil.walk_packages(climt_fv.__path__, "climt_fv.")} - kernels
for name in sorted(names):
    importlib.import_module(name)
unwanted = "jax", "scipy", "numba", "validation", "netCDF4", "matplotlib", "climt", "sympl"
print(len(names), [m for m in unwanted if m in sys.modules])
"""
    count, found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                                  cwd=REPO_ROOT).stdout.strip().split(" ", 1)
    assert int(count) > 50 and found == "[]"


def test_wheel_is_pure_python(tmp_path):
    subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps",
                    "--no-build-isolation", "-w", str(tmp_path)], check=True, cwd=REPO_ROOT,
                   capture_output=True)
    assert [p.name for p in tmp_path.glob("climt_fv-*-py3-none-any.whl")]
