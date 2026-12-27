import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_import_loads_no_jax_scipy_numba():
    code = ("import climt_fv, climt_fv.cgrid, climt_fv.driver, climt_fv.filters, "
            "climt_fv.planet, climt_fv.tridiagonal, climt_fv.diffusion, climt_fv.air_column, "
            "climt_fv.tracers, climt_fv.dycore, "
            "climt_fv.shallow_water.sphere, climt_fv.dycore.sphere, climt_fv.dycore.cases.sphere, "
            "climt_fv.dycore.cases.simple_physics, sys; "
            "print(sorted(m for m in ('jax','scipy','numba','validation','netCDF4','matplotlib') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code],
                         capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout.strip()
    assert out == "[]"


def test_wheel_is_pure_python(tmp_path):
    subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-deps",
                    "--no-build-isolation", "-w", str(tmp_path)], check=True, cwd=REPO_ROOT,
                   capture_output=True)
    assert [p.name for p in tmp_path.glob("climt_fv-*-py3-none-any.whl")]
