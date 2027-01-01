"""Imports point down: core imports nothing above it, models import core, apps import core, models and the public
``__init__`` of other apps. The files are parsed, never imported."""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "climt_fv"

# Names not written yet are listed too, with the layer their code belongs to.
LAYERS = {
    **dict.fromkeys(["_xp", "reconstruct", "limiters", "flux", "transport", "_transport_options", "integrate", "grids",
                     "stencil", "positivity", "latlon_transport", "tridiagonal", "diffusion", "tracers", "air_column",
                     "layers", "_compiled", "_air_column_numba", "_layers_numba", "settling"], "core"),
    **dict.fromkeys(["driver", "cgrid", "momentum", "elliptic", "filters", "planet",
                    "angular_momentum"], "models"),
    **dict.fromkeys(["shallow_water", "lcs", "benard", "dycore"], "apps"),
}


def _is_module(name):
    """Whether the absolute dotted ``name`` is a module or subpackage of climt_fv."""
    parts = name.split(".")[1:]
    if len(parts) == 1 and parts[0] in LAYERS:
        return True
    # Compared with the directory listing, since is_dir() and is_file() ignore case on some filesystems.
    parent = PACKAGE
    for part in parts:
        if not parent.is_dir() or part not in {p.stem for p in parent.iterdir() if p.is_dir() or p.suffix == ".py"}:
            return False
        parent = parent / part
    return True


def _imports(path):
    """The absolute ``climt_fv…`` module paths that the file at ``path`` imports, wherever the import statement is.

    ``from M import X`` gives ``M.X`` if that is a module, and ``M`` otherwise.
    """
    parts = path.with_suffix("").parts
    package = parts[len(parts) - 1 - parts[::-1].index("climt_fv"):-1]
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[:len(package) - node.level + 1]) if node.level else []
            module = ".".join(base + ([node.module] if node.module else []))
            for alias in node.names:
                child = f"{module}.{alias.name}"
                found.add(child if module.split(".")[0] == "climt_fv" and _is_module(child) else module)
    return {name for name in found if name.split(".")[0] == "climt_fv"}


def _top(name):
    """The top-level module or subpackage of climt_fv that ``name`` lies in; None for the package itself."""
    parts = name.split(".")
    return parts[1] if len(parts) > 1 else None


def _edges(layer):
    """(file, its top-level name, imported module) for every climt_fv import of every file in ``layer``."""
    for path in sorted(PACKAGE.rglob("*.py")):
        own = path.relative_to(PACKAGE).with_suffix("").parts[0]
        if LAYERS.get(own) == layer:
            for name in sorted(_imports(path)):
                yield path.relative_to(PACKAGE.parent).as_posix(), own, name


def _upward(layer, forbidden):
    return [f"{file} imports {name}" for file, _, name in _edges(layer) if LAYERS.get(_top(name)) in forbidden]


def test_core_imports_only_core():
    assert not _upward("core", {"models", "apps"})


def test_models_import_no_apps():
    assert not _upward("models", {"apps"})


def test_apps_import_other_apps_publicly():
    private = [f"{file} imports {name}" for file, own, name in _edges("apps")
               if LAYERS.get(_top(name)) == "apps" and _top(name) != own and name != f"climt_fv.{_top(name)}"]
    assert not private


def test_every_module_has_a_layer():
    names = {path.relative_to(PACKAGE).with_suffix("").parts[0] for path in PACKAGE.rglob("*.py")}
    unknown = sorted(names - set(LAYERS) - {"__init__"})
    assert not unknown, f"add {unknown} to LAYERS in tests/test_layers.py"


def test_package_init_imports_core_only():
    above = [name for name in _imports(PACKAGE / "__init__.py")
             if _top(name) is not None and LAYERS.get(_top(name)) != "core"]
    assert not above


def test_one_run_loop():
    """``lax.scan`` appears in the shared run loop, and in the tridiagonal solve and the fall of rain, whose sweeps run
    over levels and not over time."""
    users = {path.relative_to(PACKAGE.parent).as_posix() for path in PACKAGE.rglob("*.py")
             for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if (isinstance(node, ast.Attribute) and node.attr == "scan")
             or (isinstance(node, ast.Name) and node.id == "scan")}
    assert users == {"climt_fv/driver.py", "climt_fv/settling.py", "climt_fv/tridiagonal.py"}


def test_import_parser(tmp_path):
    source = """\
import os
import climt_fv.flux
import climt_fv.grids.latlon as latlon
from climt_fv.lcs.domain import Domain
from climt_fv.lcs import Domain
from climt_fv import transport, HALO
from climt_fv import driver
from climt_fv.shallow_water import params
from . import waves
from .domain import Mode
from .. import cgrid
from ..planet import EARTH


def late():
    from climt_fv.limiters import apply_limiter
"""
    path = tmp_path / "climt_fv" / "lcs" / "sample.py"
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    assert _imports(path) == {
        "climt_fv", "climt_fv.flux", "climt_fv.grids.latlon", "climt_fv.lcs", "climt_fv.lcs.domain",
        "climt_fv.transport", "climt_fv.driver", "climt_fv.shallow_water.params", "climt_fv.lcs.waves",
        "climt_fv.cgrid", "climt_fv.planet", "climt_fv.limiters",
    }
