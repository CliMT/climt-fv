"""The mixing of an air column: climt's results, the budgets, and the same numbers from NumPy, numba and JAX."""

import subprocess
import sys

import numpy as np
import pytest

from climt_fv import Mixing, SurfaceEnd, _compiled, air_column, air_response, column_diffusion, mix_column
from tests.golden import make_air_column
from tests.golden.make_air_column import CONSTANTS, ENDS
from tests.test_diffusion import random_column
from tests.test_import_hygiene import REPO_ROOT

RD, G, EPS_V, CP, DT = (CONSTANTS[name] for name in ("Rd", "g", "eps_v", "cp", "dt"))
WANTED, GOT = {}, {}
with np.load(make_air_column.FILE) as _data:
    for _key in _data.files:
        (WANTED if _key.startswith("out.") else GOT)[_key.partition(".")[2]] = _data[_key]


@pytest.fixture(params=["numpy", "numba", pytest.param("jax", marks=pytest.mark.jax)])
def path(request, monkeypatch):
    """Converts arrays to those of the path, and makes sure that it is the one that runs."""
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        return jax.numpy.asarray
    if request.param == "numba":
        pytest.importorskip("numba")
        assert _compiled.kernels() is not None
    else:
        without_kernels(monkeypatch)
    return np.asarray


def without_kernels(monkeypatch):
    for module in ("air_column", "diffusion"):
        monkeypatch.setattr(sys.modules[f"climt_fv.{module}"], "kernels", lambda: None)


def golden(kind="exchange", ncol=80, convert=np.asarray, friction_heating=True):
    """The arguments of ``mix_column`` in the fixture; more than 80 columns repeat them."""
    x = {key: convert(np.resize(np.moveaxis(value, -1, 0), (ncol, *value.shape[:-1])).transpose(
        *range(1, value.ndim), 0) if value.ndim else value) for key, value in GOT.items() if key}
    ends = {"exchange": (SurfaceEnd(0., x["exchange"], x["surface_T"]), SurfaceEnd(0., x["exchange"], x["surface_q"]),
                         x["drag"]),
            "flux": (SurfaceEnd(x["sensible"]), SurfaceEnd(x["evaporation"]), x["drag"]),
            "none": (SurfaceEnd(), SurfaceEnd(), 0.)}
    heat_end, vapour_end, drag = ends[kind]
    return {**{name: x[name] for name in ("T", "q", "u", "v", "tracers")},
            "column": air_column(x["T"], x["q"], x["p"], x["p_int"], x["ps"], RD, G, EPS_V),
            "mixing": Mixing(*(x[name] for name in Mixing._fields)),
            "heat_end": heat_end, "vapour_end": vapour_end, "drag": drag, "cp": CP, "g": G, "dt": DT,
            "friction_heating": friction_heating}


def same(new, old, name="", rtol=1e-12):
    np.testing.assert_allclose(new, old, rtol=0, atol=rtol * np.max(np.abs(old)), err_msg=name)


def fields(result):
    return {name: value for name, value in result._asdict().items()}


@pytest.mark.parametrize("friction_heating", (True, False))
@pytest.mark.parametrize("kind", ENDS)
def test_golden(path, kind, friction_heating):
    mixed = fields(mix_column(**golden(kind, convert=path, friction_heating=friction_heating)))
    for name, value in mixed.items():
        old = WANTED.get(f"{kind}.{friction_heating}.{name}")
        same(value, WANTED[f"{kind}.True.{name}"] if old is None else old, name)


def test_golden_geometry_and_response(path):
    args = golden(convert=path)
    for name in ("z", "z_interface", "rho"):
        same(getattr(args["column"], name), WANTED[name], name)
    same(air_response(args["column"], args["mixing"].K_heat, DT), WANTED["response"])


def test_mass_and_coupling(path):
    column = golden(convert=path)["column"]
    same(column.mass, -np.diff(GOT["p_int"], axis=0) / G)
    same(column.coupling, G * WANTED["rho"]**2 / -np.diff(GOT["p"], axis=0))


@pytest.mark.parametrize("ncol", (1, 80, 3001))      # serial, parallel, and a last block that is not full
def test_a_tracer_feels_no_flux_but_its_own(path, ncol):
    args = golden(ncol=ncol, convert=path)
    mixed = mix_column(**args)
    column, K = args["column"], args["mixing"].K_scalar
    closed = path(np.zeros(column.z_interface.shape))
    for before, after in zip(args["tracers"], mixed.tracers, strict=True):
        alone, _ = column_diffusion(before, column.mass, column.coupling * K, closed, DT)
        np.testing.assert_allclose(after, alone, rtol=1e-13)


@pytest.mark.parametrize("ncol", (1, 80, 3001))
def test_columns_do_not_see_each_other(path, ncol):
    mixed, first = (fields(mix_column(**golden(ncol=m, convert=path))) for m in (ncol, 80))
    for name, value in mixed.items():
        repeated = np.asarray(first[name])[..., np.arange(ncol) % 80]
        np.testing.assert_allclose(value, repeated, rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("kind", ENDS)
def test_energy_closes_with_friction_heat(path, kind):
    """c_p T + g z + kinetic energy changes by the surface heat flux alone, and water by the evaporation."""
    args = golden(kind, convert=path)
    mixed, mass = mix_column(**args), np.asarray(args["column"].mass)

    def energy(T, u, v):
        return (mass * (CP * np.asarray(T) + 0.5 * (np.asarray(u)**2 + np.asarray(v)**2))).sum(axis=0)

    gained = (energy(mixed.T, mixed.u, mixed.v) - energy(args["T"], args["u"], args["v"])) / DT
    np.testing.assert_allclose(gained, mixed.sensible[0], rtol=0, atol=1e-7)       # of a content of 2e9 J m-2
    wetter = (mass * np.asarray(mixed.q - args["q"])).sum(axis=0) / DT
    np.testing.assert_allclose(wetter, mixed.vapour[0], rtol=0, atol=1e-15)
    if kind == "flux":
        np.testing.assert_allclose(mixed.sensible[0], GOT["sensible"], rtol=1e-12)
    for flux in (mixed.sensible, mixed.vapour, mixed.momentum_u, mixed.momentum_v):
        assert not np.any(np.asarray(flux[-1]))


def test_without_friction_heat_the_winds_energy_is_lost(path):
    args = golden("none", convert=path, friction_heating=False)
    mixed, mass = mix_column(**args), np.asarray(args["column"].mass)
    np.testing.assert_allclose((mass * np.asarray(mixed.T - args["T"])).sum(axis=0) * CP / DT, 0., atol=1e-7)


def test_the_response_is_that_of_the_mixing(path):
    """One more W m-2 at the ground warms the lowest layer by R / cp."""
    args = golden("flux", convert=path, friction_heating=False)
    more = {**args, "heat_end": SurfaceEnd(args["heat_end"].flux + 1000.)}
    warming = (mix_column(**more).T[0] - mix_column(**args).T[0]) / 1000.
    response = air_response(args["column"], args["mixing"].K_heat, DT)
    np.testing.assert_allclose(warming, response / CP, rtol=1e-9)


@pytest.mark.parametrize("tracers", ((), "list"))
def test_no_tracers_and_a_list_of_them(path, tracers):
    args = golden(convert=path)
    given = list(args["tracers"]) if tracers == "list" else tracers
    mixed, expected = mix_column(**{**args, "tracers": given}), mix_column(**args)
    same(mixed.q, expected.q)
    if tracers == "list":
        same(mixed.tracers, expected.tracers)
    else:
        assert mixed.tracers == ()


@pytest.mark.parametrize("empty", ((), [], np.empty((0, 28, 80))), ids=("tuple", "list", "array"))
def test_no_tracers_come_back_as_they_were_given(path, empty):
    """``lax.scan`` refuses a state that leaves a step in another form."""
    empty = path(empty) if isinstance(empty, np.ndarray) else empty
    after = mix_column(**{**golden(convert=path), "tracers": empty}).tracers
    assert type(after) is type(empty) and np.shape(after) == np.shape(empty)


def test_none_is_no_nonlocal_flux(path):
    args = golden(convert=path)
    K = args["mixing"][:3]
    zeros = [path(np.zeros(K[0].shape))] * 4
    for one, other in zip(mix_column(**{**args, "mixing": Mixing(*K)}),
                          mix_column(**{**args, "mixing": Mixing(*K, *zeros)})):
        np.testing.assert_array_equal(one, other)


def test_inputs_are_not_changed(path):
    args = golden(convert=path)
    before = golden(convert=path)
    mix_column(**args)
    for name, value in args.items():
        for one, other in zip(*((x if isinstance(x, tuple) else (x,)) for x in (value, before[name]))):
            np.testing.assert_array_equal(one, other, err_msg=name)


@pytest.mark.parametrize("ncol", (5, 80))
def test_a_column_of_nan_stays_alone(path, ncol):
    """climt gives a component cells that it does not own, and those may hold anything."""
    args = golden(ncol=ncol)
    broken = args["T"].copy()
    broken[:, 3] = np.nan
    args = golden(ncol=ncol, convert=path)
    mixed, expected = mix_column(**{**args, "T": path(broken)}), mix_column(**args)
    others = np.arange(ncol) != 3
    assert np.isnan(np.asarray(mixed.T)[:, 3]).all()
    for name, value in fields(mixed).items():
        np.testing.assert_array_equal(np.asarray(value)[..., others],
                                      np.asarray(getattr(expected, name))[..., others], err_msg=name)


def test_one_layer_changes_by_its_surface_flux(path):
    x = {name: path(GOT[name][:1]) for name in ("T", "q", "u", "v")}
    p, p_int, nothing = path(GOT["p"][:1]), path(GOT["p_int"][:2]), path(np.zeros((0, 80)))
    column = air_column(x["T"], x["q"], p, p_int, path(GOT["ps"]), RD, G, EPS_V)
    mixed = mix_column(**x, tracers=(), column=column, mixing=Mixing(nothing, nothing, nothing),
                       heat_end=SurfaceEnd(100.), vapour_end=SurfaceEnd(), drag=0., cp=CP, g=G, dt=DT)
    np.testing.assert_allclose(mixed.T - x["T"], DT * 100. / (CP * np.asarray(column.mass)), rtol=1e-9)
    np.testing.assert_allclose(mixed.u, x["u"], rtol=1e-14)


@pytest.mark.parametrize("name", ("Rd", "g", "eps_v"))
def test_geometry_with_a_constant_for_every_column(path, name):
    x = [path(GOT[key]) for key in ("T", "q", "p", "p_int", "ps")]
    constants = {"Rd": RD, "g": G, "eps_v": EPS_V}
    varied = air_column(*x, **{**constants, name: path(np.where(np.arange(80) < 40, 1., 1.1) * constants[name])})
    for first, factor in ((0, 1.), (40, 1.1)):
        alone = air_column(*x, **{**constants, name: factor * constants[name]})
        for field, one, other in zip(varied._fields, varied, alone):
            same(one[:, first:first + 40], other[:, first:first + 40], field)


@pytest.mark.parametrize("name", ("cp", "g", "dt"))
def test_mixing_with_a_constant_for_every_column(path, name):
    args = golden(convert=path)
    varied = mix_column(**{**args, name: path(np.where(np.arange(80) < 40, 1., 1.1) * args[name])})
    for first, factor in ((0, 1.), (40, 1.1)):
        alone = fields(mix_column(**{**args, name: factor * args[name]}))
        for field, value in fields(varied).items():
            same(value[..., first:first + 40], alone[field][..., first:first + 40], field)


def test_no_columns(path):
    args = golden(ncol=1, convert=path)
    x = {name: args[name][:, :0] for name in ("T", "q", "u", "v")}
    column = type(args["column"])(*(value[:, :0] for value in args["column"]))
    K = args["mixing"].K_heat[:, :0]
    mixed = mix_column(**x, tracers=args["tracers"][:, :, :0], column=column, mixing=Mixing(K, K, K),
                       heat_end=SurfaceEnd(), vapour_end=SurfaceEnd(), drag=0., cp=CP, g=G, dt=DT)
    assert mixed.T.shape == (28, 0) and mixed.sensible.shape == (29, 0) and mixed.tracers.shape == (2, 28, 0)


WRONG = {"q": lambda x: x["q"][0], "u": lambda x: x["u"][0], "v": lambda x: 3.,
         "heat_end": lambda x: tuple(x["heat_end"][1:]), "vapour_end": lambda x: (*x["vapour_end"], 0.),
         "mixing": lambda x: tuple(x["mixing"][:3]), "column": lambda x: tuple(x["column"][:4]),
         "drag": lambda x: x["mixing"].K_heat[:, 0]}


@pytest.mark.parametrize("name", WRONG)
def test_mixing_refuses_what_does_not_fit(path, name):
    """The kernels once took these, and gave wrong numbers without a word."""
    args = golden(convert=path)
    with pytest.raises((TypeError, ValueError)):
        mix_column(**{**args, name: WRONG[name](args)})


@pytest.mark.parametrize("name", ("q", "p", "p_int", "ps"))
def test_geometry_refuses_what_does_not_fit(path, name):
    x = {key: path(GOT[key]) for key in ("T", "q", "p", "p_int", "ps")}
    with pytest.raises((TypeError, ValueError)):
        air_column(**{**x, name: x["T"][:, 0] if name == "ps" else x[name][0]}, Rd=RD, g=G, eps_v=EPS_V)


def test_what_broadcasts_gives_the_same_on_every_path(path):
    args = golden(convert=path)
    mixed, expected = mix_column(**{**args, "drag": args["drag"][None]}), mix_column(**args)
    for name, value in fields(mixed).items():
        same(value, getattr(expected, name), name)
    x = {key: path(GOT[key]) for key in ("T", "q", "p", "p_int", "ps")}
    one_T = x["T"][:, :1]
    column = air_column(**{**x, "T": one_T}, Rd=RD, g=G, eps_v=EPS_V)
    everywhere = air_column(**{**x, "T": one_T + 0. * x["T"]}, Rd=RD, g=G, eps_v=EPS_V)
    for name, value in fields(column).items():
        same(value, getattr(everywhere, name), name)


@pytest.mark.parametrize("ncol", (1, 80, 3001))
def test_diffusion_with_fluxes_and_both_ends(path, ncol, monkeypatch):
    """The kernels against the array code, new values and fluxes; the tests above leave the upper end closed."""
    c, mass, conductance, flux, dt, first, last = random_column((9, ncol))
    new, fluxes = column_diffusion(*map(path, (c, mass, conductance, flux)), dt, tuple(map(path, first)),
                                   tuple(map(path, last)))
    without_kernels(monkeypatch)
    old, old_fluxes = column_diffusion(c, mass, conductance, flux, dt, first, last)
    same(new, old, rtol=1e-13)
    same(fluxes, old_fluxes)


@pytest.mark.parametrize("end", ((5., 1., 250.), (5.,)))
@pytest.mark.parametrize("name", ("first", "last"))
def test_diffusion_refuses_an_end_that_is_not_a_pair(path, name, end):
    c, mass, conductance, flux = map(path, random_column((9, 80))[:4])
    with pytest.raises(ValueError):
        column_diffusion(c, mass, conductance, flux, DT, **{name: end})


def test_float32_gives_the_same_with_and_without_numba(monkeypatch):
    x = [GOT[key].astype(np.float32) for key in ("T", "q", "p", "p_int", "ps")]
    compiled = air_column(*x, RD, G, EPS_V)
    without_kernels(monkeypatch)
    for name, value in fields(air_column(*x, RD, G, EPS_V)).items():
        assert value.dtype == float
        same(value, getattr(compiled, name), name)


def test_geometry_and_diffusion_in_any_memory_layout():
    """As the next test, for the two functions that mix_column does not see."""
    def awkward(x):
        x = np.repeat(np.asfortranarray(x), 2, axis=-1)[..., ::2]
        x.flags.writeable = False
        return x

    x = [GOT[key] for key in ("T", "q", "p", "p_int", "ps")]
    for one, other in zip(air_column(*map(awkward, x), RD, G, EPS_V), air_column(*x, RD, G, EPS_V)):
        same(one, other)
    *x, dt, first, last = random_column((9, 80))
    ends = tuple(map(awkward, first)), tuple(map(awkward, last))
    for one, other in zip(column_diffusion(*map(awkward, x), dt, *ends), column_diffusion(*x, dt, first, last)):
        same(one, other)


def test_any_memory_layout():
    """Fortran order, a view with strides, float32 and a read-only array."""
    args = golden()
    expected = mix_column(**args)
    readonly = args["v"].copy()
    readonly.flags.writeable = False
    other = {**args, "T": np.asfortranarray(args["T"]), "u": np.repeat(args["u"], 2, axis=1)[:, ::2], "v": readonly,
             "q": args["q"].astype(np.float32)}
    mixed = mix_column(**other)
    for name in ("T", "u", "v", "tracers"):
        same(getattr(mixed, name), getattr(expected, name), name)
    same(mixed.q, expected.q, rtol=1e-6)


@pytest.mark.jax
def test_numpy_and_jax_arrays_together_give_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = golden()
    mixed = mix_column(**{**args, "drag": jax.numpy.asarray(args["drag"])})
    for name, value in fields(mixed).items():
        assert isinstance(value, jax.Array), name
        same(value, WANTED[f"exchange.True.{name}"], name)
    column = air_column(jax.numpy.asarray(GOT["T"]), GOT["q"], GOT["p"], GOT["p_int"], GOT["ps"], RD, G, EPS_V)
    for name, value in fields(column).items():
        assert isinstance(value, jax.Array), name


@pytest.mark.jax
def test_jit_and_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    args = golden(ncol=3, convert=jax.numpy.asarray)

    def warmth(scale):
        K = args["mixing"].K_heat * scale
        return mix_column(**{**args, "mixing": args["mixing"]._replace(K_heat=K)}).T[0].sum()

    gradient, step = jax.jit(jax.grad(warmth))(1.), 1e-5
    assert float(gradient) == pytest.approx(float(warmth(1. + step) - warmth(1. - step)) / (2 * step), rel=1e-6)


def run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                          cwd=REPO_ROOT).stdout.split()


FIRST_CALL = """
import sys
{before}
import numpy as np
from climt_fv import _compiled, column_diffusion
print("numba" in sys.modules and sys.modules["numba"] is not None)
new, _ = column_diffusion(np.array([1., 2.]), np.ones(2), np.ones(1), np.zeros(3), 1.)
print(sys.modules.get("numba") is not None, _compiled.kernels() is not None, new[0], new[1])
"""


def test_numba_is_loaded_by_the_first_call():
    pytest.importorskip("numba")
    before, after, compiled, *new = run(FIRST_CALL.format(before=""))
    assert (before, after, compiled) == ("False", "True", "True")
    np.testing.assert_allclose([float(x) for x in new], [4 / 3, 5 / 3], rtol=1e-15)


def test_without_numba_numpy_runs():
    before, after, compiled, *new = run(FIRST_CALL.format(before='sys.modules["numba"] = None'))
    assert (before, after, compiled) == ("False", "False", "False")
    np.testing.assert_allclose([float(x) for x in new], [4 / 3, 5 / 3], rtol=1e-15)
