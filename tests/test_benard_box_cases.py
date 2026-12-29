"""The cases of the compressible Bénard box: shapes, balance, names of refused arguments, and the plates' parameters."""

import warnings

import numpy as np
import pytest

from climt_fv import Transport
from climt_fv.benard import box, cases
from climt_fv.benard.physics import air_planet, saturation_pressure, slab_temperature
from climt_fv.dycore import Planet, tendency, thermo

PAULUIS_HELD = dict(columns=16, levels=20)
CASES = {
    "dry": lambda **kw: cases.compressible_box("dry", cells=(8, 6, 6), **kw),
    "dilute": lambda **kw: cases.compressible_box("dilute", cells=(8, 6, 6), **kw),
    "full": lambda **kw: cases.compressible_box("full", cells=(8, 6, 6), **kw),
    "hexagons": lambda **kw: cases.compressible_box("full", cells=(8, 6, 6), lattice="hexagons", **kw),
    "thin": lambda **kw: cases.thin_layer(1e4, cells=12, **kw),
    "pauluis_held dry": lambda **kw: cases.pauluis_held("dry", **PAULUIS_HELD, **kw),
    "pauluis_held full": lambda **kw: cases.pauluis_held("full", **PAULUIS_HELD, **kw)}
every_case = pytest.mark.parametrize("name", CASES)
both_models = pytest.mark.parametrize("hydrostatic", (False, True))


def temperature(config, params, air):
    planet = air_planet(config.kind, params.planet)
    return thermo.pressure_temperature(air.mass, air.entropy, air.water, air.z[:-1] - air.z[1:], planet)[1]


@every_case
@both_models
def test_a_case_is_a_state_of_its_configuration(name, hydrostatic):
    config, params, column, state = CASES[name](hydrostatic=hydrostatic)
    assert config.dycore.hydrostatic is hydrostatic
    assert params.planet == Planet.earth()
    box._check(state, config)                               # waters, shapes and ledger
    air = state.air
    for field in (*air.wind, air.mass, air.entropy, *air.water, air.z, air.w, *state.slab, column.shares):
        assert isinstance(field, np.ndarray)
    assert np.sum(column.shares) == pytest.approx(1., rel=1e-14)
    dt = box.max_stable_dt(state, config, params, column)
    box.run(state, config, params, column, dt, 2)


def unevenness(state):
    """The largest deviation of a layer's mean depth from that of all layers, over the latter."""
    depth = np.mean(state.air.z[:-1] - state.air.z[1:], axis=(1, 2))
    return np.max(np.abs(depth / np.mean(depth) - 1))


@every_case
def test_the_layers_have_equal_depth(name):
    config, params, _, state = CASES[name]()
    assert unevenness(state) < .01


def test_the_layers_have_equal_depth_with_much_vapour():
    """Up to 54 % of it, so that its weight counts: 0.12 % with it, 20 % without."""
    *_, state = cases.compressible_box(cells=(12, 12, 12), width=8e3, e_ref=3e4, t_ground=320., lapse=9e-3)
    assert np.max(state.air.water[0] / state.air.mass) > .5
    assert unevenness(state) < .01


@every_case
@both_models
def test_no_layer_is_pushed_up_or_down(name, hydrostatic):
    """In the mean of the columns, and in each of them, where the state is non-hydrostatic; g for scale."""
    config, params, column, state = CASES[name](hydrostatic=hydrostatic)
    air = state.air
    mean = air._replace(**{field: np.mean(getattr(air, field), axis=(1, 2), keepdims=True) + 0 * getattr(air, field)
                           for field in ("mass", "entropy", "z")},
                        water=tuple(np.mean(w, axis=(1, 2), keepdims=True) + 0 * w for w in air.water))
    planet = air_planet(config.kind, params.planet)
    assert np.max(np.abs(tendency(mean, config.dycore, planet, column)[0].w)) < 1e-3 * planet.g0
    assert np.max(np.abs(tendency(air, config.dycore, planet, column)[0].w)) < 1e-9 * planet.g0


def test_the_compressible_box_is_what_its_arguments_say():
    config, params, _, state = cases.compressible_box(
        cells=(16, 4, 6), depth=6e3, width=12e3, t_ground=302., humidity=.7, lapse=5e-3, noise=0., slab_water=50.,
        exchange=.02, tau=30., tau_rad=1e5, slab_heat=2e6, e_ref=3000., scheme="upwind5", limiter="monotone")
    dycore = config.dycore
    assert (dycore.shape, dycore.spacing) == ((16, 4, 6), 2e3)
    limited = Transport("upwind5", "monotone")
    assert (dycore.entropy, dycore.water, dycore.tracers) == (limited,) * 3
    assert dycore.momentum == Transport("upwind5", None)
    assert (config.kind, config.surface, config.entropy) == ("full", "slab", True)
    assert (params.e_ref, params.exchange, params.tau, params.tau_rad, params.slab_heat, params.t_ground) == (
        3000., .02, 30., 1e5, 2e6, 302.)
    assert params.t_rad == 200.
    air = state.air
    np.testing.assert_allclose(air.z[0], 6e3, rtol=5e-3)
    T = temperature(config, params, air)
    np.testing.assert_allclose(T[:, 0, 0], 301. - 5e-3 * np.mean([air.z[:-1, 0, 0], air.z[1:, 0, 0]], axis=0),
                               atol=.1)
    depth = air.z[:-1] - air.z[1:]
    vapour_pressure = air.water[0] / depth * params.planet.r_vap * T
    np.testing.assert_allclose(vapour_pressure / saturation_pressure(T, "full", params), .7, rtol=2e-3)
    assert np.all(air.water[1] == 0.)
    np.testing.assert_allclose(slab_temperature(state.slab, "full", params), 302., rtol=1e-13)
    assert np.all(state.slab.water == 50.)


def test_the_defaults_of_the_compressible_box():
    config, params, _, state = cases.compressible_box()
    assert config.dycore.shape == (16, 24, 24) and config.dycore.spacing == pytest.approx(32e3 / 24)
    assert (config.kind, config.surface, config.entropy) == ("full", "slab", True)
    assert params[1:8] == (3533., .1, 20., 200., 21600., 1e8, 300.)
    assert np.std(temperature(config, params, state.air)[0]) == pytest.approx(.5, rel=.1)
    assert cases.compressible_box("dry", cells=(8, 4, 4))[0].entropy is True
    assert cases.compressible_box("dilute", cells=(8, 4, 4))[0].entropy is False
    assert cases.compressible_box("full", cells=(8, 4, 4), entropy=False)[3].ledger.entropy == ()
    a, b, c = (cases.compressible_box(cells=(8, 4, 4), seed=seed)[3].air.entropy for seed in (0, 0, 1))
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c, rtol=1e-6)


def test_dilute_air_with_much_vapour_warns():
    with pytest.warns(UserWarning, match="dilute.*0.1"):
        cases.compressible_box("dilute", cells=(8, 4, 4), e_ref=2e4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cases.compressible_box("dilute", cells=(8, 4, 4))
        cases.compressible_box("full", cells=(8, 4, 4), e_ref=2e4)


@pytest.mark.parametrize("make, name", (
    (lambda: cases.compressible_box("wet"), "kind"),
    (lambda: cases.compressible_box("dry", surface="plates"), "surface"),
    (lambda: cases.compressible_box("dilute", entropy=True), "entropy"),
    (lambda: cases.compressible_box(lattice="triangles"), "lattice"),
    (lambda: cases.compressible_box(scheme="best"), "scheme"),
    (lambda: cases.compressible_box(limiter="positive"), "limiter must be one of .*None, 'monotone', 'colella_sekora'"),
    (lambda: cases.compressible_box(limiter=("monotone",)), "limiter"),
    (lambda: cases.compressible_box(e_ref=2e5), "humidity"),
    (lambda: cases.thin_layer(0.), "ra"),
    (lambda: cases.thin_layer(1e4, contrast=0.), "contrast"),
    (lambda: cases.thin_layer(1e4, adiabatic=-.5), "adiabatic"),
    (lambda: cases.pauluis_held("dilute"), "kind")))
def test_a_refused_argument_is_named(make, name):
    with pytest.raises(ValueError, match=name):
        make()


def test_the_thin_layer_is_what_its_arguments_say():
    ra, contrast, adiabatic = 5e3, .2, .5
    config, params, column, state = cases.thin_layer(ra, contrast=contrast, adiabatic=adiabatic, cells=16)
    dycore, air, planet = config.dycore, state.air, params.planet
    assert (dycore.shape, config.kind, config.surface) == ((16, 1, 16), "dry", "plates")
    assert dycore.entropy == dycore.momentum == Transport("centred2", None)
    depth = np.mean(air.z[0])
    assert dycore.spacing * 16 == pytest.approx(depth, rel=1e-3)                       # one square
    excess = contrast * 300.
    assert .5 * (params.t_ground + params.t_lid) == pytest.approx(300.)
    assert params.t_ground - params.t_lid - planet.g0 / planet.cp_dry * dycore.spacing * 16 == pytest.approx(excess)
    assert params.t_ground - params.t_lid == pytest.approx((1 + adiabatic) * excess)
    density = np.mean(np.sum(air.mass, axis=0)) / depth
    nu = params.viscosity / density
    assert planet.g0 * contrast * depth**3 / (nu**2 / params.prandtl) == pytest.approx(ra, rel=.01)
    assert params.prandtl == 1. and params.tau_rad == np.inf
    T = temperature(config, params, air)
    wave = np.fft.rfft(T - np.mean(T, axis=2, keepdims=True), axis=2)
    assert np.argmax(np.sum(np.abs(wave[:, 0]), axis=0)) == 1                          # one wave across


def test_the_superadiabatic_nusselt_number():
    """1 for the heat that conduction carries, less by 1 for each superadiabatic flux of conduction taken away."""
    config, params, column, state = cases.thin_layer(1e4, contrast=.1, adiabatic=.5, cells=16)
    depth = config.dycore.spacing * 16
    k = params.viscosity * params.planet.cp_dry / params.prandtl
    conduction = -k * (params.t_ground - params.t_lid) / depth          # into the air through the lid
    more = -k * 30. / depth
    after = box.run(state, config, params, column, box.max_stable_dt(state, config, params, column), 20).state
    for one in (state, after):                      # any state of a run gives it
        nusselt = [cases.superadiabatic_nusselt(heat, config, params, column, one)
                   for heat in (conduction, conduction + more)]
        np.testing.assert_allclose(nusselt, (1., 2.), rtol=1e-11)
    with pytest.raises(ValueError, match="plates"):
        cases.superadiabatic_nusselt(-1., *cases.compressible_box("dry", cells=(8, 4, 4)))


@pytest.mark.parametrize("kind, lapse", (("dry", 9.7e-3), ("full", 6.5e-3)))
def test_pauluis_and_helds_case(kind, lapse):
    config, params, column, state = cases.pauluis_held(kind)
    assert config.dycore.shape == (40, 1, 128) and config.dycore.spacing == 2e3 and config.dycore.hydrostatic
    assert (config.kind, config.surface, config.entropy) == (kind, "fixed", True)
    assert (params.t_ground, params.exchange, params.t_rad, params.tau_rad) == (298.15, .01, 200., 40 * 86400.)
    assert np.mean(state.air.z[0]) == pytest.approx(18e3, rel=5e-3)
    T = np.mean(temperature(config, params, state.air), axis=(1, 2))
    assert (T[-5] - T[-1]) / (4 * 450.) == pytest.approx(-lapse, rel=.02)
    if kind == "full":
        depth = state.air.z[:-1] - state.air.z[1:]
        T = temperature(config, params, state.air)
        e = state.air.water[0] / depth * params.planet.r_vap * T
        np.testing.assert_allclose(e / saturation_pressure(T, kind, params), .6, rtol=2e-3)


@pytest.mark.parametrize("name", ("viscosity", "prandtl", "t_lid"))
@pytest.mark.parametrize("value", (0., -1., np.nan))
def test_plates_need_their_parameters(name, value):
    config, params, column, state = cases.thin_layer(1e4, cells=8)
    bad = params._replace(**{name: value})
    for refuse in (lambda: box.max_stable_dt(state, config, bad, column),
                   lambda: box.run(state, config, bad, column, 1e-3, 1)):
        with pytest.raises(ValueError, match=f"{name} must be > 0"):
            refuse()


@pytest.mark.jax
def test_the_parameters_of_plates_can_be_traced():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    config, params, column, state = cases.thin_layer(1e4, cells=8)

    def limit(viscosity):
        return box.max_stable_dt(state, config, params._replace(viscosity=viscosity), column)

    thick = 1e3 * params.viscosity                          # so that viscosity sets the limit
    assert jax.jit(limit)(thick) == pytest.approx(float(limit(thick)), rel=1e-6)
    assert jax.grad(limit)(thick) < 0.
