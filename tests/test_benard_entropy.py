"""The entropy budget of the compressible Bénard box: what each process brings and produces."""

import dataclasses
import warnings

import numpy as np
import pytest

from climt_fv.benard import box, entropy
from climt_fv.benard.physics import _KINDS, _Kind, air_planet, saturation_pressure, slab_at, slab_temperature
from climt_fv.dycore import ahead, balanced_heights, behind, energy, sources, tendency, thermo
from tests.benard_box_helpers import KINDS, LATTICES, PARAMS, cloud_of, diagnostics, make, physics, start

# Plates need a viscosity and the lid's temperature; the others do not read them.
ROUGH = PARAMS._replace(viscosity=10., prandtl=.7, t_lid=230.)
CASES = (("dry", "slab"), ("dry", "fixed"), ("dry", "plates"), ("full", "slab"), ("full", "fixed"))
SCHEME = ("scheme: returned heat", "scheme: mixing")
# Processes strong enough for every term of the budget to be large within a short run.
STRONG = PARAMS._replace(exchange=.05, tau_rad=86400.)


def rough(kind, lattice="squares", hydrostatic=False, surface="slab", *, rest=False):
    """(BoxState, BoxConfig, column) of air far from balance and saturation over an uneven slab; at ``rest`` it has no
    wind."""
    air, column, dycore = make(kind, lattice, hydrostatic, ROUGH)
    if rest:
        air = air._replace(wind=tuple(0 * u for u in air.wind), w=0 * air.w)
    if hydrostatic:
        z = balanced_heights(air.mass, air.entropy, air.water, air.z[-1], air_planet(kind, ROUGH.planet), column)
        air = air._replace(z=z, w=0 * air.w)
    T = 300. + 5. * np.random.default_rng(1).uniform(-1, 1, air.mass.shape[1:])
    slab = slab_at(T, np.full_like(T, 0. if kind == "dry" else 100.), kind, ROUGH)
    config = box.BoxConfig(dycore, kind=kind, surface=surface, entropy=True, cloud=cloud_of(kind))
    return box.BoxState(air, slab, box.zero_ledger(config)), config, column


def total_of(values):
    return sum(values.values())


def size_of(*dicts):
    return sum(abs(v) for d in dicts for v in d.values())


def change_of(state, config, column, rates):
    """Rate of change of the total by ``rates`` of the dycore, box mean, W/m2/K."""
    air = state.air
    X_mass, X_water = entropy._slopes(air, ROUGH)
    change = X_mass * rates.mass + rates.entropy + sum(x * w for x, w in zip(X_water, rates.water))
    return np.mean(np.sum(change, axis=0))


def humidity(state, params):
    """Relative humidity of the layers of "full" air."""
    air = state.air
    planet = params.planet
    _, p, T, _ = diagnostics(air, "full", params)
    R = thermo.mixture(air.mass, air.water, planet)[0]
    return air.water[0] / air.mass * planet.r_vap / R * p / saturation_pressure(T, "full", params)


@pytest.mark.parametrize("hydrostatic", (True, False))
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("kind,surface", CASES)
def test_exchange_and_production_make_up_the_change(kind, surface, lattice, hydrostatic):
    """An identity by construction: a check of the bookkeeping, not of the physics."""
    state, config, column = rough(kind, lattice, hydrostatic, surface)
    air = state.air
    if kind == "full":                      # the states hold condensing and evaporating layers
        H = humidity(state, ROUGH)
        assert np.any(H > 1) and np.any(H < 1)
    out, _ = physics(air, state.slab, 1., kind, surface, config.dycore, ROUGH)
    rates, heat = tendency(air, config.dycore, ROUGH.planet, column, sources.add(*out.values()))
    got = entropy.terms(state, config, ROUGH, column, 1.)

    assert set(got.exchange) == set(out)
    assert set(got.production) == set(out) | set(SCHEME)
    gap = change_of(state, config, column, rates) - total_of(got.exchange) - total_of(got.production)
    assert abs(gap) < 1e-14 * size_of(got.exchange, got.production)
    T = energy.slopes(air, config.dycore, ROUGH.planet, column).entropy
    np.testing.assert_allclose(got.production["scheme: returned heat"], np.mean(np.sum(heat / T, axis=0)),
                               rtol=1e-13)


def test_total_has_its_slopes_also_where_vapour_is_negative():
    """Else a budget keeps a part that does not shrink with the step."""
    air = rough("full")[0].air
    below = np.random.default_rng(4).random(air.mass.shape) < .2
    air = air._replace(water=(np.where(below, -1e-6 * air.mass, air.water[0]), air.water[1]))
    X_mass, X_water = entropy._slopes(air, ROUGH)
    cells = np.argwhere(below)[::12]
    assert len(cells) >= 5
    for cell in map(tuple, cells):
        delta = 1e-7 * air.mass[cell]

        def moved(name, sign):
            field = air.mass if name == "mass" else air.water[name]
            field = field.copy()
            field[cell] += sign * delta
            water = [field if name == i else w for i, w in enumerate(air.water)]
            changed = air._replace(mass=field if name == "mass" else air.mass, water=tuple(water))
            return entropy.total(changed, ROUGH, "full") * air.mass[0].size

        for name, slope in (("mass", X_mass), (0, X_water[0]), (1, X_water[1])):
            difference = (moved(name, 1) - moved(name, -1)) / (2 * delta)
            assert abs(difference - slope[cell]) < 1e-3, (name, cell)


@pytest.mark.parametrize("kind", ("dry", "full"))
def test_total_has_the_slopes_it_is_built_from(kind):
    air = rough(kind)[0].air
    X_mass, X_water = entropy._slopes(air, ROUGH)
    n = air.mass[0].size

    def moved(name, index, delta):
        if name == "water":
            water = list(air.water)
            water[index] = water[index] + delta
            return entropy.total(air._replace(water=tuple(water)), ROUGH, kind)
        return entropy.total(air._replace(**{name: getattr(air, name) + delta}), ROUGH, kind)

    fields = [("mass", 0, X_mass), ("entropy", 0, np.ones_like(X_mass)),
              *(("water", i, x) for i, x in enumerate(X_water))]
    assert len(fields) == (2 if kind == "dry" else 4)
    for name, index, slope in fields:
        # A share of the mass for the waters too: a share of the rain, which there is little of, would be lost in the
        # round-off of the total.
        base = air.entropy if name == "entropy" else air.mass
        delta = 1e-6 * np.abs(base) * np.random.default_rng(3).uniform(.5, 1., base.shape)
        difference = (moved(name, index, delta) - moved(name, index, -delta)) / 2
        np.testing.assert_allclose(difference, np.sum(slope * delta) / n, rtol=1e-7, err_msg=f"{name}[{index}]")


def by_formula(process, state, config, out, ground, T, T_s):
    """Production of ``process`` by the formula of the design's section 6.1, for air without wind; W/m2/K."""
    air = state.air
    planet = ROUGH.planet
    depth = air.z[:-1] - air.z[1:]

    def mean(f):
        return np.mean(np.sum(f, axis=0))

    if process in ("radiation", "friction"):
        return 0.
    if process == "sensible heat":
        return np.mean(out[process].energy[-1] * (1 / T[-1] - 1 / T_s))
    H = humidity(state, ROUGH)
    if process in ("condensation", "rain evaporating"):
        # water[1] is what the rain gains: C, or minus what evaporates.
        return mean(out[process].water[1] * planet.r_vap * np.log(H))
    lifted = .5 * planet.g0 * depth                             # potential of half a layer, J/kg
    if process == "falling rain":
        J = np.cumsum(-out[process].mass, axis=0)               # out of the bottom of each layer
        drag = J * lifted / T                                   # leaving: half a layer above the bottom
        up, down = T[:-1], T[1:]
        arriving = J[:-1] * lifted[1:] / down                   # and half a layer down into the next one
        warming = planet.cp_cond * J[:-1] * (up - down - down * np.log(up / down)) / down
        return mean(drag) + mean(arriving + warming)
    e_1 = H[-1] * saturation_pressure(T[-1], "full", ROUGH)
    e_ground = saturation_pressure(T_s, "full", ROUGH)
    warm = planet.cp_vap * (T_s - T[-1] - T[-1] * np.log(T_s / T[-1])) / T[-1]
    # Dew leaves as it was in the air and makes entropy only by the height it falls through.
    arriving = np.where(ground.evaporation > 0, planet.r_vap * np.log(e_ground / e_1) + warm, 0.)
    return np.mean(ground.evaporation * (arriving - lifted[-1] / T[-1]))


PROCESSES = ("radiation", "condensation", "rain evaporating", "falling rain", "sensible heat", "friction",
             "evaporation")


@pytest.mark.parametrize("surface", ("slab", "fixed"))
@pytest.mark.parametrize("lattice", LATTICES)
@pytest.mark.parametrize("process", PROCESSES)
def test_each_process_against_its_formula(process, lattice, surface):
    state, config, column = rough("full", lattice, surface=surface, rest=True)
    out, ground = physics(state.air, state.slab, 1., "full", surface, config.dycore, ROUGH)
    T = energy.slopes(state.air, config.dycore, ROUGH.planet, column).entropy
    T_s = slab_temperature(state.slab, "full", ROUGH) if surface == "slab" else np.full(T.shape[1:], 300.)
    got = entropy.terms(state, config, ROUGH, column, 1.)

    want = by_formula(process, state, config, out, ground, T, T_s)
    if process in ("radiation", "friction"):
        scale = size_of(got.exchange)
        assert abs(got.production[process]) < 1e-13 * scale
    else:
        assert want != 0.
        np.testing.assert_allclose(got.production[process], want, rtol=1e-9)
    if process == "radiation":
        np.testing.assert_allclose(got.exchange[process],
                                   np.mean(np.sum(out[process].energy / T, axis=0)), rtol=1e-13)
    elif process in ("condensation", "rain evaporating", "friction"):
        assert got.exchange[process] == 0.


@pytest.mark.parametrize("lattice", LATTICES)
def test_conduction_produces_flux_times_the_difference_of_one_over_t(lattice):
    """Over all faces, between the layers, between the columns and at both plates, between 300 K and 230 K."""
    state, config, column = rough("dry", lattice, surface="plates", rest=True)
    air = state.air
    grid = config.dycore.geometry
    depth = air.z[:-1] - air.z[1:]
    T = energy.slopes(air, config.dycore, ROUGH.planet, column).entropy
    k = ROUGH.viscosity * ROUGH.planet.cp_dry / ROUGH.prandtl

    def produced(flux, T_from, T_to):
        """By ``flux`` (W/m2 of the box's area) from T_from to T_to."""
        return flux * (1 / T_to - 1 / T_from)

    up = k * (T[1:] - T[:-1]) / (.5 * (depth[1:] + depth[:-1]))             # from the lower layer to the upper
    want = np.sum(produced(up, T[1:], T[:-1]), axis=0)
    want = want + produced(2 * k * (T[0] - 230.) / depth[0], T[0], 230.)    # out through the lid
    want = want + produced(2 * k * (300. - T[-1]) / depth[-1], 300., T[-1])  # in from the ground
    for shift in grid.shifts:
        flux = k * .5 * (depth + behind(depth, shift)) * (behind(T, shift) - T) / config.dycore.spacing
        want = want + grid.per_area * np.sum(produced(flux, behind(T, shift), T), axis=0)

    got = entropy.terms(state, config, ROUGH, column, 1.)
    assert np.mean(want) > 0.                                               # conduction goes from hot to cold
    np.testing.assert_allclose(got.production["sensible heat"], np.mean(want), rtol=1e-9)


def test_friction_takes_wind_into_heat():
    state, config, column = rough("dry", rest=True)
    state = state._replace(air=state.air._replace(wind=tuple(u + 5. for u in state.air.wind)))
    out, _ = physics(state.air, state.slab, 1., "dry", "slab", config.dycore, ROUGH)
    T = energy.slopes(state.air, config.dycore, ROUGH.planet, column).entropy
    got = entropy.terms(state, config, ROUGH, column, 1.)
    # A wind of 5 m/s in each direction, weighted as in the kinetic energy.
    work = sum(.5 * config.dycore.geometry.weight * 5. * (force[-1] + ahead(force, shift)[-1])
               for force, shift in zip(out["friction"].momentum, config.dycore.geometry.shifts))
    assert np.all(work < 0)
    np.testing.assert_allclose(got.production["friction"], np.mean(-work / T[-1]), rtol=1e-12)


@pytest.mark.parametrize("seed", range(20))
def test_sensible_heat_condensation_and_drag_only_produce(seed):
    config, column, state = start("full", params=ROUGH, humidity=1.05, rain=2e-3, noise=3., seed=seed)
    config = dataclasses.replace(config, entropy=True)
    state = state._replace(ledger=box.zero_ledger(config))
    got = entropy.terms(state, config, ROUGH, column, 1.)
    for name in ("sensible heat", "condensation", "falling rain"):          # falling rain: its drag, at rest
        assert got.production[name] > 0., name
    windy = state._replace(air=state.air._replace(wind=(state.air.wind[0] + 5., *state.air.wind[1:])))
    assert entropy.terms(windy, config, ROUGH, column, 1.).production["friction"] > 0.


def test_dilute_is_refused():
    config, column, state = start("dilute")
    with pytest.raises(ValueError, match="dilute"):
        entropy.terms(state, config, PARAMS, column, 1.)
    with pytest.raises(ValueError, match="dilute"):
        entropy.total(state.air, PARAMS, "dilute")
    with pytest.raises(ValueError, match="dilute"):
        box.BoxConfig(config.dycore, kind="dilute", entropy=True)


def test_total_refuses_air_that_is_not_of_the_kind():
    with pytest.raises(ValueError, match='kind="full" needs .* waters'):
        entropy.total(start("dilute")[2].air, PARAMS, "full")


def test_vapour_alone_has_an_entropy_if_it_weighs(monkeypatch):
    """One water does not mean dilute air: the kind says so."""
    monkeypatch.setitem(_KINDS, "vapour alone", _Kind(("vapour",), True, True))
    air = rough("full")[0].air
    dry_of_rain = air._replace(water=(air.water[0], 0 * air.mass))
    assert (entropy.total(air._replace(water=air.water[:1]), ROUGH, "vapour alone")
            == pytest.approx(entropy.total(dry_of_rain, ROUGH, "full"), rel=1e-15))


@pytest.mark.parametrize("kind,other", [(a, b) for a in KINDS for b in KINDS if a != b])
def test_terms_refuses_air_that_is_not_of_the_kind(kind, other):
    config, column, _ = start(kind)
    with pytest.raises(ValueError, match="dilute" if kind == "dilute" else f'kind="{kind}" needs .* waters'):
        entropy.terms(start(other)[2], config, PARAMS, column, 1.)


def one_rainy_layer(scale):
    """``rough("full")`` with rain in layer 3 alone, and the vapour of that layer times ``scale``."""
    state, config, column = rough("full", rest=True)
    vapour, rain = (w.copy() for w in state.air.water)
    vapour[3] *= scale
    rain[:3] = 0.
    rain[4:] = 0.
    return state._replace(air=state.air._replace(water=(vapour, rain))), config, column


def test_rain_evaporating_into_air_with_little_or_no_vapour_produces():
    """Transport leaves cells with no vapour, or less than none."""
    got = []
    for scale in (1e-2, 1e-6, 1e-12, 0., -1e-6):
        state, config, column = one_rainy_layer(scale)
        got.append(entropy.terms(state, config, ROUGH, column, 1.).production["rain evaporating"])
    assert all(value > 0 for value in got), got
    # From no vapour downwards it stays, but for what the vapour does to the layer's R and T (1e-8 of them here).
    assert all(after >= (1 - 1e-6) * before for before, after in zip(got, got[1:])), got


@pytest.mark.jax
@pytest.mark.parametrize("scale", (1e-12, 0., -1e-6))
def test_the_gradient_of_the_production_is_finite_without_vapour(scale):
    jax = pytest.importorskip("jax")
    from tests.benard_helpers import on_jax

    state, config, column = one_rainy_layer(scale)
    state, column = on_jax((state, column))

    def production(air):
        return entropy.terms(state._replace(air=air), config, ROUGH, column, 1.).production["rain evaporating"]

    gradient = jax.grad(production)(state.air)
    assert all(np.all(np.isfinite(g)) for g in (gradient.mass, gradient.entropy, *gradient.water))


@pytest.mark.parametrize("vapour", (0., -1e-6))
@pytest.mark.parametrize("name", ("vapour", "rain"))
def test_air_without_water_has_a_finite_entropy(name, vapour):
    air = rough("full")[0].air
    none = vapour * air.mass
    water = (none, air.water[1]) if name == "vapour" else (air.water[0], none)
    air = air._replace(water=water)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isfinite(entropy.total(air, ROUGH, "full"))
        X_mass, X_water = entropy._slopes(air, ROUGH)
    assert all(np.all(np.isfinite(x)) for x in (X_mass, *X_water))


@pytest.mark.parametrize("kind,surface", CASES)
def test_the_empty_ledger_has_the_processes_of_the_config(kind, surface):
    state, config, _ = rough(kind, surface=surface)
    out, _ = physics(state.air, state.slab, 1., kind, surface, config.dycore, ROUGH)
    ledger = box.zero_ledger(config)
    assert set(ledger.entropy.exchange) == set(out)
    assert set(ledger.entropy.production) == set(out) | set(SCHEME)
    assert all(v == 0. for v in (*ledger[:-1], *ledger.entropy.exchange.values(),
                                 *ledger.entropy.production.values()))
    assert box.zero_ledger(dataclasses.replace(config, entropy=False)).entropy == ()


def test_a_ledger_that_is_not_of_the_config_is_refused():
    state, config, column = rough("full")
    plain = dataclasses.replace(config, entropy=False)
    dry = rough("dry")[1]
    for wrong, right in ((box.zero_ledger(plain), config), (box.zero_ledger(dry), config),
                         (box.zero_ledger(config), plain)):
        with pytest.raises(ValueError, match="zero_ledger"):
            box.step(state._replace(ledger=wrong), right, ROUGH, column, .5)
        with pytest.raises(ValueError, match="zero_ledger"):
            box.run(state._replace(ledger=wrong), right, ROUGH, column, .5, 1)


def test_a_step_adds_the_terms_at_its_start():
    state, config, column = rough("full", hydrostatic=True)
    one = box.step(state, config, ROUGH, column, .1)
    two = box.step(one, config, ROUGH, column, .1)
    first = entropy.terms(state, config, ROUGH, column, .1)
    second = entropy.terms(one, config, ROUGH, column, .1)
    for part in ("exchange", "production"):
        for name, value in getattr(first, part).items():
            np.testing.assert_allclose(getattr(one.ledger.entropy, part)[name], .1 * value, rtol=1e-14)
            np.testing.assert_allclose(getattr(two.ledger.entropy, part)[name],
                                       .1 * (value + getattr(second, part)[name]), rtol=1e-13)
    without = box.step(state._replace(ledger=box.zero_ledger(dataclasses.replace(config, entropy=False))),
                       dataclasses.replace(config, entropy=False), ROUGH, column, .1)
    np.testing.assert_array_equal(one.air.entropy, without.air.entropy)
    np.testing.assert_array_equal(one.slab.energy, without.slab.energy)


@pytest.mark.parametrize("kind", ("dry", "full"))
def test_the_entropy_not_accounted_for_is_small_and_shrinks_with_the_step(kind):
    """First order in dt, as the sources are held over a step: a process missing from the budget would not shrink. A
    wrong exchange would cancel, as the production is the change less it: the tests by formula are for that."""
    config, column, state = start(kind, params=STRONG, wind=5., rain=2e-3, humidity=1.)
    state = box.run(state, config, STRONG, column, .5, 100).state
    assert "entropy" not in box.budget(state, state, config, STRONG, column, 1.)
    config = dataclasses.replace(config, entropy=True)
    state = state._replace(ledger=box.zero_ledger(config))
    time = 10.
    gaps = []
    for n in (40, 80):
        after = box.run(state, config, STRONG, column, time / n, n).state
        gaps.append(box.budget(state, after, config, STRONG, column, time)["entropy"])
    ledger = after.ledger.entropy
    size = size_of(ledger.exchange, ledger.production) / time
    change = (entropy.total(after.air, STRONG, config.kind) - entropy.total(state.air, STRONG, config.kind)) / time
    np.testing.assert_allclose(gaps[1], change - (total_of(ledger.exchange) + total_of(ledger.production)) / time,
                               rtol=1e-8)
    assert abs(gaps[1]) < .6 * abs(gaps[0])
    assert abs(gaps[1]) < 1e-3 * size


@pytest.mark.jax
@pytest.mark.parametrize("hydrostatic", (False, True))
@pytest.mark.parametrize("kind", ("dry", "full"))
def test_numpy_and_jax_agree_on_the_budget(kind, hydrostatic):
    from tests.benard_helpers import on_jax
    from tests.helpers import assert_tree_allclose

    config, column, state = start(kind, hydrostatic=hydrostatic, wind=5., rain=2e-3, humidity=1.)
    config = dataclasses.replace(config, entropy=True)
    state = state._replace(ledger=box.zero_ledger(config))
    got, expected = (box.run(s, config, PARAMS, column, .5, 10).state for s in (on_jax(state), state))
    assert_tree_allclose(got.ledger[:-1], expected.ledger[:-1], rtol=1e-11, atol_scale=1e-11)
    for one, other in zip(got.ledger.entropy, expected.ledger.entropy):    # JAX sorts the keys of a dict
        assert set(one) == set(other)
        for name in other:
            np.testing.assert_allclose(one[name], other[name], rtol=1e-11, atol=1e-11, err_msg=name)


@pytest.mark.jax
@pytest.mark.parametrize("vapour", (0., -1e-6))
def test_the_gradient_of_the_entropy_is_finite_without_vapour_or_rain(vapour):
    jax = pytest.importorskip("jax")
    from tests.benard_helpers import on_jax

    air = rough("full")[0].air
    air = on_jax(air._replace(water=(vapour * air.mass, 0 * air.mass)))
    gradient = jax.grad(lambda a: entropy.total(a, ROUGH, "full"))(air)
    assert all(np.all(np.isfinite(g)) for g in (gradient.mass, gradient.entropy, *gradient.water))
