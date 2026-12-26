"""The sub-step that pushes the winds half before and half after ("now") beside the one that pushed them once, before ("before").

    PYTHONPATH=$PWD python docs/superpowers/specs/evidence/2026-12-26-symmetric-substep/compare.py PART [...]

from the root of the repository. The parts, with the tables they feed in docs/acoustic_substeps.md and docs/dycore_box.md:

    cloud SPACING MINUTES DT     energy that nothing brings while a cloud forms (minutes 0 to MINUTES, one line each)
    noise STEPS FACTOR LATTICE NY    small noise after STEPS of FACTOR x the longest step, over that at the start
    momentum                     change of the box's mean wind
    current                      energy lost in the density current at 400 m, against off-centring
    rain                         energy that nothing states in the bubble with prescribed rain
    waves DT                     errors of the waves on 40 layers
    tracers rough LATTICE | tracers sums     the options for tracers on random fields (LATTICE slice, squares or hexagons)
    cost                         processor time of one step under NumPy and JAX
"""

import sys
import time
from dataclasses import replace

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import old_order  # noqa: E402
from climt_fv._xp import tree_map  # noqa: E402
from climt_fv.dycore import DycoreConfig, Planet, max_stable_dt, model, step  # noqa: E402
from climt_fv.dycore import acoustic as new_order  # noqa: E402
from climt_fv.dycore.cases import slice as cases  # noqa: E402
from climt_fv.dycore.config import face_mean  # noqa: E402

PLANET = Planet.earth()


def both():
    """Yield "before" and "now", with the package using that sub-step meanwhile."""
    for name, module in (("before", old_order), ("now", new_order)):
        model.sub_step, model.frozen = module.sub_step, module.frozen
        jax.clear_caches()      # what is compiled holds the other sub-step
        yield name


def cloud(spacing, minutes, dt):
    from climt_fv.benard import box
    from tests.test_dycore_acoustic_energy import bubble
    spacing, minutes, dt = float(spacing), int(minutes), float(dt)
    config, params, column, start = bubble(round(8000 / spacing), spacing, 4)
    for name in both():
        state = tree_map(jax.numpy.asarray, start)
        for minute in range(1, minutes + 1):
            state = box.run(state, config, params, column, dt, round(60 / dt)).state
            gap = box.budget(start, state, config, params, column, 60. * minute)["energy"]
            print(f"{name}, {spacing:.0f} m, minute {minute}: energy {gap:+.3f} W/m2, largest w "
                  f"{float(state.air.w.max()):.1f} m/s", flush=True)


def noise(steps, factor, lattice, ny):
    from tests.test_dycore_acoustic_jax import _growth_of_the_noise
    for name in both():
        print(name, end=" ")
        _growth_of_the_noise((10, int(ny), 12), lattice, float(factor), int(steps))


def momentum():
    from tests.dycore_helpers import rough_state

    def blown(case, speed=10.):
        config, planet, column, state = case
        return config, column, state._replace(wind=(state.wind[0] + speed,))

    def rough(share):
        config = DycoreConfig((8, 1, 16), 1e4)
        state, column = rough_state(config, PLANET, 1)
        mean = tree_map(lambda a: a.mean(axis=(1, 2), keepdims=True) + 0 * a, state)
        state = tree_map(lambda a, m: m + share * (a - m), state, mean)
        return config, column, state._replace(wind=tuple(u - u.mean() + 5. for u in state.wind))

    def mean_wind(state, config):
        return np.array([float((face_mean(state.mass, h) * u).sum() / state.mass.sum())
                         for u, h in zip(state.wind, config.geometry.shifts)])

    for label, (config, column, start), seconds in (
            ("bubble 250 m", blown(cases.bubble(250.)), 720.), ("density current 400 m", blown(cases.density_current(400.)), 600.),
            ("random, 10 km", rough(1.), 5400.), ("random, a tenth as strong", rough(.1), 5400.)):
        split = replace(config, n_acoustic=4)
        largest = max(np.abs(u - u.mean()).max() for u in start.wind)
        print(f"{label}, {seconds:.0f} s, wind within {largest:.1f} m/s of its mean")

        def change(config, limit, share):
            n = int(np.ceil(seconds / (share * limit)))
            one, state = jax.jit(lambda s: step(s, config, PLANET, column, seconds / n)[0]), tree_map(jax.numpy.asarray, start)
            for _ in range(n):
                state = one(state)
            return np.abs(mean_wind(state, config) - mean_wind(start, config)).max()

        limit = float(max_stable_dt(start, split, PLANET, column=column))
        for name in both():
            print(f"  {name}: longest step {limit:.1f} s {change(split, limit, 1.):.1e} m/s, half of it {change(split, limit, .5):.1e}")
        print(f"  explicit: {change(config, float(max_stable_dt(start, config, PLANET)), 1.):.1e}", flush=True)


def current():
    from tests.test_dycore_acoustic_gates import _timed_current
    config, *rest = cases.density_current(400.)
    for name in both():
        for off_centring in (0., .1, .2):
            case = (replace(config, n_acoustic=4, off_centring=off_centring), *rest)
            print(f"{name}, off-centring {off_centring}: {_timed_current(case, 2.4)[1]:.1f} J/m2 in 900 s", flush=True)


def rain():
    from climt_fv.dycore.sources import raining_out
    from tests import test_dycore_gates as gates
    bubble = gates.bubble
    run_once = getattr(gates._condensation, "__wrapped__", gates._condensation)
    for name in both():
        for off_centring in (0., .1):
            gates.bubble = lambda *a, o=off_centring, **k: (lambda c, *rest: (replace(c, off_centring=o), *rest))(*bubble(*a, **k))
            at_dt, at_half = run_once(raining_out, 4, 1.5)[0]
            print(f"{name}, off-centring {off_centring}: {at_dt:.1f} J/m2 in 600 s at 1.5 s, {at_half:.1f} at half", flush=True)
    gates.bubble = bubble


def waves(dt):
    from tests.test_dycore_gates import _advance, _wave_errors
    config, *rest = cases.wave(40)
    for name in both():
        for off_centring in (.1, 0.):
            case = (replace(config, n_acoustic=4, off_centring=off_centring), *rest)
            errors = _wave_errors(_advance(case, 1200., dt=float(dt))[0], case, False)
            print(f"{name}, step {dt} s, off-centring {off_centring}: T', u, w " + ", ".join(f"{e:.5f}" for e in errors), flush=True)


def tracers(*args):
    import runpy
    script = __file__.rsplit("/", 2)[0] + "/2026-12-26-tracers/tapered_cut.py"
    for name in both():
        print(name)
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")


def cost(rounds=40):
    """The two take turns, step by step, and processor time is counted, so that the load of the machine falls on both."""
    from tests.dycore_helpers import rough_state
    config, planet, column, start = cases.density_current(200.)
    _cost("density current 200 m", replace(config, n_acoustic=4), column, start, int(rounds))
    config = DycoreConfig((16, 24, 24), 2e3, "hexagons", n_acoustic=4)
    start, column = rough_state(config, PLANET, 1)
    _cost("16 x 24 x 24 hexagons", config, column, start, int(rounds))


def _cost(label, config, column, start, rounds):
    planet, dt = PLANET, .3 * float(max_stable_dt(start, config, PLANET, column=column))
    on_jax = tree_map(jax.numpy.asarray, start)
    orders = {"before": old_order, "now": new_order}

    def use(name):
        model.sub_step, model.frozen = orders[name].sub_step, orders[name].frozen

    compiled = {}
    for name in orders:
        use(name)
        compiled[name] = jax.jit(lambda s: step(s, config, planet, column, dt)[0])
        jax.block_until_ready(compiled[name](on_jax))
    for kind in ("JAX", "NumPy"):
        times = {name: [] for name in orders}
        for _ in range(rounds):
            for name in orders:
                use(name)
                began = time.process_time()
                if kind == "JAX":
                    jax.block_until_ready(compiled[name](on_jax))
                else:
                    step(start, config, planet, column, dt)
                times[name].append(time.process_time() - began)
        ratios = np.array(times["now"]) / np.array(times["before"])
        print(f"{label}, {kind}: " + ", ".join(f"{name} {1e3 * np.median(t):.1f} ms (fastest {1e3 * min(t):.1f})" for name, t in times.items())
              + f"; now / before, median {np.median(ratios):.3f}, quartiles {np.quantile(ratios, .25):.3f} to {np.quantile(ratios, .75):.3f}",
              flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
