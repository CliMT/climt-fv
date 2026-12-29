"""What every model that carries tracers promises, written once. A model's tests call these functions with a ``Model``.

A state without tracers in NumPy tests NumPy; the same state in JAX arrays tests JAX. Each function runs its own steps,
so the state should be rough, and its step near the longest that is stable. Amounts are air x ratio."""

from typing import Any, Callable, NamedTuple

import numpy as np
import pytest

from climt_fv import BOUNDED, SMOOTH, UNLIMITED, Transport
from climt_fv._xp import is_jax_array, namespace

TOLERANCE = 1e-12
FALSE_EXTREME = .01         # largest, of the range 0 to 1, under the limiter "monotone"
CUT = Transport("upwind3", None, positive=True)
AT_TAPERED_ENDS = .2        # the same in the two layers next to the lid and the two next to the ground


class Model(NamedTuple):
    """A model as the promises need it."""

    state: Any              # without tracers
    air: Callable           # air(state): the mass or depth per cell that carries the tracers; ones at constant density
    area: Any               # of the cells, a scalar or an array that broadcasts to them
    step: Callable          # step(state, limiter, positive) -> state after one time step; see ``carried``
    tapered_ends: bool = False      # whether it moves tracers with ``dycore.config.tracer_levels``; levels come first
    ranged_rows: slice = slice(None)    # the rows in which a limiter keeps the range: a filter of fluxes breaks it


def carried(limiter, positive):
    """The ``tracers`` of a configuration for these arguments of ``Model.step``. A tuple in place of the limiter is
    itself a ``Transport`` for each tracer."""
    return limiter if isinstance(limiter, tuple) else Transport("upwind3", limiter, positive=positive)


def ratios(model, n=3, seed=0):
    """(n, cells): random 0 and 1, the complement of that, then random numbers. The sharpest edges there are."""
    rng = np.random.default_rng(seed)
    shape = np.shape(model.air(model.state))
    sharp = (rng.random(shape) > .6) * 1.
    return np.stack([sharp, 1 - sharp, *rng.random((n, *shape))])[:n]


def with_tracers(model, ratio):
    air = model.air(model.state)
    return model.state._replace(tracers=namespace(air).asarray(ratio) * air)


def run(model, state, steps, limiter="monotone", positive=False):
    for _ in range(steps):
        state = model.step(state, limiter, positive)
    return state


def leaves(tree):
    if isinstance(tree, (tuple, list)):
        return [leaf for part in tree for leaf in leaves(part)]
    return [tree]


def _same(got, expected, exact):
    assert len(got) == len(expected)
    for a, b in zip(got, expected):
        assert np.shape(a) == np.shape(b)
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=TOLERANCE * (np.max(np.abs(b), initial=0.) + 1e-300))


def _exact(model):
    """NumPy repeats every bit; JAX compiles another program if the tracers change."""
    return not any(is_jax_array(leaf) for leaf in leaves(model.state))


# ------------------------------------------------------------------ the promises


def uniform(model, steps=5, limiter="monotone", positive=False):
    """A uniform tracer stays uniform. With ``positive`` no cell may lose more than its air in a step."""
    end = run(model, with_tracers(model, np.stack([.7 + 0 * ratios(model, 1)[0]] * 2)), steps, limiter, positive)
    np.testing.assert_allclose(end.tracers / model.air(end), .7, rtol=TOLERANCE)


def conserved(model, steps=10, limiter="monotone", positive=False):
    """The total of every tracer is kept, also where the cut has most to do: without a limiter."""
    start = with_tracers(model, ratios(model))
    for name, cut in {(limiter, positive), (None, True)}:
        end = run(model, start, steps, name, cut)
        assert np.shape(end.tracers) == np.shape(start.tracers)
        assert np.any(np.asarray(end.tracers) != np.asarray(start.tracers)), "nothing moved, so this proves nothing"
        for before, after in zip(start.tracers, end.tracers):
            np.testing.assert_allclose((after * model.area).sum(), (before * model.area).sum(), rtol=TOLERANCE)


def air_unchanged(model, steps=5, positive=True):
    """The rest of the state is that of a run without tracers."""
    alone = run(model, model.state, steps, positive=positive)
    assert len(alone.tracers) == 0
    beside = run(model, with_tracers(model, ratios(model)), steps, positive=positive)
    _same(leaves(beside._replace(tracers=())), leaves(alone._replace(tracers=())), _exact(model))


def alone(model, steps=5, limiter="monotone", positive=True):
    """A tracer gives the same result alone as beside others."""
    ratio = ratios(model)
    together = run(model, with_tracers(model, ratio), steps, limiter, positive).tracers
    for n in range(len(ratio)):
        _same(run(model, with_tracers(model, ratio[n:n + 1]), steps, limiter, positive).tracers, together[n:n + 1],
              _exact(model))


def each_as_alone(model, steps=5, choices=(SMOOTH, BOUNDED, SMOOTH, UNLIMITED, CUT)):
    """Tracers with a choice each get what they get when all share it. The ratios have no flat parts: there rounding,
    which two programs of JAX do not share, tips a switch in the limiter "colella_sekora"."""
    rng = np.random.default_rng(7)
    state = with_tracers(model, rng.random((len(choices), *np.shape(model.air(model.state))))**4)
    shared = {}
    for how in choices:
        if how not in shared:
            shared[how] = np.asarray(run(model, state, steps, (how,) * len(choices)).tracers)
            assert all((shared[how] != other).any() for name, other in shared.items() if name != how), "all the same"
    together = run(model, state, steps, choices).tracers
    _same(together, [shared[how][n] for n, how in enumerate(choices)], _exact(model))


def checked_by_its_own(model, run_model):
    """``run_model(state, transports)``, the model's own ``run``, refuses a tracer that starts below 0 only if its own
    ``Transport`` has ``positive=True``, and both it and a step refuse another number of ``transports``."""
    ratio = ratios(model, 2)
    ratio[1] -= .5
    state = with_tracers(model, ratio)
    assert run_model(state, (CUT, UNLIMITED)).state.tracers[1].min() < 0
    with pytest.raises(ValueError, match="tracer 1 is -.*positive=True"):
        run_model(state, (UNLIMITED, CUT))
    for amounts, wrong in ((state.tracers, (BOUNDED,) * 3), (state.tracers, ()), ((), (BOUNDED,))):
        given = state._replace(tracers=amounts)
        for act in (lambda: run_model(given, wrong), lambda: model.step(given, wrong, None)):
            with pytest.raises(ValueError, match=f"{len(wrong)} Transports.*{len(amounts)} tracers"):
                act()


def never_negative(model, steps=30, limiter="monotone"):
    """No tracer falls below 0 with ``positive``. Without it and without a limiter one does, or this proves nothing."""
    state = with_tracers(model, ratios(model))
    free, least = state, 0.
    for _ in range(steps):
        free = model.step(free, None, False)
        least = min(least, free.tracers.min())
    assert least < 0, "nothing falls below 0 even without the cut"
    for name in {None, limiter}:
        moved = state
        for _ in range(steps):
            moved = model.step(moved, name, True)
            assert moved.tracers.min() >= 0


def limited(model, steps=30):
    """Under "monotone" tracers keep their range, nearly, in every cell, and a tracer and its complement add up. Next to
    tapered ends, of which there must be six layers or more, they may leave it further."""
    def outside(state):
        """How far the ratios leave their range: in all cells, or (inside, in the two layers at each end)."""
        ratio = np.asarray(state.tracers / model.air(state))[..., model.ranged_rows, :]
        out = np.maximum(-ratio, ratio - 1)
        parts = (out[:, 2:-2], out[:, [0, 1, -2, -1]]) if model.tapered_ends else (out,)
        return np.array([part.max() for part in parts])

    state = with_tracers(model, ratios(model, 2))
    free, most = state, outside(state)
    for _ in range(steps):
        free = model.step(free, None, False)
        most = np.maximum(most, outside(free))
    bars = np.array([FALSE_EXTREME, AT_TAPERED_ENDS][:len(most)])
    assert most[0] > 2 * FALSE_EXTREME, "nothing leaves its range even without a limiter"
    for _ in range(steps):
        state = model.step(state, "monotone", False)
        ratio = state.tracers / model.air(state)
        assert np.all(outside(state) < bars)
        np.testing.assert_allclose(ratio[0] + ratio[1], 1., rtol=TOLERANCE)


def bad_value(model, run_model):
    """``run_model(state)``, the model's own ``run`` over a few steps, stops at a NaN in one of several tracers and
    names the tracers: at step 0 if it is there from the start, and later if the tracers overflow on the way."""
    ratio = ratios(model)
    ratio[1].flat[3] = np.nan
    with pytest.raises(FloatingPointError, match="step 0.*tracer"):
        run_model(with_tracers(model, ratio))
    huge = np.where(ratios(model) > .5, 1.7e308, -1.7e308)
    air = model.air(model.state)
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(FloatingPointError, match="step [1-9].*tracer"):
        run_model(model.state._replace(tracers=namespace(air).asarray(huge)))


# ------------------------------------------------------------------ the promises about JAX


def in_jax(model):
    """The model with its state in JAX arrays; needs JAX."""
    import jax
    import jax.numpy as jnp

    return model._replace(state=jax.tree_util.tree_map(jnp.asarray, model.state))


def numpy_is_jax(model, steps=5, limiter="monotone", positive=True, compiled=None):
    """JAX gives what NumPy gives; ``model`` holds a NumPy state. ``compiled`` is its twin in JAX, if there is one
    whose step is compiled, which is faster."""
    ratio, other = ratios(model), in_jax(model) if compiled is None else compiled
    expected = run(model, with_tracers(model, ratio), steps, limiter, positive)
    got = run(other, with_tracers(other, ratio), steps, limiter, positive)
    assert is_jax_array(got.tracers)
    _same(leaves(got), leaves(expected), exact=False)


def compiles_once_per_choice(model, many=20):
    """A step with ``many`` tracers of two kinds has less than twice the operations of one with a single tracer.
    ``model`` is not compiled."""
    import jax

    def operations(jaxpr):
        inner = [part for e in jaxpr.eqns for v in e.params.values() for part in (v if isinstance(v, tuple) else (v,))]
        return len(jaxpr.eqns) + sum(operations(getattr(part, "jaxpr", part)) for part in inner
                                     if hasattr(part, "eqns") or hasattr(part, "jaxpr"))

    def count(choices):
        state = with_tracers(in_jax(model), ratios(model, len(choices)))
        return operations(jax.make_jaxpr(lambda s: model.step(s, choices, None))(state).jaxpr)

    assert count((BOUNDED, CUT) * (many // 2)) < 2 * count((BOUNDED,))


def gradient(model, limiter="monotone"):
    """The gradient by the tracers is finite with the cut on, everything else being NumPy: for sharp edges, for zeros
    everywhere, and for amounts so small that their squares underflow. Along a random direction it is what a difference
    gives, for a ratio far from 0."""
    import jax
    import jax.numpy as jnp

    air = np.asarray(model.air(model.state))
    sharp = ratios(model, 1)

    def total(amounts):
        return (model.step(model.state._replace(tracers=amounts), limiter, True).tracers**2).sum()

    by_tracers = jax.jit(jax.grad(total))
    for ratio in (sharp, 0 * sharp, 1e-300 * sharp, sharp + 1e-300):
        assert jnp.all(jnp.isfinite(by_tracers(jnp.asarray(ratio * air))))
    rng = np.random.default_rng(6)
    amounts, along = (.5 + .1 * rng.random(sharp.shape)) * air, rng.standard_normal(sharp.shape) * air
    difference = (total(amounts + 1e-7 * along) - total(amounts - 1e-7 * along)) / 2e-7
    np.testing.assert_allclose((by_tracers(jnp.asarray(amounts)) * along).sum(), difference, rtol=1e-5)
