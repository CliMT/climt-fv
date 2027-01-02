"""The run loop shared by the models: stop points, host guards, snapshots and the chunked JAX scan.

A model supplies three module-level functions:

- ``step(state, t, dt, traced, static) -> (state, flux)``, one time step. ``flux`` is a pytree of arrays; a model
  without one returns ``()``, not None.
- ``health(xp, state) -> tuple of scalars``, computed where the state lives (``xp`` is numpy or jax.numpy). Combine the
  checks of all fields into one boolean: one value per field can break ``jax.vmap`` (see ``run``). With
  ``run(health_takes_inputs=True)`` it is ``health(xp, state, traced, static)``.
- ``guard(n, dt, *health_values) -> None``, called on the host; raises FloatingPointError naming step ``n`` if the
  state is no longer usable.

``traced`` is a pytree of float scalars or arrays that may change between runs without a new compilation; ``static``
is a hashable tuple (configuration, forcing functions) that is compiled in. ``step`` and ``health`` are static jit
arguments, compared by identity: a lambda or closure made anew for each run would compile anew for each run.

Pytrees here are tuples, lists, dicts and NamedTuples of arrays.

**Wrong numbers from the compiler.** jaxlib 0.10.1 and 0.11.0 (probably 0.10.2 too, not tested) compile some loops for
the CPU (seen on arm64) into programs that give wrong numbers, without an error: with 0.10.1, 2 of 84 set-ups of an
ocean model, one of them by 0.5 m in the thickness of a layer after 20 steps. None was seen to be wrong without XLA's
"fusion emitters", so ``run`` compiles its loop without them (``xla_cpu_use_fusion_emitters``) where JAX lets it: in a
plain call and under ``jax.vmap`` and ``jax.jvp``. JAX 0.10 refuses such an option for a part of a larger program. So
``run`` is compiled as JAX does by default, and is **not protected**, under ``jax.grad`` and ``jax.value_and_grad``,
under ``jax.jit`` or ``jax.checkpoint`` of a function that calls it, and where ``step`` captures a value that is being
differentiated. An environment variable protects those too, and all other JAX code of the process, if it is set before
JAX compiles anything::

    XLA_FLAGS=--xla_cpu_use_fusion_emitters=false

The outermost ``jax.jit`` of your own takes ``compiler_options={"xla_cpu_use_fusion_emitters": False}`` instead.

**Up to jaxlib 0.11.0 only.** From 0.11.1 on XLA does not have this option: ``run`` compiles as JAX does by default, the
variable stops Python, and the ``jax.jit`` above raises. Upgrading to jaxlib 0.12.2 or later is the simplest cure: with
0.12.2 none was seen to be wrong, which does not show that the error is fixed in XLA. A loop that 0.10.1 and 0.11.0 get
wrong is right with 0.5.3, 0.9.2 and 0.12.2; 0.10.2 and 0.11.1 to 0.12.1 were not tested. Another error of XLA on the
CPU, openxla/xla#49176, is not covered.
"""

import functools
import warnings
from typing import Any, NamedTuple

import numpy as np

from climt_fv._xp import is_jax_array, namespace, tree_map


class RunResult(NamedTuple):
    """Final state, snapshots (leading time axis, or None), step flux of the
    last step (None if nsteps == 0) and final time."""

    state: Any
    snapshots: Any
    flux: Any
    t: Any


def check_schedule(nsteps, save_every, check_every):
    """Raise ValueError unless nsteps >= 0, check_every >= 1 and save_every >= 1 (or None) are integers."""
    for name, val in (("nsteps", nsteps), ("check_every", check_every), ("save_every", save_every)):
        if name == "save_every" and val is None:
            continue
        if not isinstance(val, (int, np.integer)) or isinstance(val, bool):
            raise ValueError(f"{name} must be an integer, got {val!r}")
    if nsteps < 0:
        raise ValueError(f"nsteps must be >= 0, got {nsteps}")
    if check_every < 1:
        raise ValueError(f"check_every must be >= 1, got {check_every}")
    if save_every is not None and save_every < 1:
        raise ValueError(f"save_every must be >= 1 or None, got {save_every}")


def stop_points(nsteps, save_every, check_every):
    """Steps after which the host checks the fields (and saves, at multiples
    of save_every): every multiple of check_every and save_every, and nsteps."""
    pts = set(range(check_every, nsteps + 1, check_every))
    if save_every is not None:
        pts.update(range(save_every, nsteps + 1, save_every))
    if nsteps > 0:
        pts.add(nsteps)
    return sorted(pts)


def _identity(state):
    return state


def _leaves(tree):
    out = []
    tree_map(out.append, tree)
    return out


def _stack(xp, states, like):
    if states:
        return tree_map(lambda *xs: xp.stack(xs), *states)
    return tree_map(lambda x: xp.zeros((0,) + np.shape(x), dtype=xp.asarray(x).dtype), like)


def run(step, state, dt, nsteps, *, health, guard, traced=(), static=(), save_every=None, check_every=200,
        snapshot=None, health_takes_inputs=False) -> RunResult:
    """Advance ``state`` by ``nsteps`` steps of ``dt`` (s) from t = 0. The module docstring describes ``step``,
    ``health``, ``guard``, ``traced`` and ``static``. ``health_takes_inputs`` is for a check that needs the last
    two.

    With NumPy inputs a Python loop runs. A JAX array in the state, ``dt`` or ``traced`` makes it a jitted ``lax.scan``
    in chunks of at most ``check_every`` steps, with all three converted to float64 (a JAX array of less precision
    raises JaxPrecisionError); runs that differ only in their values share one compiled chunk. Snapshots are the states
    after steps save_every, 2·save_every, … ≤ nsteps, each passed through ``snapshot(state) -> pytree`` on the host
    (default: the whole state) and stacked.

    With some jaxlibs the loop compiled for a CPU can give wrong numbers under ``jax.grad`` and ``jax.jit``: see "Wrong
    numbers from the compiler" in the module docstring.

    ``guard`` is called at step 0 and at every stop point (``stop_points``), so a failure is reported at most
    ``check_every`` steps late, and one that recovers between two checks goes unseen. After a chunk it is skipped if
    every health value is a tracer; at step 0 it always runs. With jax 0.10: under ``jax.grad`` a boolean health value
    is concrete, so the guard runs, while a float one may be a tracer, which can be compared but not passed to
    ``float``; under ``jax.vmap`` over ``traced`` the guard after a chunk is skipped if every health value depends on
    the mapped input. A value that does not, such as the check of a field that ``traced`` leaves alone, stays
    concrete: the guard then runs, and ``bool`` of the others raises TracerBoolConversionError. One boolean for all
    fields avoids this. ``jax.jit`` of a function that calls ``run``, and ``jax.vmap`` over the state, raise a
    concretization error at step 0 if the guard needs concrete values.

    Raises ValueError for a bad ``nsteps``, ``save_every`` or ``check_every``. The stability limit on ``dt`` is the
    model's to check."""
    check_schedule(nsteps, save_every, check_every)
    if snapshot is None:
        snapshot = _identity
    leaves = _leaves((state, dt, traced))
    xp = namespace(*leaves)
    inputs = (traced, static) if health_takes_inputs else ()
    guard(0, dt, *health(xp, state, *inputs))
    stops = stop_points(nsteps, save_every, check_every)
    if any(is_jax_array(x) for x in leaves):
        return _run_jax(step, state, dt, nsteps, stops, health, guard, traced, static, save_every, snapshot,
                        health_takes_inputs)

    snaps, flux, n = [], None, 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for stop in stops:
            while n < stop:
                state, flux = step(state, n * dt, dt, traced, static)
                n += 1
            guard(n, dt, *health(np, state, *inputs))
            if save_every is not None and n % save_every == 0:
                snaps.append(snapshot(state))
    snapshots = None if save_every is None else _stack(np, snaps, None if snaps else snapshot(state))
    return RunResult(state, snapshots, flux, nsteps * dt)


_WITHOUT_FUSION_EMITTERS = {"xla_cpu_use_fusion_emitters": False}      # the module docstring says why


def _jax_chunk(*inputs):
    """The jitted chunk for ``inputs``: compiled without fusion emitters if JAX takes that option for a function of
    them, here and now, else as JAX does by default."""
    probe, protected, default = _jitted_chunks()
    try:
        probe(inputs)
    except ValueError:      # they are traced for a larger program
        return default
    return protected


@functools.lru_cache(maxsize=None)
def _jitted_chunks():
    """A probe that computes nothing and the chunk, both jitted without fusion emitters, and the chunk jitted as JAX
    does by default, which stands for all where the jaxlib does not know the option (built on first use; jax imported
    here).

    The chunk is a ``lax.scan`` of ``length`` steps of which the first ``n_active`` (at
    least 1) are kept: later iterations still compute a step, at the time of
    the last one kept, but ``jnp.where`` discards it. Masking with ``where`` rather than ``lax.cond`` keeps the loop
    as fast as an unmasked scan (``cond`` made the linear shallow-water model
    2.3× slower on CPU) and, unlike a ``fori_loop`` with a traced trip count,
    stays reverse-mode differentiable. The returned flux is that of the last
    kept step; the zeros it starts from are never returned."""
    import jax
    import jax.numpy as jnp

    def chunk(state, offset, n_active, dt, traced, *, step, health, static, length, health_takes_inputs):
        def advance(state, i):
            t = (offset + i).astype(jnp.float64) * dt
            return step(state, t, dt, traced, static)

        def body(carry, i):
            new = advance(carry[0], jnp.minimum(i, n_active - 1))
            keep = i < n_active
            return tree_map(lambda a, b: jnp.where(keep, a, b), new, carry), None

        steps = jnp.arange(length)
        _, flux = jax.eval_shape(advance, state, steps[0])
        flux = tree_map(lambda x: jnp.zeros(x.shape, x.dtype), flux)
        (state, flux), _ = jax.lax.scan(body, (state, flux), steps)
        return state, flux, health(jnp, state, *((traced, static) if health_takes_inputs else ()))

    jit = functools.partial(jax.jit, chunk, static_argnames=("step", "health", "static", "length",
                                                             "health_takes_inputs"))
    default = jit()
    try:    # compiled, not called: this asks the jaxlib also inside a transformation and under jax.disable_jit
        jax.jit(lambda: 0, compiler_options=_WITHOUT_FUSION_EMITTERS).lower().compile()
    except RuntimeError as error:
        if "No such compile option" not in str(error):      # not just a jaxlib without the option
            warnings.warn("the run loop runs without protection against wrong numbers from XLA, as the compiler could "
                          f"not be asked for the option: {error}", RuntimeWarning)
        return lambda inputs: 0, default, default
    # The probe returns a constant: an input may be NaN, which jax_debug_nans would report.
    return (jax.jit(lambda inputs: 0, compiler_options=_WITHOUT_FUSION_EMITTERS),
            jit(compiler_options=_WITHOUT_FUSION_EMITTERS), default)


def _run_jax(step, state, dt, nsteps, stops, health, guard, traced, static, save_every, snapshot,
             health_takes_inputs):
    import jax
    import jax.numpy as jnp

    # One compiled chunk length for the whole run: the longest gap between
    # stops (<= check_every). With save_every dividing check_every or the
    # reverse, every chunk is full except possibly the last.
    gaps = [b - a for a, b in zip([0] + stops[:-1], stops)]
    length = max(gaps, default=1)
    state, dt_j, traced = tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), (state, dt, traced))
    chunk = _jax_chunk(state, dt_j, traced)
    snaps, flux, n = [], None, 0
    for stop in stops:
        args = state, jnp.asarray(n, dtype=jnp.int64), jnp.asarray(stop - n, dtype=jnp.int64), dt_j, traced
        kwargs = dict(step=step, health=health, static=static, length=length, health_takes_inputs=health_takes_inputs)
        try:
            result = chunk(*args, **kwargs)
        except ValueError:
            # The step's own, which comes again below, or JAX's: what the step captures is traced. If that is being
            # differentiated, JAX has run the chunk before it refuses, so the first chunk runs twice.
            result = None
        if result is None:
            chunk = _jitted_chunks()[-1]
            result = chunk(*args, **kwargs)
        state, flux, healthy = result
        n = stop
        # Not any(): under jax.grad a float health value is a tracer, but the guard must still run.
        if not all(isinstance(x, jax.core.Tracer) for x in healthy):
            guard(n, dt, *healthy)
        if save_every is not None and n % save_every == 0:
            snaps.append(snapshot(state))
    snapshots = None if save_every is None else _stack(jnp, snaps, None if snaps else snapshot(state))
    return RunResult(state, snapshots, flux, nsteps * dt)
