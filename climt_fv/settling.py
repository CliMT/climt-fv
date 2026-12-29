"""Rain, or anything else that falls, through the layers of a column in one implicit step.

A drop can cross many layers in one step, so what leaves a layer is what falls at the speed of the rain that is there
at the end of the step. The layers are solved one after the other from the top. What the rain gains and loses on its
way is the caller's: an argument that returns amounts. This module knows no physics.
"""

from typing import Any, NamedTuple

import numpy as np

from climt_fv._xp import namespace, tree_map

# From the largest possible value, Newton's method comes down to the solution without passing it. These steps reach
# round-off at Courant numbers up to 1000 and exponents up to 1.
_NEWTON_STEPS = 10


class Settled(NamedTuple):
    held: Any      # (n, ncol), kg/m2 in each layer after the step
    through: Any   # (n + 1, ncol), kg/m2 that fell through each interface; [0] reached the ground, [n] is 0
    report: Any    # what ``exchange`` reported, with the layers along axis 0


def settle_column(content, depth, dt, speed, exchange=None, layers=None, passes=2) -> Settled:
    """Let ``content``, ``(n, ncol)`` in kg/m2, fall for ``dt`` seconds through layers of ``depth`` m, layer 0 at the
    ground.

    ``speed`` is ``(factor, exponent, least)``: a content of c kg/m3 falls with factor * max(c, least)^exponent m/s.
    ``factor`` is a number or one for each layer, ``(n, ncol)``. No length of the step makes anything negative.

    ``exchange(layer, held, available) -> (gain, report)`` says what forms in a layer less what is lost, kg/m2, for
    example rain from cloud less rain that evaporates. ``layer`` is that layer's part of ``layers``, a tree of arrays
    with the layers along axis 0. ``held`` is the present estimate of what is in the layer at the end, ``available``
    what it had at the start and what fell in. ``gain`` must not be below ``-available``. ``exchange`` is
    called ``passes`` times in each layer: first with what would be held without it, then with what is held after the
    gain of the call before. One call sees no rain that forms in the layer itself; more than two change little.

    Content below 0 neither falls nor counts as available. It stays in its layer. The content is kept to round-off:
    ``held + through[:-1] = content + through[1:] + gain``.

    On JAX arrays ``exchange`` is traced. Call this under ``jax.jit`` then: outside it, every call compiles the loop
    over the layers again.
    """
    factor, exponent, least = speed
    leaves = _leaves(layers)
    _check(content, depth, speed, exchange, leaves, passes)
    xp = namespace(content, depth, dt, factor, exponent, least, *leaves)

    def one_layer(above, column):
        content, depth, factor, layer = column
        available = xp.maximum(content, 0.) + above
        solve = _solver(dt / depth, depth, factor, exponent, least, xp)
        gain, report, held = 0., None, solve(available)
        for _ in range(passes if exchange else 0):
            gain, report = exchange(layer, held, available)
            held = solve(available + gain)
        through = available + gain - held
        return through, (held + xp.minimum(content, 0.), through, report)

    if xp is np:
        content, depth, factor = np.asarray(content), np.asarray(depth), np.broadcast_to(factor, np.shape(content))
        above, rows = np.zeros(content.shape[1]), []
        for k in reversed(range(len(content))):
            above, row = one_layer(above, (content[k], depth[k], factor[k], _part(layers, k)))
            rows.append(row)
        held, through, report = zip(*reversed(rows))
        held, through = np.stack(held), np.stack(through)
        report = None if report[0] is None else tree_map(lambda *x: np.stack(x), *report)
    else:
        from jax import lax
        content, depth = xp.asarray(content, dtype=float), xp.asarray(depth, dtype=float)
        factor = xp.broadcast_to(xp.asarray(factor, dtype=float), content.shape)
        _, (held, through, report) = lax.scan(one_layer, xp.zeros(content.shape[1]), (content, depth, factor, layers),
                                              reverse=True)
    return Settled(held, xp.concatenate([through, xp.zeros((1, content.shape[1]))]), report)


def _solver(rate, depth, factor, exponent, least, xp):
    """The function that finds the r of r + rate V(r / depth) r = total, and gives a total that is not above 0 back."""

    def solve(total):
        r = there = xp.maximum(total, 0.)
        for _ in range(_NEWTON_STEPS):
            out = rate * factor * xp.maximum(r / depth, least)**exponent
            slope = 1. + out * xp.where(r > least * depth, 1. + exponent, 1.)
            r = r - (r + out * r - there) / slope
        return xp.where(total > 0, r, total)

    return solve


def _leaves(tree):
    """The arrays of a tree of tuples, lists and dicts."""
    if tree is None:
        return []
    if isinstance(tree, dict):
        return [leaf for part in tree.values() for leaf in _leaves(part)]
    if isinstance(tree, (tuple, list)):
        return [leaf for part in tree for leaf in _leaves(part)]
    return [tree]


def _part(tree, k):
    return None if tree is None else tree_map(lambda a: None if a is None else a[k], tree)


def _check(content, depth, speed, exchange, leaves, passes):
    shape = np.shape(content)
    if len(shape) != 2 or not shape[0]:
        raise ValueError(f"content needs the shape (n, ncol), with one layer or more; got {shape}")
    if np.shape(depth) != shape:
        raise ValueError(f"depth needs the shape of content, {shape}; got {np.shape(depth)}")
    factor, exponent, least = speed
    if np.shape(factor) not in ((), shape):
        raise ValueError(f"the factor of speed is a number or has the shape of content, {shape}; got "
                         f"{np.shape(factor)}")
    if isinstance(exponent, (int, float)) and exponent < 0:
        raise ValueError(f"the exponent of speed must not be below 0: more must not fall more slowly; got {exponent}")
    if isinstance(least, (int, float)) and least <= 0:
        raise ValueError(f"the least content of speed must be above 0: a power has no slope there; got {least}")
    if any(np.shape(leaf)[:1] != shape[:1] for leaf in leaves):
        raise ValueError(f"every array in layers needs {shape[0]} layers along axis 0")
    if passes < 1:
        raise ValueError(f"passes must be 1 or more; got {passes}")
