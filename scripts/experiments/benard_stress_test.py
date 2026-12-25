"""What each face scheme takes out of the kinetic energy of convection between plates, dry or with rain, hydrostatic or
not. docs/benard_hierarchy.md explains the results.

One call makes one run and appends one JSON line to debug_data/benard/results.jsonl; --table prints all lines:

    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung boussinesq-dry --scheme upwind3
    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --table

A run spins up, averages in two halves, and then goes on for 5 time units twice, with the step dt and with dt/2, for the
error of the time step in the energy. If the wind outgrows the step, all of it starts again with half the step, at most
three times; then the line says that the run failed. --quick makes a tiny run that tests the script and nothing else,
and writes to quick.jsonl.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

# CPU: no other backend here has float64.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from climt_fv import CartesianGrid, mol_tendency  # noqa: E402
from climt_fv.benard import budget, cases, kinetic_energy, max_stable_dt, run, tendency  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "debug_data" / "benard"
RESTARTS = 3


class Rung(NamedTuple):
    """``case(cells, scheme, hydrostatic)`` gives (configuration, parameters, state); times in free-fall times."""

    case: Any
    spin_up: int
    average: int


RUNGS = {
    "boussinesq-dry": Rung(
        lambda cells, scheme, hydrostatic: cases.box(1e6, cells=cells, scheme=scheme, hydrostatic=hydrostatic),
        spin_up=40, average=40),
    # The kinetic energy still changes long after t = 100.
    "boussinesq-dilute": Rung(
        lambda cells, scheme, hydrostatic: cases.rainy(2e6, .38, levels=cells, scheme=scheme, hydrostatic=hydrostatic),
        spin_up=150, average=100),
}


def loss_by_direction(state, config):
    """The rate at which the face values of the winds take out kinetic energy as they are carried along z, and along x
    and y. The two add up to the ``scheme_loss`` of ``tendency``.

    Each is the wind times what the transport in that direction takes from it more than with "centred2". The parts of
    "centred2" move kinetic energy, but in sum take out none."""
    xp = jax.numpy
    nz, ny, nx = config.shape
    periodic = (False, True, True)
    cells = CartesianGrid(config.shape, config.spacing, periodic)
    winds = [wind / d for wind, d in zip((state.w, state.v, state.u), config.spacing)]          # along z, y and x

    walls = "extrapolate" if "winds" in config.extrapolate else "lower_order"

    def between_levels(c):
        end = xp.zeros_like(c[..., :1, :, :])
        return xp.concatenate([end, (c[..., :-1, :, :] + c[..., 1:, :, :]) / 2, end], axis=-3)

    # Every component on its own cells, with the winds averaged to their faces.
    moved = [(c, cells, [(xp.roll(wind, 1, axis) + wind) / 2 for wind in winds])
             for c, axis in ((state.u, -1), (state.v, -2))]
    if not config.hydrostatic:                                    # w is not in the kinetic energy of that model
        levels = CartesianGrid((nz + 1, ny, nx), config.spacing, periodic)
        moved.append((state.w, levels, [between_levels(wind) for wind in winds]))

    def loss(axis):
        def rate(c, grid, wind, scheme):
            return mol_tendency(c, 1.0, [wind], grid, axes=[axis], scheme=scheme, walls=walls)[0]

        return sum(xp.sum(c * (rate(c, grid, across[axis], "centred2")
                               - rate(c, grid, across[axis], config.momentum_scheme)), axis=(-3, -2, -1))
                   for c, grid, across in moved) / (nz * ny * nx)

    return loss(-3), loss(-2) + loss(-1)


def _gained(name, before, after):
    return float(getattr(after.ledger, name) - getattr(before.ledger, name))


def measure(config, params, state, steps, spin_up, average, last):
    """The measured part of a line, from runs with ``steps`` steps per time unit; the times are whole numbers of units,
    ``average`` an even one."""
    def advance(state, units, steps, **options):
        return run(state, config, params, 1 / steps, units * steps, check_every=steps, **options)

    # One half after the other, with a snapshot in every time unit.
    begin = advance(jax.tree.map(jax.numpy.asarray, state), spin_up, steps).state
    halves = [advance(begin, average // 2, steps, save_every=steps)]
    halves.append(advance(halves[0].state, average // 2, steps, save_every=steps))
    middle, end = (half.state for half in halves)
    on_the_way = jax.tree.map(lambda *a: jax.numpy.concatenate(a), *(half.snapshots for half in halves))
    rates, parts = jax.jit(lambda states: (tendency(states, config, params).ledger, loss_by_direction(states, config)))(
        on_the_way)
    gap = float(abs(sum(parts) - rates.scheme_loss).max() / rates.friction.max())
    if gap > 1e-12:
        raise RuntimeError(f"the losses by direction miss the loss to the scheme by {gap:.1e} of friction")

    def ratio(before, after):
        return _gained("scheme_loss", before, after) / _gained("friction", before, after)

    terms = budget(begin, end, config, params, average)
    line = {name: float(terms[name]) if name in terms else None for name in (
        "nusselt_lower", "nusselt_work", "nusselt_friction", "unexplained_heat", "unexplained_water")}
    finer = [advance(end, last, n).state for n in (steps, 2 * steps)]
    return {
        **line,
        "scheme_over_friction": ratio(begin, end),
        "scheme_over_friction_halves": [ratio(begin, middle), ratio(middle, end)],
        # At dt and at dt/2, from the same state, and the friction over the same time.
        "unexplained_energy": [float(budget(end, after, config, params, last)["unexplained_energy"])
                               for after in finer],
        "friction": [_gained("friction", end, after) for after in finer],
        # From the snapshots: means over the halves; root mean squares of u, v and w; what the scheme takes out in z and
        # in x and y, over friction; the smallest q.
        "kinetic_energy": [float(kinetic_energy(half.snapshots, config).mean()) for half in halves],
        "rms_wind": [float(((wind**2).sum() / on_the_way.b.size)**0.5) for wind in on_the_way[:3]],
        "loss_by_direction_over_friction": [float(part.sum() / rates.friction.sum()) for part in parts],
        "min_q": float(on_the_way.q.min()) if config.moist else None,
    }


def stress(rung, scheme, limiter=None, hydrostatic=False, cells=24, start=0, quick=False, extrapolate=()):
    """One run as a dict: the line of the results. ``start`` numbers the initial states of a rung."""
    started = time.time()
    case, *times = RUNGS[rung]
    if quick:
        cells, times = 8, (1, 2)
    config, params, state = case(cells, scheme, hydrostatic)
    config = replace(config, limiter=limiter, extrapolate=extrapolate)
    if start:
        # The noise in b is independent from column to column, so that another order of them is another draw.
        state = state._replace(b=state.b[..., np.random.default_rng(start).permutation(config.shape[-1])])
    steps = math.ceil(1 / max_stable_dt(config, params))
    line = {"rung": rung, "scheme": scheme, "limiter": limiter, "hydrostatic": hydrostatic, "cells": cells,
            "start": start, "quick": quick, "extrapolate": list(config.extrapolate)}
    for restarts in range(RESTARTS + 1):
        line.update(dt=1 / steps, restarts=restarts)
        try:
            line.update(measure(config, params, state, steps, *times, 1 if quick else 5))
            break
        except FloatingPointError as error:
            if restarts == RESTARTS:
                line["failed"] = str(error)
            steps *= 2
    commit = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT, capture_output=True,
                            text=True)
    return {**line, "seconds": round(time.time() - started, 1), "commit": commit.stdout.strip()}


def _number(value, form):
    return "–" if value is None else format(value, form)


def _pair(values, form):
    return ", ".join(format(value, form) for value in values)


# Heading and content of the columns of measured values. The energy error is over the friction in the same time.
COLUMNS = {
    "scheme/friction": lambda line: f"{line['scheme_over_friction']:+.4f}",
    "its halves": lambda line: _pair(line["scheme_over_friction_halves"], "+.4f"),
    "Nu lower": lambda line: f"{line['nusselt_lower']:.3f}",
    "Nu work": lambda line: _number(line["nusselt_work"], ".3f"),
    "Nu friction": lambda line: _number(line["nusselt_friction"], ".3f"),
    "its parts in z, in x and y": lambda line: _pair(line["loss_by_direction_over_friction"], "+.4f"),
    "rms u, v, w": lambda line: _pair(line["rms_wind"], ".3g"),
    "kinetic energy, halves": lambda line: _pair(line["kinetic_energy"], ".2e"),
    "energy error/friction at dt, dt/2": lambda line: _pair(
        [error / friction for error, friction in zip(line["unexplained_energy"], line["friction"])], "+.1e"),
    "heat error": lambda line: f"{line['unexplained_heat']:.0e}",
    "water error": lambda line: _number(line["unexplained_water"], ".0e"),
    "smallest q": lambda line: _number(line["min_q"], ".3f"),
}


def table(lines):
    """The lines as a Markdown table: a dash for what a rung does not have, the message for a run that failed."""
    def faces(line):
        fields = line.get("extrapolate")                         # lines older than this option do not have it
        return " ".join(filter(None, (line["scheme"], line["limiter"]))) + (
            f", extrapolated {' '.join(fields)}" if fields else "")

    def key(line):
        return (list(RUNGS).index(line["rung"]), line["hydrostatic"], line["scheme"], line["limiter"] or "",
                line.get("extrapolate", []), line["cells"], line["start"])

    head = ["rung", "model", "scheme", "cells", "start", *COLUMNS, "dt", "restarts", "seconds"]
    rows = [head, ["---"] * len(head)]
    for line in sorted(lines, key=key):
        if "failed" in line:
            measured = [f"failed: {line['failed']}".replace("|", "\\|")] + ["–"] * (len(COLUMNS) - 1)
        else:
            measured = [content(line) for content in COLUMNS.values()]
        rows.append([line["rung"].removeprefix("boussinesq-"), "hydrostatic" if line["hydrostatic"] else "full",
                     faces(line), str(line["cells"]), str(line["start"]),
                     *measured,
                     f"{line['dt']:.4f}", str(line["restarts"]), f"{line['seconds']:.0f}"])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rung", choices=RUNGS)
    parser.add_argument("--scheme", help="of climt_fv.reconstruct, for the winds and the scalars")
    parser.add_argument("--limiter", choices=["monotone"], help="acts on b and q, not on the winds")
    parser.add_argument("--extrapolate", nargs="+", choices=["b", "q", "winds"], default=[], help="fields whose values "
                        "are extrapolated beyond the plates (default: none)")
    parser.add_argument("--hydrostatic", action="store_true")
    parser.add_argument("--cells", type=int, default=24, help="levels between the plates (default: 24)")
    parser.add_argument("--start", type=int, default=0, help="another number is another draw of the initial noise")
    parser.add_argument("--quick", action="store_true", help="8 levels and a few time units")
    parser.add_argument("--table", action="store_true", help="print the results and run nothing")
    parser.add_argument("--output", type=Path, help="the file of the results (default: results.jsonl in "
                        "debug_data/benard, or quick.jsonl with --quick)")
    options = parser.parse_args(arguments)
    output = options.output or RESULTS / ("quick.jsonl" if options.quick else "results.jsonl")
    if options.table:
        print(table(json.loads(line) for line in output.read_text().splitlines()))
        return
    if not (options.rung and options.scheme):
        parser.error("give --rung and --scheme, or --table")
    line = stress(options.rung, options.scheme, options.limiter, options.hydrostatic, options.cells, options.start,
                  options.quick, tuple(options.extrapolate))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as file:
        file.write(json.dumps(line) + "\n")
    if "failed" in line:
        sys.exit(f"failed after {line['restarts']} restarts: {line['failed']}")
    print(table([line]))


if __name__ == "__main__":
    main()
