"""What each face scheme takes out of the kinetic energy of convection, hydrostatic or not: between plates, dry or with
rain (the rungs boussinesq-*), and in the compressible box, dry, dilute or with vapour that has weight (box-*).
docs/benard_hierarchy.md explains the results.

One call makes one run and appends one JSON line to debug_data/benard/results.jsonl; --table prints all lines:

    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung boussinesq-dry --scheme upwind3
    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --table

A run spins up, averages in two halves, and then goes on for 5 time units twice, with the step dt and with dt/2, for the
error of the time step in the energy. If the wind outgrows the step, all of it starts again with half the step, at most
three times; then the line says that the run failed. --quick makes a tiny run that tests the script and nothing else,
and writes to quick.jsonl.

A box rung runs on the grid and forcing of ``cases.compressible_box``. Every run of a rung and model starts from one
state, spun up for 18 h with "upwind3" and kept as debug_data/benard/spinup-<rung>-<model>.npz; the run that finds none
makes it, and --spin-up makes it and nothing else. A run takes 2 h with its own scheme, averages over 4 h in two halves,
and goes on for 200 s from the end with dt and with dt/2. A wind that outgrows the step, or a step that ``box.run``
refuses as too long, restarts it from the spun-up state, as above. With --quick: a tiny grid, minutes of model time,
and the spin-up in the folder of --output (in a temporary one, if that is debug_data/benard).

    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung box-full --spin-up
    PYTHONPATH=$PWD python scripts/experiments/benard_stress_test.py --rung box-full --scheme upwind3 --hydrostatic
"""

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

# CPU: no other backend here has float64.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from climt_fv import CartesianGrid, Transport, mol_tendency  # noqa: E402
from climt_fv.benard import box, budget, cases, kinetic_energy, max_stable_dt, run, tendency  # noqa: E402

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
                               - rate(c, grid, across[axis], config.momentum.scheme)), axis=(-3, -2, -1))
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
    # One snapshot after the other: all at once they would need 22 GB on 64 levels.
    rates, parts = jax.lax.map(lambda state: (tendency(state, config, params).ledger, loss_by_direction(state, config)),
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
    limited = Transport(scheme, limiter)
    config = replace(config, b=limited, q=limited, extrapolate=extrapolate)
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
    return {**line, "seconds": round(time.time() - started, 3), "commit": _commit()}


def _commit():
    done = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"], cwd=ROOT, capture_output=True,
                          text=True)
    return done.stdout.strip()


# The compressible box.

class BoxTimes(NamedTuple):
    """``unit`` in s; the others in units. ``gap`` is the time of the runs for the energy gap."""

    unit: float
    spin_up: int
    settle: int
    average: int        # even: two halves
    gap: int


BOX_RUNGS = {"box-dry": "dry", "box-dilute": "dilute", "box-full": "full"}
BOX_TIMES = BoxTimes(200., spin_up=324, settle=36, average=72, gap=1)          # 18 h, 2 h, 4 h, 200 s
QUICK_TIMES = BoxTimes(20., spin_up=12, settle=3, average=6, gap=1)
QUICK_CELLS = (8, 6, 6)
ENTROPY_TEMPERATURE = 300.      # K: productions of entropy times this are in W/m2
# What box_measure gives.
BOX_MEASURED = ("heat_from_ground", "rain", "returned_heat", "energy_change", "mixing_production", "scheme_share",
                "largest_w", "energy_gap", "entropy_gap", "mass_gap", "min_vapour", "negative_vapour_mass")


def box_case(kind, scheme, limiter, hydrostatic, quick):
    cells = {"cells": QUICK_CELLS} if quick else {}
    return cases.compressible_box(kind, hydrostatic=hydrostatic, scheme=scheme, limiter=limiter, **cells)


def box_steps(state, config, params, column, unit):
    """Steps in ``unit`` seconds that are stable at ``state``."""
    return math.ceil(unit / float(box.max_stable_dt(state, config, params, column)))


def box_advance(state, config, params, column, unit, units, steps, **options):
    """``box.run`` over ``units`` times ``unit`` seconds with ``steps`` steps in each, on JAX."""
    return box.run(jax.tree.map(jax.numpy.asarray, state), config, params, column, unit / steps, units * steps,
                   check_every=steps, **options)


def restarted(attempt, steps):
    """``attempt(steps)``, with twice the steps after each FloatingPointError or refusal of a step as too long, at most
    RESTARTS times:
    (result or None, the steps of the last attempt, restarts, the last error or None)."""
    for restarts in range(RESTARTS + 1):
        try:
            return attempt(steps), steps, restarts, None
        except (FloatingPointError, ValueError) as error:
            # box.run refuses a step that has become too long with a ValueError that starts "dt = ".
            if isinstance(error, ValueError) and not str(error).startswith("dt = "):
                raise
            if restarts == RESTARTS:
                return None, steps, restarts, error
            steps *= 2


def spin_up_path(rung, hydrostatic, quick, folder):
    model = "hydrostatic" if hydrostatic else "full"
    return folder / f"{'quick-' if quick else ''}spinup-{rung}-{model}.npz"


def spin_up(rung, hydrostatic, quick, folder):
    """(spun-up state with an empty ledger and no entropy budget, about): from the file of ``rung`` and model in
    ``folder``, which is made if missing. ``about`` holds the commit, dt, restarts and seconds that made it.

    Raises ValueError for a file made with other arguments, and FloatingPointError if the run fails four times."""
    times = QUICK_TIMES if quick else BOX_TIMES
    config, params, column, state = box_case(BOX_RUNGS[rung], "upwind3", None, hydrostatic, quick)
    config = replace(config, entropy=False)
    state = state._replace(ledger=box.zero_ledger(config))
    arguments = json.loads(json.dumps({
        "rung": rung, "hydrostatic": hydrostatic, "cells": config.dycore.shape, "spacing": config.dycore.spacing,
        "scheme": "upwind3", "limiter": None, "entropy": False, "seconds": times.unit * times.spin_up,
        "params": jax.tree.map(float, {**params._asdict(), "planet": None})}))
    paths, structure = jax.tree_util.tree_flatten_with_path(state)
    names = [jax.tree_util.keystr(path) for path, _ in paths]
    file = spin_up_path(rung, hydrostatic, quick, folder)
    if file.exists():
        with np.load(file) as saved:
            made_with = json.loads(str(saved["arguments"]))
            if made_with != arguments:
                raise ValueError(f"{file} was made with other arguments, {made_with}, not {arguments}: move it away")
            return jax.tree_util.tree_unflatten(structure, [saved[name] for name in names]), \
                json.loads(str(saved["about"]))

    started = time.time()

    def attempt(steps):
        return box_advance(state, config, params, column, times.unit, times.spin_up, steps).state

    spun, steps, restarts, error = restarted(attempt, box_steps(state, config, params, column, times.unit))
    if error:
        raise FloatingPointError(f"spin-up of {rung} failed after {restarts} restarts: {error}")
    spun = spun._replace(ledger=box.zero_ledger(config))
    about = {"commit": _commit(), "dt": times.unit / steps, "restarts": restarts,
             "seconds": round(time.time() - started, 3)}
    folder.mkdir(parents=True, exist_ok=True)
    half_written = file.with_name(f"{file.stem}.{os.getpid()}.tmp.npz")
    np.savez(half_written, arguments=json.dumps(arguments), about=json.dumps(about),
             **{name: np.asarray(leaf) for name, leaf in zip(names, jax.tree.leaves(spun))})
    os.replace(half_written, file)
    return spun, about


def box_measure(config, params, column, state, steps, times):
    """The measured part of a box line, from the spun-up ``state`` with the empty ledger of ``config`` but no entropy
    budget, with ``steps`` steps per unit. Averaged values are [over the whole, first half, second half]."""
    def advance(state, config, units, steps=steps, **options):
        return box_advance(state, config, params, column, times.unit, units, steps, **options)

    plain = replace(config, entropy=False)
    settled = advance(state._replace(ledger=box.zero_ledger(plain)), plain, times.settle).state
    begin = settled._replace(ledger=box.zero_ledger(config))
    half = times.average // 2
    halves = [advance(begin, config, half, save_every=steps)]
    halves.append(advance(halves[0].state, config, half, save_every=steps))
    middle, end = (result.state for result in halves)

    def over(before, after, units):
        seconds = units * times.unit

        def rate(name):
            return _gained(name, before, after) / seconds

        gaps = box.budget(before, after, config, params, column, seconds)
        values = {
            "heat_from_ground": float(jax.numpy.mean(before.slab.energy - after.slab.energy)) / seconds,
            "rain": float(params.planet.latent_ref) * rate("rain"),
            "returned_heat": rate("returned"),
            "energy_change": rate("radiation") + rate("lid_heat") + float(gaps["energy"]),
            "mixing_production": None, "scheme_share": None}
        if config.entropy:
            produced = {name: float(after.ledger.entropy.production[name] - value) / seconds
                        for name, value in before.ledger.entropy.production.items()}
            values["mixing_production"] = ENTROPY_TEMPERATURE * produced["scheme: mixing"]
            values["scheme_share"] = ((produced["scheme: returned heat"] + produced["scheme: mixing"])
                                      / sum(produced.values()))
        return values, gaps

    spans = [over(begin, end, times.average), over(begin, middle, half), over(middle, end, half)]
    whole = spans[0][1]
    line = {name: None if value is None else [values[name] for values, _ in spans]
            for name, value in spans[0][0].items()}
    line["mass_gap"] = float(whole["mass"])
    line["entropy_gap"] = ENTROPY_TEMPERATURE * float(whole["entropy"]) if config.entropy else None

    # From the snapshots of the average.
    air = [result.snapshots.air for result in halves]
    # A hydrostatic state does not hold w.
    line["largest_w"] = None if config.dycore.hydrostatic else max(float(abs(a.w).max()) for a in air)
    line["min_vapour"] = line["negative_vapour_mass"] = None
    if config.kind != "dry":
        vapour = np.concatenate([np.asarray(a.water[0]) for a in air])          # (time, level, y, x), kg/m2
        mass = np.concatenate([np.asarray(a.mass) for a in air])
        line["min_vapour"] = float(min((vapour / mass).min(), 0.))
        line["negative_vapour_mass"] = float(np.minimum(vapour, 0.).sum(axis=1).mean())

    # At dt and at dt/2, from the same state.
    line["energy_gap"] = [
        float(box.budget(end, advance(end, config, times.gap, n).state, config, params, column,
                         times.gap * times.unit)["energy"]) for n in (steps, 2 * steps)]
    return line


def box_stress(rung, scheme, limiter, hydrostatic, quick, folder):
    """One run of a box rung as a dict: the line of the results. ``folder`` holds the spun-up state."""
    times = QUICK_TIMES if quick else BOX_TIMES
    spun, about = spin_up(rung, hydrostatic, quick, folder)
    started = time.time()
    config, params, column, _ = box_case(BOX_RUNGS[rung], scheme, limiter, hydrostatic, quick)
    state = spun._replace(ledger=box.zero_ledger(config))
    result, steps, restarts, error = restarted(
        lambda steps: box_measure(config, params, column, state, steps, times),
        box_steps(state, config, params, column, times.unit))
    line = {"rung": rung, "scheme": scheme, "limiter": limiter, "hydrostatic": hydrostatic,
            "cells": list(config.dycore.shape), "quick": quick, "dt": times.unit / steps, "restarts": restarts,
            **({"failed": str(error)} if error else result)}
    return {**line, "seconds": round(time.time() - started, 3), "commit": _commit(),
            "spin_up_seconds": about["seconds"], "spin_up_commit": about["commit"],
            "spin_up_restarts": about["restarts"], "spin_up_dt": about["dt"]}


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


def _markdown(head, rows):
    return "\n".join("| " + " | ".join(row) + " |" for row in [head, ["---"] * len(head), *rows])


def _failure(line, columns):
    """The cells of the measured values of a line that failed."""
    return [f"failed: {line['failed']}".replace("|", "\\|")] + ["–"] * (len(columns) - 1)


def _boussinesq_table(lines):
    def faces(line):
        fields = line.get("extrapolate")                         # lines older than this option do not have it
        return " ".join(filter(None, (line["scheme"], line["limiter"]))) + (
            f", extrapolated {' '.join(fields)}" if fields else "")

    def key(line):
        return (list(RUNGS).index(line["rung"]), line["hydrostatic"], line["scheme"], line["limiter"] or "",
                line.get("extrapolate", []), line["cells"], line["start"])

    rows = []
    for line in sorted(lines, key=key):
        measured = _failure(line, COLUMNS) if "failed" in line else [content(line) for content in COLUMNS.values()]
        rows.append([line["rung"].removeprefix("boussinesq-"), "hydrostatic" if line["hydrostatic"] else "full",
                     faces(line), str(line["cells"]), str(line["start"]),
                     *measured,
                     f"{line['dt']:.4f}", str(line["restarts"]), f"{line['seconds']:.0f}"])
    return _markdown(["rung", "model", "scheme", "cells", "start", *COLUMNS, "dt", "restarts", "seconds"], rows)


def _averaged(values, form):
    """"whole (first half, second half)"."""
    if values is None:
        return "–"
    whole, *halves = values
    return f"{whole:{form}} ({_pair(halves, form)})"


# Heading and content of the box's columns of measured values: heat in W/m2, rain as latent heat, productions and the
# entropy gap times 300 K.
BOX_COLUMNS = {
    "heat from the ground (W/m2)": lambda line: _averaged(line["heat_from_ground"], ".1f"),
    "rain (W/m2)": lambda line: _averaged(line["rain"], ".1f"),
    "returned heat (W/m2)": lambda line: _averaged(line["returned_heat"], "+.2f"),
    "change of energy (W/m2)": lambda line: _averaged(line["energy_change"], "+.1f"),
    "scheme: mixing x 300 K (W/m2)": lambda line: _averaged(line["mixing_production"], "+.2f"),
    "scheme's share (1)": lambda line: _averaged(line["scheme_share"], "+.3f"),
    "largest w (m/s)": lambda line: _number(line["largest_w"], ".1f"),
    "energy gap at dt, dt/2 (W/m2)": lambda line: _pair(line["energy_gap"], "+.1e"),
    "entropy gap x 300 K (W/m2)": lambda line: _number(line["entropy_gap"], "+.1e"),
    "mass gap (kg/m2)": lambda line: f"{line['mass_gap']:+.0e}",
    "most negative vapour (1)": lambda line: _number(line["min_vapour"], ".1e"),
    "negative vapour mass (kg/m2)": lambda line: _number(line["negative_vapour_mass"], ".1e"),
}


def _box_table(lines):
    def key(line):
        return (list(BOX_RUNGS).index(line["rung"]), line["hydrostatic"], line["scheme"], line["limiter"] or "",
                line["cells"])

    rows = []
    for line in sorted(lines, key=key):
        measured = (_failure(line, BOX_COLUMNS) if "failed" in line
                    else [content(line) for content in BOX_COLUMNS.values()])
        rows.append([BOX_RUNGS[line["rung"]], "hydrostatic" if line["hydrostatic"] else "full",
                     " ".join(filter(None, (line["scheme"], line["limiter"]))), "x".join(map(str, line["cells"])),
                     *measured, f"{line['dt']:.3f}", str(line["restarts"]), f"{line['seconds']:.0f}"])
    return _markdown(["rung", "model", "scheme", "cells", *BOX_COLUMNS, "dt (s)", "restarts", "seconds"], rows)


def table(lines):
    """The lines as Markdown: a table of the Boussinesq rungs and one of the box's, with a dash for what a rung does not
    have and the message for a run that failed."""
    lines = list(lines)
    boxes = [line for line in lines if line["rung"] in BOX_RUNGS]
    others = [line for line in lines if line["rung"] not in BOX_RUNGS]
    parts = [_boussinesq_table(others)] if others or not boxes else []
    return "\n\n".join(parts + ([_box_table(boxes)] if boxes else []))


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rung", choices=[*RUNGS, *BOX_RUNGS])
    parser.add_argument("--scheme", help="of climt_fv.reconstruct, for the winds and the scalars")
    parser.add_argument("--limiter", choices=["monotone"], help="acts on b and q, or the box's entropy and water, "
                        "not on the winds")
    parser.add_argument("--extrapolate", nargs="+", choices=["b", "q", "winds"], default=[], help="fields whose values "
                        "are extrapolated beyond the plates (default: none)")
    parser.add_argument("--hydrostatic", action="store_true")
    parser.add_argument("--cells", type=int, help="levels between the plates (default: 24); not for the box")
    parser.add_argument("--start", type=int, default=0, help="another number is another draw of the initial noise")
    parser.add_argument("--quick", action="store_true", help="a small grid and a short time")
    parser.add_argument("--spin-up", action="store_true", help="make the spun-up state of a box rung, and nothing else")
    parser.add_argument("--table", action="store_true", help="print the results and run nothing")
    parser.add_argument("--output", type=Path, help="the file of the results (default: results.jsonl in "
                        "debug_data/benard, or quick.jsonl with --quick)")
    options = parser.parse_args(arguments)
    output = options.output or RESULTS / ("quick.jsonl" if options.quick else "results.jsonl")
    if options.table:
        print(table(json.loads(line) for line in output.read_text().splitlines()))
        return
    if not (options.rung and (options.scheme or options.spin_up)):
        parser.error("give --rung and --scheme, or --table")
    if options.rung in BOX_RUNGS:
        if options.cells is not None or options.start or options.extrapolate:
            parser.error("--cells, --start and --extrapolate are not for the box")
        # A quick spin-up stays out of debug_data/benard.
        scratch = options.quick and output.parent.resolve() == RESULTS.resolve()
        if options.spin_up and scratch:
            parser.error("--spin-up --quick needs an --output outside debug_data/benard")
        with tempfile.TemporaryDirectory() if scratch else contextlib.nullcontext() as temporary:
            folder = Path(temporary) if scratch else output.parent if options.quick else RESULTS
            if options.spin_up:
                about = spin_up(options.rung, options.hydrostatic, options.quick, folder)[1]
                print(f"{spin_up_path(options.rung, options.hydrostatic, options.quick, folder)}: {about}")
                return
            line = box_stress(options.rung, options.scheme, options.limiter, options.hydrostatic, options.quick, folder)
    elif options.spin_up:
        parser.error("--spin-up is for the box rungs")
    else:
        line = stress(options.rung, options.scheme, options.limiter, options.hydrostatic, options.cells or 24,
                      options.start, options.quick, tuple(options.extrapolate))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as file:
        file.write(json.dumps(line) + "\n")
    if "failed" in line:
        sys.exit(f"failed after {line['restarts']} restarts: {line['failed']}")
    print(table([line]))


if __name__ == "__main__":
    main()
