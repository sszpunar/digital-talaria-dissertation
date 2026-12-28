"""
run_world.py
------------
Digital Talaria - the dose-response world a run is made in.

Every driver and training-log generator takes ``world``, defaulting to the
turnover world, and hands it to PhysiologyCohort. Three records say which world
made what is on disk:

  - a training-log or pretrain manifest carries the world and the central
    optimum C the draw used (manifest_fields), so a store of another world or
    another C is never reused;
  - an evaluation store of a non-default world carries LABEL_NAME. A store
    with no label is a turnover store, and the turnover world's files stay what
    they were;
  - the replicate matrix records the world in each run's meta.json and keeps
    a non-default world's runs apart.

C is threaded as the world is: every holder that takes the world takes
``central_optimum_au_per_day``, default DEFAULT_C, and hands it to
PhysiologyCohort; manifest_fields records the C a holder passes; an
evaluation store's label names a C other than the default; and the matrix
keeps a non-default C's runs apart.

A manifest also records the
generator constants src.simulation.settings_override has installed in the process (k and rho among them),
under settings_override.MANIFEST_KEY, and nothing when none is installed, so every manifest written at the
defaults is what it was; a store recorded under other overrides is not reused, and require_training_logs
refuses it as it refuses another world or C.
"""

from __future__ import annotations

import math
import os
from typing import Dict, Union

from src.data_gen import log_provenance
from src.simulation import ground_truth_physiology as gt
from src.simulation import settings_override   # the overrides in force, for the manifests

World = gt.DoseResponseWorld
WorldArg = Union[gt.DoseResponseWorld, str]
DEFAULT = World.TURNOVER

LABEL_NAME = "world.label"      # not *.json, so LogStore never reads it as a runner log

# The default C, bound at import as the draw's own default is bound at its
# definition (gt.draw_runner_physiology), so a holder built without a C draws as before.
DEFAULT_C = float(gt.CENTRAL_OPTIMUM_AU_PER_DAY)


def optimum(value: float) -> float:
    """C as a float; refused unless finite and positive, as World() refuses an unknown world."""
    c = float(value)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"central_optimum_au_per_day must be finite and positive, not {value!r}")
    return c


def world_of(holder: object) -> World:
    """The world holder was built in. One that was given none is in the default, as the constructors are."""
    return World(getattr(holder, "world", DEFAULT))


def optimum_of(holder: object) -> float:
    """The C holder was built with. One that was given none has the default, as the constructors do."""
    return optimum(getattr(holder, "central_optimum_au_per_day", DEFAULT_C))


def manifest_fields(world: WorldArg, central_optimum_au_per_day: float = DEFAULT_C) -> Dict[str, object]:
    """What a log or pretrain manifest says of the generator's settings: the world, and the C its holder passed to
    the draw, and the overrides installed in the process, when any is (settings_override.manifest_overrides,
    {} at the defaults)."""
    return {
        "world": World(world).value,
        "central_optimum_au_per_day": optimum(central_optimum_au_per_day),
        **settings_override.manifest_overrides(),
    }


def label_store(log_dir: str, world: WorldArg, central_optimum_au_per_day: float = DEFAULT_C) -> None:
    """Label an evaluation store before its first entry is written. The label's first line is the world; a C other
    than the default is its second. A store of the default world and C carries none, as before."""
    world, c = World(world), optimum(central_optimum_au_per_day)
    path = os.path.join(log_dir, LABEL_NAME)
    if world is DEFAULT and c == DEFAULT_C:
        log_provenance.remove_file(path)
        return
    os.makedirs(log_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(world.value + "\n" + ("" if c == DEFAULT_C else repr(c) + "\n"))


def _label_lines(log_dir: str) -> list:
    path = os.path.join(log_dir, LABEL_NAME)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f.read().strip().split("\n")]


def store_world(log_dir: str) -> str:
    """The world an evaluation store's label names."""
    lines = _label_lines(log_dir)
    return lines[0] if lines else DEFAULT.value


def store_optimum(log_dir: str) -> float:
    """The C an evaluation store's label names: the default when it names none."""
    lines = _label_lines(log_dir)
    return float(lines[1]) if len(lines) > 1 else DEFAULT_C


def require_store(log_dir: str, world: WorldArg, central_optimum_au_per_day: float = DEFAULT_C) -> None:
    """Refuse to re-evaluate an evaluation store of another world or another C."""
    wanted, found = World(world).value, store_world(log_dir)
    if found != wanted:
        raise ValueError(f"{log_dir} holds the {found!r} world's logs, not the {wanted!r} world's: "
                         "nothing evaluated.")
    wanted_c, found_c = optimum(central_optimum_au_per_day), store_optimum(log_dir)
    if found_c != wanted_c:
        raise ValueError(f"{log_dir} holds logs drawn at C {found_c!r}, not at C {wanted_c!r}: nothing evaluated.")


def require_training_logs(log_dir: str, world: WorldArg, central_optimum_au_per_day: float = DEFAULT_C) -> None:
    """Refuse to train on a shared training-log store whose manifest names another world or another C.
    A store with no manifest is of the default world and C."""
    wanted = World(world).value
    wanted_c = optimum(central_optimum_au_per_day)
    # The overrides in force, and the store's; a store with none recorded was made at the
    # defaults, as a store with no world was made in the default world
    wanted_o = settings_override.manifest_overrides().get(settings_override.MANIFEST_KEY)
    path = os.path.join(log_dir, log_provenance.MANIFEST_NAME)
    found, found_c, found_o = DEFAULT.value, DEFAULT_C, None
    if os.path.exists(path):
        manifest = log_provenance.read_manifest(path)
        if isinstance(manifest, dict):
            found = manifest.get("world", DEFAULT.value)
            found_c = manifest.get("central_optimum_au_per_day", DEFAULT_C)
            found_o = manifest.get(settings_override.MANIFEST_KEY)
    if found != wanted:
        raise ValueError(f"{log_dir} holds the {found!r} world's training logs, not the {wanted!r} world's: "
                         "nothing trained.")
    if found_c != wanted_c:
        raise ValueError(f"{log_dir} holds training logs drawn at C {found_c!r}, not at C {wanted_c!r}: "
                         "nothing trained.")
    if found_o != wanted_o:
        raise ValueError(f"{log_dir} holds training logs made under the overrides {found_o!r}, not under "
                         f"{wanted_o!r}: nothing trained.")
