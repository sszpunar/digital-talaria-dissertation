"""
replicate_matrix.py
-------------------
Digital Talaria – Replicate Matrix

Runs every configuration under each of five training seeds, and each trained
model through the 20 simulated weeks under each of 30 replicate seeds:
18 configurations x 5 training seeds x 30 replicates = 2,700 runs, serially.

Seed pairs
    The matrix runs every configuration at each of five one-to-one (training
    seed, replicate seed) pairs, SEED_PAIRS: (42, 42), (1042, 43), (2042, 44),
    (3042, 45), (4042, 46). A cell is one configuration at one pair's training
    seed, and runs that pair's one replicate: 5 runs per configuration. Each
    additional pair repeats both seeds, so the model's and the world's
    randomness are not crossed. The analysis resamples the five pairs.

Seeds
    training seed t     TRAINING_SEEDS. The model's own randomness: initial
                        weights, shuffling, subsampling and training-time
                        dropout, through each simulation's seed parameter.
                        The training logs are not reseeded: like the cohort
                        and the split, they are the same for every t.
    replicate seed r    REPLICATE_SEEDS. Every source of randomness in the
                        20 weeks (seeding.replicate_seed), and the MC Dropout
                        masks in the TFN arms.
    Run (t, r) is the model trained with t, evaluated with r. A given r is
    the same in every configuration and under every t, so every arm meets the
    same simulated runners. (42, 42) is the run each module's own CLI makes.

Cells
    Each (configuration, t) is a cell, run in a process of its own, so no
    run depends on what ran before it. A cell trains once, then for each of
    its replicates clears the configuration's log store and outputs, as
    --restart does (a replicate appended to the last one's entries would
    double the rows without an error), runs the 20 weeks, checks the cohort,
    the split and the row counts, and writes the run's results before the
    next run begins.

Results (relative to the working directory, as every module's paths are)
    data/replicates/<config>/t<t>/r<r>/   one run, written whole or not at all:
        spss_export.csv, by_profile_type.csv, by_phase.csv, full_report.txt,
        logs.tar.gz (the daily logs), meta.json (seeds, cohort and split
        hashes, counts, file hashes) and timing.json
    data/replicates/progress.log          a timestamped line per finished run
    data/replicates/failures.jsonl        a record per failed run or cell
    data/replicates/cells/                each cell's output

Resilience
    A failed run is recorded and its cell carries on. A cell that dies is
    recorded and started again on the replicates it had not reached. A run
    that has results is never run again, so starting the matrix again
    resumes it, and retries what failed.
    A transient failure (_transient: a file another process holds open) is
    retried after each of RETRY_WAITS_S: a run in its cell, a cell's
    training by starting the cell again in a fresh process. Every failed
    attempt is recorded, whether or not a retry follows. Any other error is
    recorded and not retried.

Usage:
    python -m src.simulation.replicate_matrix                    # the matrix
    python -m src.simulation.replicate_matrix --training-seeds 42   # dry run: one pair
    python -m src.simulation.replicate_matrix --configs xgb TFN --training-seeds 42
    python -m src.simulation.replicate_matrix --world monotone

World
    A matrix runs in one dose-response world, turnover unless --world says
    otherwise, and each run's meta.json records it. The other world's runs
    go under data/replicates/world-<world>/, on the same seeds.

C
    And at one C, run_world.DEFAULT_C unless --central-optimum says
    otherwise; meta.json records it. Another C's runs go under a further
    C-<C>/ directory, and its cells' names carry @C<C>, on the same seeds.

f (side runs as full matrices)
    --strength-aerobic-fraction f runs the matrix under strength's aerobic
    fraction f (0.3 or 0.6, at C = 350, on the study cohort only): every cell
    installs the settings (TALARIA_SETTINGS, as settings_sweep_cell does), f and
    the drift table re-derived under it, before anything is built, and is
    refused unless they are its world, C and f and nothing else. meta.json
    records them (settings_overrides), as the log and pretrain manifests
    do (run_world.manifest_fields). Its runs go under a further f-<f>/
    directory, its cells' names carry @f<f>, and its race-day and panel
    files go under data/race_day/f-<f>/, so no store or file made under one
    f is taken for another's. Without it (f = 0, the main matrix) no cell
    installs anything, whatever its environment holds; f = 0 is recorded by
    absence.

Parallel mode
    --processes N (1 to MATRIX_PROCESSES_MAX, 8) runs up to N cells at once; 1, the default, is the serial driver.
    The cells are planned with the sequence arms' first, each in the serial order,
    and started in plan order, at most sequence_cap.SEQUENCE_CAP (2) sasrec or transformer cells at once
    (sequence_cap.first_startable). Each cell runs in a working directory of its own,
    data/replicates/cell_work/<name>_t<t>/, made fresh for each launch with the matrix's data/profiles (and a
    relative --store) copied in: every relative path an arm writes (its log store, evaluation, training and
    model directories, TFN's TRAINING_LOG_DIR) is the cell's own, under the same relative string, so no two cells
    share one. The matrix's own records (the run directories, progress.log, failures.jsonl, cells/, the lock),
    the race-day directory and src/ (meta.json's code_sha256) are reached from the cell by absolute path
    (_enter_cell_workdir), so a run's results are written where the serial driver writes them, whole, as before.
    A cell's working directory is removed when the cell exits 0. A finished run is not run again, a cell whose
    training failed transiently is started again after the serial driver's waits, and a cell that dies is
    recorded and started again on the replicates it had not reached, as in the serial driver. The lock records
    working directories left, and resumes. tests/test_parallel_matrix.py checks that serial and parallel give
    byte-identical run directories.
"""

from __future__ import annotations

import argparse
import bisect   # the parallel driver's queue, in plan order
import contextlib   # the f cell's race-day directory
import csv
import errno
import gzip
import hashlib
import importlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime
from typing import IO, Dict, List, Optional

from src.evaluation import estimand   # the seed pairs
from src.simulation import cell_check   # the cell sanity check
from src.simulation import run_world
from src.simulation import sequence_cap   # the parallel driver's cap
from src.simulation import slot_pool   # the orchestrator's tokens, beside its rung searches
from src.tuning import tuning_harness   # the selected tuning setting in each cell, and its check

SIMULATION_WEEKS = 20
DAYS_PER_WEEK    = 7

SEED_PAIRS      = estimand.SEED_PAIRS          # defined once, in the estimand module
TRAINING_SEEDS  = [t for t, _ in SEED_PAIRS]


def replicates_for(t: int) -> List[int]:
    """The one replicate seed paired with training seed t; refused for a seed that is in no pair."""
    found = [r for s, r in SEED_PAIRS if s == t]
    if not found:
        raise ValueError(f"training seed {t} is not one of the seed pairs {SEED_PAIRS}")
    return found

TFN_LABELS = ["TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B"]
# TFN-noW is not in the matrix: it ablated an input, not a mechanism
# TFN-no-physio is not in the matrix: it is TFN-noB's specification, and
# reproduces TFN-noB's runs when its scorer starts from the same RNG state.
# Its module stays in MODULES.
# TFN-replicate is a deliberate replicate, not an architecture: TFN's
# specification, every flag the same, whose scorer's training stream is
# seeded with t + TFN_REPLICATE_DRAW_OFFSET. It holds out TFN's runners, the
# shared set every early-stopping arm holds out at every training seed, so only
# the scorer's epoch shuffles differ: its runs against TFN's estimate the
# variability of the shuffle order alone, not of the validation draw.
# phase6_analysis.py keeps it out of every comparison between configurations
TFN_REPLICATES = {"TFN-replicate": "TFN"}   # replicate: the TFN label it repeats
# the configurations whose code loads TensorFlow
KERAS_CONFIGS = ("sasrec", "transformer", "two_tower")
TFN_REPLICATE_DRAW_OFFSET = 500
# xgb-fixed and logreg-interaction are fixed-class members, placed after the five learned arms
# heuristic and the oracle are references, not architectures: the runner-
# blind rule and the adherence oracle
CONFIGS    = (["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction"]
              + TFN_LABELS
              + ["TFN-no-fitness", "TFN-no-constraint"] + list(TFN_REPLICATES) + ["heuristic", "oracle"]
              + ["type_blind", "logreg-interaction-shared"]
              + ["ceiling-open", "ceiling-closed"]
              + ["type_blind-ll"])
# type_blind-ll is the like-for-like type_blind (the same policy form, search, cohort and draws, its schedule searched
# on the mean simulated session-adherence score; type_blind_simulation.ARMS), for the like-for-like comparison
# (substituted for type_blind inside the fixed class; descriptive only).
# - type_blind (the universal fixed realization): run per member from that member's searched
#   schedule (type_blind_simulation.read_schedule), the file <member>.json in the directory --type-blind-schedules
#   names (TYPE_BLIND_SCHEDULES_ENV in each cell); the schedule's hashes are in the cell's training fingerprint, so in
#   meta.json's "training" and the race-day manifests. It trains nothing and takes no training seed (a reference's
#   cells are the same runs, as the heuristic's and the oracle's). A schedule of another member, of type_blind-ll
#   (descriptive only) or not matching its hash is refused before anything is built.
# - logreg-interaction-shared: the interaction arm at tuning="shared_split",
#   its own configuration under the same training seeds and in both worlds, in its own directories
#   (logreg_interaction_simulation.LogRegInteractionSharedSimulation); the governing tuning is refused. Excluded from
#   the governing fixed maximum and reported in the governing fit's place through the class lists (data).
TYPE_BLIND_CONFIGS = ("type_blind", "type_blind-ll")
SIDE_VARIANTS = {"logreg-interaction-shared": "logreg-interaction"}   # side variant: the governing configuration
TYPE_BLIND_SCHEDULES_ENV = "TALARIA_TYPE_BLIND_SCHEDULES_DIR"   # set by --type-blind-schedules; read in each cell
# The like-for-like's searched schedules, one <member>.json per member, in a directory of their
# own (a member has one schedule per arm), set by --type-blind-ll-schedules
TYPE_BLIND_LL_SCHEDULES_ENV = "TALARIA_TYPE_BLIND_LL_SCHEDULES_DIR"
TYPE_BLIND_SCHEDULE_ENVS = {"type_blind": (TYPE_BLIND_SCHEDULES_ENV, "--type-blind-schedules"),
                            "type_blind-ll": (TYPE_BLIND_LL_SCHEDULES_ENV, "--type-blind-ll-schedules")}
# The reference rungs, as two configurations after
# type_blind's and the side variant's. Each cell reads its member's rung-2 search record (reference_rungs_simulation
# .search_member's, written by write_schedule) from <member>.json in --rung-schedules' directory
# (RUNG_SCHEDULES_ENV), refused unless it is the member's, rung 2's, and searched from the member's own type_blind
# schedule (its floor_schedule_sha256 is the schedule --type-blind-schedules holds for the member). Rung 2
# plays it; rung 3 decides by rollout with it as its base. On the 300-runner study subsample only (the driver's
# prepare, reference_rungs.check_subsample; _check_inputs checks the arm ran exactly the subsample of the split's
# simulated half); a confirmatory cell of a rung is refused before anything is built (RunStores.confirmatory
# with rung=, and the driver's own refusal). No training seed (a reference's cells are the same runs).
RUNG_CONFIGS = ("ceiling-open", "ceiling-closed")
RUNG_SCHEDULES_ENV = "TALARIA_RUNG_SCHEDULES_DIR"   # set by --rung-schedules; read in each cell

# f side runs as full matrices. f is set
# only through the settings_override mechanism, in each cell, from the settings the matrix hands it.
F_CONSTANT   = "STRENGTH_AEROBIC_FRACTION"   # ground_truth_physiology's f
F_SIDE_RUN_C = 350.0                         # both worlds at C = 350


class FMatrixRefused(ValueError):
    """An f matrix, cell or run refused before anything is built or written."""

# Every configuration but the TFN labels: (module in src.simulation, class)
MODULES = {
    "logreg":            ("logreg_simulation",            "LogRegSimulation"),
    "xgb":               ("xgb_simulation",               "XGBSimulation"),
    "sasrec":            ("sasrec_simulation",            "SASRecSimulation"),
    "transformer":       ("transformer_simulation",       "TransformerSimulation"),
    "two_tower":         ("two_tower_simulation",         "TwoTowerSimulation"),
    "xgb-fixed":         ("xgb_fixed_simulation",         "XGBFixedSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "TFN-no-fitness":    ("tfn_no_fitness_simulation",    "TFNNoFitnessSimulation"),
    "TFN-no-physio":     ("tfn_no_physio_simulation",     "TFNNoPhysioSimulation"),
    "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    "heuristic":         ("oracle_simulation",            "HeuristicSimulation"),
    "oracle":            ("oracle_simulation",            "OracleSimulation"),
    "type_blind":        ("type_blind_simulation",        "TypeBlindSimulation"),
    "type_blind-ll":     ("type_blind_simulation",        "TypeBlindSimulation"),
    "logreg-interaction-shared": ("logreg_interaction_simulation", "LogRegInteractionSharedSimulation"),
    "ceiling-open":      ("reference_rungs_simulation",   "OpenLoopSimulation"),     # rung 2
    "ceiling-closed":    ("reference_rungs_simulation",   "ClosedLoopSimulation"),   # rung 3
}

# The frozen inputs: the cohort as it stands and the split it gives. Every
# replicate is checked against them.
PROFILES_DIR = os.path.join("data", "profiles")
# The declared cohort as build_profiles(3000) writes it
# (python -m src.data_gen.profile_generator --size 3000) and the split at SPLIT_SEED.
FROZEN = {
    "profiles.json": "8b6ba7af45b406762bb4aea4b5988caf2c2968ff6abfab047f5030d9d45e5ad8",
    "profiles.csv":  "1f64521965f40a62e5f61b3d7aad2b31055ca8605a35c7238c40bab93153fdbc",
    "split":         "19e198085d668769ab3692fc6d397490b55089cdca673a73e346ca81fd010231",
}
# Run completeness, per evaluation runner. _check_outputs multiplies these by the evaluation runners of the split the
# run is checked against (_check_inputs: the split FROZEN names), so the totals cannot go stale apart from the split.
LOG_ENTRIES_PER_RUNNER = SIMULATION_WEEKS * DAYS_PER_WEEK   # 140
SPSS_ROWS_PER_RUNNER   = SIMULATION_WEEKS                   # 20
EVAL_FILES     = ["spss_export.csv", "by_profile_type.csv", "by_phase.csv", "full_report.txt"]

RESULTS_DIR  = os.path.join("data", "replicates")
PROGRESS_LOG = os.path.join(RESULTS_DIR, "progress.log")
FAILURES_LOG = os.path.join(RESULTS_DIR, "failures.jsonl")
CELLS_DIR    = os.path.join(RESULTS_DIR, "cells")
LOCK_PATH    = os.path.join(RESULTS_DIR, "matrix.lock")

# Test hook for the dry run: "raise:<config>:<t>:<r>" makes that run raise in
# week 10 (a failed run), "exit:<config>:<t>:<r>" makes its cell's process
# exit there (a dead cell), "lock:<config>:<t>:<r>" holds a file in the run's
# log store open until its first attempt has failed (a transient failure),
# and "lock:<config>:<t>:train" does the same to the cell's training logs.
# Comma-separated.
FAULT_ENV = "REPLICATE_MATRIX_FAULT"

# Transient failures are retried after each of these waits, so a run or a
# cell's training gets at most len(RETRY_WAITS_S) + 1 attempts
RETRY_WAITS_S = (5, 15)
# The exit code of a cell whose training failed transiently: the matrix
# starts it again
TRANSIENT_EXIT = 5

# The parallel driver. At most MATRIX_PROCESSES_MAX cell processes at once;
# each cell's working directory under CELL_WORK_DIR; STAND_IN_ENV, a test hook (as FAULT_ENV is): a module
# under tests/ a cell process installs before it runs (tests/matrix_stand_in.py); _CODE_ROOT, set in a parallel
# cell only, the matrix's directory, whose src/ _code_sha256 hashes
MATRIX_PROCESSES_MAX = 8
CELL_WORK_DIR = os.path.join(RESULTS_DIR, "cell_work")
STAND_IN_ENV = "REPLICATE_MATRIX_STAND_IN"
_CODE_ROOT: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return _sha256(f.read())


def _dir_sha256(path: str) -> str:
    """SHA-256 over a directory's files: each name and its contents' SHA-256, by name."""
    h = hashlib.sha256()
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isfile(full):
            h.update(f"{name}\t{_file_sha256(full)}\n".encode())
    return h.hexdigest()


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append(path: str, line: str) -> None:
    """Append one line and make it durable before going on."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def _progress(message: str) -> None:
    _append(PROGRESS_LOG, f"{_now()}  {message}")


def _record_failure(record: dict) -> None:
    _append(FAILURES_LOG, json.dumps({"time": _now(), **record}, sort_keys=True))


def _run_dir(config: str, t: int, r: int, world: run_world.WorldArg = run_world.DEFAULT,
             central_optimum_au_per_day: float = run_world.DEFAULT_C, member: Optional[str] = None,
             f: Optional[float] = None) -> str:
    world = run_world.World(world)
    root  = RESULTS_DIR if world is run_world.DEFAULT else os.path.join(RESULTS_DIR, f"world-{world.value}")
    c     = run_world.optimum(central_optimum_au_per_day)
    if c != run_world.DEFAULT_C:   # another C's runs apart
        root = os.path.join(root, f"C-{c!r}")
    if f is not None:   # an f matrix's runs apart, never on a confirmatory member (check_f_matrix)
        if member is not None:
            raise FMatrixRefused(f"refused: f {f!r} on confirmatory member {member}")
        root = os.path.join(root, _f_dir(f))
    if member is not None:   # a confirmatory member's runs under their cohort
        root = os.path.join(root, "confirmatory", member)
    return os.path.join(root, config, f"t{t}", f"r{r}")


def _name(config: str, world: run_world.WorldArg, central_optimum_au_per_day: float = run_world.DEFAULT_C,
          member: Optional[str] = None, f: Optional[float] = None) -> str:
    """What names a cell in the progress log and in the cells' files."""
    world = run_world.World(world)
    c     = run_world.optimum(central_optimum_au_per_day)
    name  = config if world is run_world.DEFAULT else f"{config}@{world.value}"
    name  = name if c == run_world.DEFAULT_C else f"{name}@C{c!r}"
    name  = name if f is None else f"{name}@f{float(f)!r}"
    return name if member is None else f"{name}@confirmatory-{member}"


def _done(config: str, t: int, r: int, world: run_world.WorldArg = run_world.DEFAULT,
          central_optimum_au_per_day: float = run_world.DEFAULT_C, member: Optional[str] = None,
          f: Optional[float] = None) -> bool:
    """A run is done when its directory holds meta.json: the directory is renamed into place only when complete.
    Keyed by cohort, so a confirmatory run that has results is never run again,
    and by f, so a run done under one f is not done under another (the main matrix's is f = 0)."""
    return os.path.isfile(os.path.join(_run_dir(config, t, r, world, central_optimum_au_per_day, member, f),
                                       "meta.json"))


# ---------------------------------------------------------------------------------------------------------------------
# f side runs as full matrices
# ---------------------------------------------------------------------------------------------------------------------
# Every cell of an f matrix installs the settings from its environment
# (settings_override.install_from_environment, as settings_sweep_cell does), so f reaches every holder the cell builds
# and every log and pretrain manifest it writes (run_world.manifest_fields); meta.json records them; its runs, cells
# and race-day files are kept apart by f. A main-matrix cell (f = 0) installs nothing whatever its environment holds:
# f = 0 is recorded by absence.

def f_matrix_values() -> tuple:
    """The two side-run values of f, the default (0) left out, read now (settings_sweep.f_side_run_values: 0.3, 0.6)."""
    from src.simulation import settings_sweep
    return settings_sweep.f_side_run_values()


def check_f_matrix(f, world: run_world.WorldArg, central_optimum_au_per_day: float,
                   member: Optional[str] = None) -> float:
    """f, as a float, if an f matrix may run at it in this world and C; FMatrixRefused if not. f is in {0.3, 0.6},
    default 0, in both worlds at C = 350, as a side analysis only, never a family member; so never on a
    confirmatory member's store (the confirmatory cohort is used in no counterfactual run)."""
    run_world.World(world)
    if isinstance(f, bool) or not isinstance(f, (int, float)) or float(f) not in f_matrix_values():
        raise FMatrixRefused(f"refused: f {f!r} is not one of the side-run values {f_matrix_values()}")
    if run_world.optimum(central_optimum_au_per_day) != F_SIDE_RUN_C:
        raise FMatrixRefused(f"refused: an f matrix runs at C = {F_SIDE_RUN_C!r}, not "
                             f"{central_optimum_au_per_day!r}")
    if member is not None:
        raise FMatrixRefused(f"refused: an f matrix is a side analysis, never run on confirmatory member {member}")
    return float(f)


def f_matrix_settings(world: run_world.WorldArg, central_optimum_au_per_day: float, f: float):
    """The settings every cell of an f matrix installs: its world and C, f and nothing else, the drift table
    re-derived under f (Settings.with_drift_table, as the sweep's driver derives it)."""
    from src.simulation import settings_override as so
    f = check_f_matrix(f, world, central_optimum_au_per_day)
    return so.Settings.of(run_world.World(world).value, run_world.optimum(central_optimum_au_per_day),
                          {F_CONSTANT: f}).with_drift_table()


def _f_dir(f: float) -> str:
    """The further directory an f matrix's runs, and its race-day and panel files, go under."""
    return f"f-{float(f)!r}"


def _install_f_cell_settings(world: run_world.WorldArg, central_optimum_au_per_day: float, f: float,
                             member: Optional[str] = None) -> None:
    """An f cell's settings, installed from its environment before anything is built; refused, with nothing left
    installed, unless they are the cell's world, C and f, nothing else, with the drift table."""
    from src.simulation import settings_override as so
    f = check_f_matrix(f, world, central_optimum_au_per_day, member)
    settings = so.install_from_environment()
    if settings is None:
        raise FMatrixRefused(f"refused: an f cell runs only under installed settings ({so.ENV_NAME} is not set)")
    want = (run_world.World(world).value, run_world.optimum(central_optimum_au_per_day), ((F_CONSTANT, f),))
    got = (settings.world, settings.central_optimum_au_per_day, settings.overrides)
    if got != want or settings.drift_reference_min is None:
        so.uninstall()
        raise FMatrixRefused(f"refused: the cell is world {want[0]}, C {want[1]!r}, f {f!r}; its environment's "
                             f"settings are world {got[0]}, C {got[1]!r}, overrides {got[2]!r}"
                             + ("" if settings.drift_reference_min is not None else ", with no drift table"))


@contextlib.contextmanager
def _f_race_day_directory(f: Optional[float]):
    """In an f cell, race_day_record.write writes the race-day and panel files under data/race_day/f-<f>/, so the
    estimand, which reads a member's files by canonical name in data/race_day (estimand.load_member), never takes
    an f run's file for the family member's. With f None, nothing changes."""
    if f is None:
        yield
        return
    from src.simulation import race_day_record
    real = race_day_record.write
    directory = os.path.join(race_day_record.RACE_DAY_DIR, _f_dir(f))

    def write(driver, arm, profiles, replicate_seed, **kw):
        if kw.get("directory", race_day_record.RACE_DAY_DIR) != race_day_record.RACE_DAY_DIR:
            raise FMatrixRefused(f"refused: an f cell's race-day files go under {directory}, not {kw['directory']}")
        kw["directory"] = directory
        return real(driver, arm, profiles, replicate_seed, **kw)
    race_day_record.write = write
    try:
        yield
    finally:
        race_day_record.write = real


def _f_manifest(arm) -> dict:
    """What meta.json records of f: the overrides in force (settings_override.manifest_overrides, as the log and
    pretrain manifests record them), {} at f = 0; refused unless the process holds exactly the run's f (an f run
    with nothing installed, or a main-matrix run under installed settings)."""
    from src.simulation import settings_override as so
    f, record = getattr(arm, "f", None), so.manifest_overrides()
    held = record.get(so.MANIFEST_KEY, {})
    if f is None and not record:
        return record
    if f is None or set(held) != {F_CONSTANT, so.DRIFT_TABLE} or float(held[F_CONSTANT]) != float(f):
        raise FMatrixRefused(f"refused: the run's f is {f!r}; the process holds overrides {sorted(held)}"
                             + (f", f {held.get(F_CONSTANT)!r}" if F_CONSTANT in held else ""))
    return record


def _pid_alive(pid: int) -> bool:
    """Whether process pid is running. (On Windows, os.kill(pid, 0) would terminate it.)"""
    if os.name == "nt":
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(0x00101000, False, pid)   # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == 0x102   # WAIT_TIMEOUT: still running
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _code_sha256() -> str:
    """SHA-256 over every .py file under src/, by path, for the record of what code made a run.
    In a parallel cell (_CODE_ROOT set, the matrix's directory; the cell's working directory is
    its own) src/ is the matrix's, and each path is the one relative to the matrix's directory, so the digest is the
    one the matrix's working directory gives."""
    h = hashlib.sha256()
    paths = []
    for root, dirs, files in os.walk("src" if _CODE_ROOT is None else os.path.join(_CODE_ROOT, "src")):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        paths += [os.path.join(root, f) if _CODE_ROOT is None else os.path.relpath(os.path.join(root, f), _CODE_ROOT)
                  for f in files if f.endswith(".py")]
    for path in sorted(p.replace("\\", "/") for p in paths):
        full = path if _CODE_ROOT is None else os.path.join(_CODE_ROOT, path)
        h.update(f"{path}\t{_file_sha256(full)}\n".encode())
    return h.hexdigest()


def _arrays_sha256(obj, depth: int = 4) -> str:
    """SHA-256 over every NumPy array reachable through obj's attributes, by attribute path."""
    import numpy as np
    h = hashlib.sha256()

    def walk(o, path, d):
        if isinstance(o, np.ndarray):
            h.update(f"{path}|{o.dtype}|{o.shape}|".encode())
            h.update(np.ascontiguousarray(o).tobytes())
            return
        if d == 0:
            return
        if isinstance(o, dict):
            items = sorted(o.items(), key=lambda kv: str(kv[0]))
        elif isinstance(o, (list, tuple)):
            items = list(enumerate(o))
        elif hasattr(o, "__dict__"):
            items = sorted(vars(o).items())
        else:
            return
        for k, v in items:
            walk(v, f"{path}.{k}", d - 1)

    walk(obj, "", depth)
    return h.hexdigest()


def _weights_sha256(*models) -> str:
    """SHA-256 over Keras models' weights, in order."""
    h = hashlib.sha256()
    for model in models:
        for w in model.get_weights():
            h.update(f"{w.dtype}|{w.shape}|".encode())
            h.update(w.tobytes())
    return h.hexdigest()


def _faults() -> Dict[tuple, str]:
    faults = {}
    for spec in filter(None, os.environ.get(FAULT_ENV, "").split(",")):
        kind, config, t, r = spec.strip().split(":")
        assert kind in ("raise", "exit", "lock") and (r != "train" or kind == "lock"), spec
        faults[(config, int(t), r if r == "train" else int(r))] = kind
    return faults


def _transient(e: BaseException) -> bool:
    """A file another process holds open for a moment (WinError 32 or 33, or EBUSY): worth retrying."""
    return isinstance(e, OSError) and (getattr(e, "winerror", None) in (32, 33) or e.errno == errno.EBUSY)


_held: List[IO] = []


def _hold_file(directory: str) -> None:
    """The lock fault: open a log file in directory and keep it open, so deleting it fails (WinError 32)."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "_fault_lock.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("[]")
    _held.append(open(path, "rb"))


def _release_held() -> None:
    while _held:
        _held.pop().close()


def _training_dir(config: str) -> Optional[str]:
    """The training-log directory _Arm.prepare() clears for config."""
    if config in TFN_LABELS or config in TFN_REPLICATES:
        from src.simulation import tfn_simulation as m
        return m.TRAINING_LOG_DIR
    if config == "two_tower":
        from src.training import two_tower_pretrain
        return two_tower_pretrain.TRAINING_DIR
    m = importlib.import_module(f"src.simulation.{MODULES[config][0]}")
    if config in SIDE_VARIANTS:   # the variant's own training directory
        return m.SHARED_SPLIT_PATHS["TRAINING_DIR"]
    return getattr(m, "TRAINING_DIR", None) or getattr(m, "TRAINING_LOG_DIR", None)


def _own_training_rows_sha256(arm: "_Arm") -> str:
    """The hash (tuning_harness.rows_sha256) of the training rows the side variant's cell fitted on, read
    from its own training directory with the profiles its driver's train() read, as train() built them."""
    from src.models.logreg import logreg_interaction_recommender as li
    return tuning_harness.rows_sha256(*li.build_training_data(arm.sim._training_profiles, arm.training_dir))


class ScheduleRefused(ValueError):
    """A type_blind cell without its member's searched schedule, or given another."""


def schedule_provenance_problems(doc: dict, world_value: str, c: float, seeds, cohort: str,
                                 searched_by: str) -> List[str]:
    """What in a searched schedule's record is not the cell's: its world and C, its draws
    (the declared seeds `seeds`), its cohort's name, and its sources_sha256 against the searching module's source
    closure now (log_provenance.generator_sha256 of `searched_by`). Empty if none; a field missing is a problem."""
    from src.data_gen import log_provenance
    problems: List[str] = []
    if doc.get("world") != world_value:
        problems.append(f"world {doc.get('world')!r}, the cell's {world_value!r}")
    rc = doc.get("central_optimum_au_per_day")
    if isinstance(rc, bool) or not isinstance(rc, (int, float)) or float(rc) != float(c):
        problems.append(f"C {rc!r}, the cell's {c!r}")
    draws = doc.get("draws")
    got = draws.get("replicate_seeds") if isinstance(draws, dict) else None
    if got != list(seeds):
        problems.append(f"draws {got!r}, the filed {list(seeds)}")
    named = doc.get("cohort")
    name = named.get("name") if isinstance(named, dict) else None
    if name != cohort:
        problems.append(f"cohort {name!r}, the search's {cohort!r}")
    now = log_provenance.generator_sha256(searched_by)
    if now is None or doc.get("sources_sha256") != now:
        problems.append(f"sources_sha256 {doc.get('sources_sha256')!r}, the code's now {now!r}")
    return problems


def type_blind_schedule(world: run_world.WorldArg, central_optimum_au_per_day: float,
                        arm: str = "type_blind") -> tuple:
    """The member's searched type_blind schedule for a cell at (world, C), read by
    type_blind_simulation.read_schedule from <member>.json in TYPE_BLIND_SCHEDULES_ENV's directory, and what the
    cell records of it. Refused: no directory, a (world, C) that is none of the six members, no file, a record that
    fails read_schedule (its hash, its objective), another arm's record (type_blind-ll is descriptive only), or
    another member's.
    `arm` is type_blind (the default) or type_blind-ll, each from its own directory
    (TYPE_BLIND_SCHEDULE_ENVS), each refusing the other's record."""
    from src.simulation import type_blind_simulation as tbs
    if arm not in TYPE_BLIND_SCHEDULE_ENVS:
        raise ScheduleRefused(f"refused: {arm!r} is not a type_blind configuration {sorted(TYPE_BLIND_SCHEDULE_ENVS)}")
    env, flag = TYPE_BLIND_SCHEDULE_ENVS[arm]
    directory = os.environ.get(env)
    world_value, c = run_world.World(world).value, run_world.optimum(central_optimum_au_per_day)
    if not directory:
        raise ScheduleRefused(f"refused: a {arm} cell runs its member's searched schedule; no schedule directory "
                              f"is set ({flag})")
    member = estimand.member_of(world_value, c)
    if member is None:
        raise ScheduleRefused(f"refused: world {world_value}, C {c!r} is none of the six members, so no {arm} "
                              f"schedule is searched for it")
    path = os.path.join(directory, f"{member}.json")
    if not os.path.isfile(path):
        raise ScheduleRefused(f"refused: no searched {arm} schedule for {member} at {path}")
    record = tbs.read_schedule(path)
    if record.arm != arm:
        raise ScheduleRefused(f"refused: {path} is {record.arm}'s schedule; the matrix's {arm} runs {arm}'s")
    if record.member != member:
        raise ScheduleRefused(f"refused: {path} is {record.member}'s schedule, and this cell is {member}'s; the "
                              f"search is per member")
    with open(path, encoding="utf-8") as f:   # the record's provenance is the cell's
        problems = schedule_provenance_problems(json.load(f), world_value, c, tbs.TUNING_SEEDS, "practice",
                                                tbs.__file__)
    if problems:
        raise ScheduleRefused(f"refused: the provenance of {path} is not this cell's: " + "; ".join(problems))
    return record, {"member": member, "file": f"{member}.json", "file_sha256": _file_sha256(path),
                    "schedule_sha256": record.schedule.sha256}


def rung_ids_problem(simulation_ids, split_ids) -> Optional[str]:
    """None if a rung cell evaluated exactly the 300-runner subsample of the split's
    simulated half, in the split's order (the driver's prepare keeps that order); else what is wrong."""
    from src.simulation import reference_rungs as RR
    try:
        keep = set(RR.subsample_ids(list(split_ids)))
    except ValueError as exc:
        return f"the split's simulated half has no study subsample: {exc}"
    if list(simulation_ids) != [i for i in split_ids if i in keep]:
        return "the rung evaluated other runners than the study's subsample of the split, in split order"
    return None


def rung_schedule(config: str, world: run_world.WorldArg, central_optimum_au_per_day: float) -> tuple:
    """The member's rung-2 search record for a rung cell at (world, C), read
    by reference_rungs_simulation.read_schedule from <member>.json in RUNG_SCHEDULES_ENV's directory, and what the
    cell records of it. Refused: no directory, no member at (world, C), no file, a record read_schedule refuses, a
    record of another member or not rung 2's search, or one not searched from the member's own type_blind schedule
    which type_blind_schedule reads."""
    from src.simulation import reference_rungs as RR
    from src.simulation import reference_rungs_simulation as rrs
    if config not in RUNG_CONFIGS:
        raise ValueError(f"{config!r} is not a reference rung {RUNG_CONFIGS}")
    directory = os.environ.get(RUNG_SCHEDULES_ENV)
    world_value, c = run_world.World(world).value, run_world.optimum(central_optimum_au_per_day)
    if not directory:
        raise ScheduleRefused(f"refused: a {config} cell runs its member's searched rung schedule; no rung schedule "
                              f"directory is set (--rung-schedules)")
    member = estimand.member_of(world_value, c)
    if member is None:
        raise ScheduleRefused(f"refused: world {world_value}, C {c!r} is none of the six members")
    path = os.path.join(directory, f"{member}.json")
    if not os.path.isfile(path):
        raise ScheduleRefused(f"refused: no searched rung schedule for {member} at {path}")
    schedule = rrs.read_schedule(path)
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if schedule.member != member:
        raise ScheduleRefused(f"refused: {path} is {schedule.member}'s rung schedule, and this cell is {member}'s")
    if doc.get("rung") != RR.OPEN:
        raise ScheduleRefused(f"refused: {path} is not rung 2's search record (rung {doc.get('rung')!r}); both rungs "
                              f"run rung 2's searched picks")
    floor, floor_meta = type_blind_schedule(world_value, c)
    if doc.get("floor_schedule_sha256") != floor.schedule.sha256:
        raise ScheduleRefused(f"refused: {path} was not searched from {member}'s type_blind schedule: its "
                              f"floor {doc.get('floor_schedule_sha256')!r}, the member's {floor.schedule.sha256!r}")
    problems = schedule_provenance_problems(doc, world_value, c, RR.OPEN_LOOP_SEEDS, "study",
                                            rrs.__file__)   # the record's provenance is the cell's
    if problems:
        raise ScheduleRefused(f"refused: the provenance of {path} is not this cell's: " + "; ".join(problems))
    return schedule, {"member": member, "rung": config, "file": f"{member}.json", "file_sha256": _file_sha256(path),
                      "schedule_sha256": schedule.sha256, "floor_schedule_sha256": floor.schedule.sha256,
                      "floor_file_sha256": floor_meta["file_sha256"]}


# ---------------------------------------------------------------------------
# One configuration under one training seed
# ---------------------------------------------------------------------------

class _Arm:
    """
    A configuration's own simulation under training seed t: trained once by
    prepare(), then run by simulate(r) once per replicate. log_dir and
    eval_dir are where the module writes, as its CLI does.
    """

    def __init__(self, config: str, t: int, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C, stores=None) -> None:
        if config not in CONFIGS:
            raise ValueError(f"Unknown configuration '{config}'. One of: {', '.join(CONFIGS)}")
        self.config = config
        self.t      = t
        self.world  = run_world.World(world)
        self.central_optimum_au_per_day = run_world.optimum(central_optimum_au_per_day)
        # the run's stores (run_stores.RunStores); None is the study run
        self.stores = stores
        self.member = stores.member if stores is not None and stores.cohort == "confirmatory" else None

    def prepare(self) -> None:
        """
        Train (_train). Then the trained state's fingerprint is
        kept on the driver for the race-day manifests, and on a confirmatory run it must equal the study run's
        recorded one for this configuration, t, world and C, or the cell is refused before any confirmatory
        """
        self._train()
        fingerprint = self.training_fingerprint()
        # At training seed 42 in a tuned run the model is the chosen trial's, or refused
        tuning_harness.check_cell(getattr(self, "tuned", None), self.config, self.t, fingerprint["model_sha256"])
        # The side variant at seed 42 in a tuned run trained on rows equal
        # to its trials' and holds the side choice's refit; the rows are read from its own training directory
        tuning_harness.check_side_cell(getattr(self, "tuned", None), self.config, self.t, fingerprint["model_sha256"],
                                    lambda: _own_training_rows_sha256(self))
        if getattr(self, "tuned", None) is not None:
            fingerprint = {**fingerprint, "tuning": {k: self.tuned[k] for k in ("arm", "member", "mode", "draw")}}
            if "side" in self.tuned:   # the variant's choice is the side one
                fingerprint["tuning"]["chosen_by"] = self.tuned["side"]["chosen_by"]
        self.sim._training_fingerprint = fingerprint
        if self.member is not None:
            _require_study_fingerprint(self, fingerprint)
            _simulate_in_member_streams(self.sim, self.stores.streams_seed)

    def _train(self) -> None:
        """
        Train, as the module's run() does before the 20 weeks. The training
        logs are emptied first: a module keeps any it finds with the right
        number of entries, which would let a cell train on logs another
        version of the code wrote.
        """
        from src.data_gen.log_store import LogStore
        config, t = self.config, self.t
        # With a selection directory (--tuning-selection), the member's selected setting
        # for this configuration's arm is applied before anything is built (TFN's for every TFN-derived row); with
        # none, nothing is applied: equal at zero for every arm
        self.tuned = tuning_harness.apply_for_cell(config, self.world.value, self.central_optimum_au_per_day)
        if config in TFN_LABELS or config in TFN_REPLICATES:
            from src.models.tfn.tfn_recommender import ALL_CONFIGS
            from src.simulation import tfn_simulation as m
            self.training_dir = m.TRAINING_LOG_DIR
            LogStore(log_dir=self.training_dir).clear_all()
            # In TFNSimulation.run()'s order: seed, load, split, shared
            # training logs; then the configuration's simulation is built
            # (its recommender seeds its own generators) and trained
            orchestrator = m.TFNSimulation(seed=t, world=self.world,
                                           central_optimum_au_per_day=self.central_optimum_au_per_day)
            # the stores, when given
            all_profiles, training, simulation = (orchestrator.prepare() if self.stores is None
                                                  else orchestrator.prepare(stores=self.stores))
            spec = TFN_REPLICATES.get(config, config)
            self.sim = m.TFNConfigSimulation(
                next(c for c in ALL_CONFIGS if c.label == spec), seed=t, label=config, world=self.world,
                central_optimum_au_per_day=self.central_optimum_au_per_day,
            )
            if config in TFN_REPLICATES:
                # Its one difference from spec: the stream the scorer's
                # training draws its epoch shuffles from. Its held-out runners
                # are spec's, the shared set; the initial weights, the dropout masks and the
                # training logs stay those of seed t. The scorer holds that stream.
                self.sim.recommender.scorer.seed_training_stream(t + TFN_REPLICATE_DRAW_OFFSET)
            # The configuration trains with the orchestrator's stores,
            # as TFNSimulation.run hands them (its **stores keyword): on a study run with RECORD_STUDY_STORE_BLOCKS on,
            # RunStores.study(), so its manifests record both blocks; with the flag off and no stores, none;
            # with stores, this arm's (orchestrator.prepare(stores=...) kept them).
            from src.simulation import run_stores
            self.sim.train(all_profiles, training, **run_stores.stores_kw(orchestrator))
            self._profiles       = (simulation, training)
            self.simulation_ids  = [p.runner_id for p in simulation]
            self.store           = self.sim.store
            self.eval_dir        = self.sim.eval_dir
            self.model           = self.sim.recommender
            self.uq              = self.model.uq_wrapper is not None
            return

        if config in RUNG_CONFIGS:
            # Refused on a confirmatory store before anything is built; the
            # member's rung-2 schedule (rung_schedule), then the rung driver, whose prepare cuts the split's simulated
            # half to the 300-runner subsample and checks every pick against its pool
            from src.simulation import reference_rungs_simulation as rrs
            rrs._refuse_confirmatory(self.stores, f"the matrix's {config} cell")   # the driver's own
            schedule, self.schedule = rung_schedule(config, self.world, self.central_optimum_au_per_day)
            self.training_dir = None
            self.sim = rrs.realized_driver(config, schedule, self.world,
                                           central_optimum_au_per_day=self.central_optimum_au_per_day)
            self.sim.prepare() if self.stores is None else self.sim.prepare(self.stores)
            self.store, self.eval_dir = self.sim.store, self.sim.eval_dir
            self.simulation_ids = [p.runner_id for p in self.sim._simulation]
            self.model, self.model_sha256, self.uq = None, None, False
            return

        if config in TYPE_BLIND_CONFIGS:
            # The member's searched schedule, refused before anything is built unless it is the
            # member's own; then the driver, as a reference's (no training seed), on the run's stores
            from src.simulation import type_blind_simulation as tbs
            record, self.schedule = type_blind_schedule(self.world, self.central_optimum_au_per_day,
                                                        arm=config)   # type_blind or type_blind-ll
            self.training_dir = None
            self.sim = tbs.TypeBlindSimulation(record, world=self.world,
                                               central_optimum_au_per_day=self.central_optimum_au_per_day)
            self.sim.prepare() if self.stores is None else self.sim.prepare(stores=self.stores)
            self.store, self.eval_dir = self.sim.store, self.sim.eval_dir
            self.simulation_ids = [p.runner_id for p in self.sim._simulation]
            self.model, self.model_sha256, self.uq = None, None, False
            return

        if config in KERAS_CONFIGS:
            # The TensorFlow arms' declared start-up (oneDNN on, TensorFlow's
            # own intra-op pool), before the arm's module loads TensorFlow and before anything is built; a process
            # TensorFlow loaded in otherwise is refused (src/models/keras_startup.py)
            from src.models import keras_startup
            keras_startup.require()
        name, cls = MODULES[config]
        m = importlib.import_module(f"src.simulation.{name}")
        if config == "two_tower":
            # The two-tower model is trained by its pre-training, which
            # writes the weights its simulation loads
            from src.training import two_tower_pretrain
            self.training_dir = two_tower_pretrain.TRAINING_DIR
            LogStore(log_dir=self.training_dir).clear_all()
            pretrain = two_tower_pretrain.TwoTowerPretrain(seed=t, world=self.world,
                                                           central_optimum_au_per_day=self.central_optimum_au_per_day)
            pretrain.run() if self.stores is None else pretrain.run(stores=self.stores)   # S only
            self.pretrain = pretrain   # its kept epoch's validation loss, a trial's score
        else:
            self.training_dir = (_training_dir(config) if config in SIDE_VARIANTS   # its own
                                 else getattr(m, "TRAINING_DIR", None) or getattr(m, "TRAINING_LOG_DIR", None))
            if self.training_dir:
                LogStore(log_dir=self.training_dir).clear_all()
        # The references take no training seed: their cells are the same runs
        self.sim = (getattr(m, cls)(world=self.world, central_optimum_au_per_day=self.central_optimum_au_per_day) if config in ("heuristic", "oracle")
                    else getattr(m, cls)(seed=t, world=self.world, central_optimum_au_per_day=self.central_optimum_au_per_day))
        # The side variant's C in a tuned run: tuning_harness.apply_for_cell applied the selection's side choice
        # above, before anything was built, and prepare() checks its rows and refit at seed 42 (check_side_cell).
        if config in SIDE_VARIANTS and getattr(self.sim.recommender, "tuning_mode", None) != "shared_split":
            # the side variant is the shared-split fit; the governing tuning is refused here
            raise ValueError(f"refused: {config} is the side variant (tuning 'shared_split'); its driver built "
                             f"tuning {getattr(self.sim.recommender, 'tuning_mode', None)!r}")
        self.sim.prepare() if self.stores is None else self.sim.prepare(stores=self.stores)
        self.store    = getattr(self.sim, "store", None) or self.sim._store
        self.eval_dir = getattr(self.sim, "eval_dir", None) or os.path.dirname(m.SPSS_PATH)
        split = getattr(self.sim, "_split", None)
        simulation = split[1] if split else self.sim._simulation
        self.simulation_ids = [p.runner_id for p in simulation]
        if config in ("sasrec", "transformer"):
            self.model = None
            self.model_sha256 = _weights_sha256(self.sim.recommender.model)
        elif config == "two_tower":
            self.model = None
            # The weights, and the input normalization selection applies with them
            self.model_sha256 = _sha256(json.dumps([
                _weights_sha256(self.sim.runner_tower, self.sim.plan_tower),
                _arrays_sha256(self.sim.normalization)]).encode())
        elif config in ("xgb", "xgb-fixed"):
            self.model = None
            self.model_sha256 = _sha256(bytes(self.sim.recommender.model.get_booster().save_raw("json")))
        elif config in ("logreg", "logreg-interaction") or config in SIDE_VARIANTS:   # the variant
            self.model = self.sim.recommender.pipeline
        elif config in ("heuristic", "oracle"):
            self.model = None
            self.model_sha256 = None
        else:
            self.model = self.sim._recommender
        uq = getattr(getattr(self.sim, "_recommender", None), "uq_wrapper", None) \
            or getattr(getattr(self.sim, "_recommender", None), "_uq_wrapper", None)
        self.uq = uq is not None

    @property
    def log_dir(self) -> str:
        return self.store.log_dir

    def training_fingerprint(self) -> dict:
        """What the training seed made: the trained model's parameters, and the training logs it learned from."""
        model = self.model_sha256 if self.model is None else _arrays_sha256(self.model)
        logs  = _dir_sha256(self.training_dir) if self.training_dir else None
        if getattr(self, "schedule", None) is not None:   # type_blind's schedule and its hashes
            return {"model_sha256": model, "training_logs_sha256": logs, "schedule": dict(self.schedule)}
        return {"model_sha256": model, "training_logs_sha256": logs}

    def clear(self) -> None:
        """Empty the log store and remove the evaluation outputs, as --restart does before a run."""
        self.store.clear_all()
        for name in EVAL_FILES:
            path = os.path.join(self.eval_dir, name)
            if os.path.exists(path):
                os.remove(path)

    def simulate(self, r: int, fault: Optional[str] = None) -> None:
        if fault:
            # The dry run's injected fault, in week 10, with the store half written
            inner = self.sim._run_week

            def _run_week(*args):
                if args[-2] == 10:
                    if fault == "exit":
                        os._exit(3)
                    raise RuntimeError(f"injected failure ({FAULT_ENV})")
                return inner(*args)
            self.sim._run_week = _run_week
        try:
            if self.config in TFN_LABELS or self.config in TFN_REPLICATES:
                simulation, training = self._profiles
                self.sim.simulate(simulation, training, seed=r)
            else:
                self.sim.simulate(seed=r)
        finally:
            if fault:
                del self.sim._run_week


# ---------------------------------------------------------------------------------------------------------------------
# The settings sweep cell target
# ---------------------------------------------------------------------------------------------------------------------
# settings_sweep.FreshProcessCellRunner starts settings_sweep_cell in a fresh process with
# the draw's settings installed and calls "src.simulation.replicate_matrix:sweep_cell_rows" as
# function(settings, member, arm, payload). The arm is built and trained as a matrix cell is (_Arm), at the member's
# world and C (the driver sets C per member), on the study store reached by path, in the cell's own working
# directory; the 300-runner subsample (settings_sweep.subsample_ids) is simulated at the cell's
# replicate seed, and the rows the estimand reads are returned. Nothing here catches an error: an
# EconomyFactorNotPositiveError in training or in the run reaches settings_sweep_cell, which voids the draw.
SWEEP_PROFILES_KEY = "study_profiles"   # payload: the study store's profiles.json, by absolute path


class SweepCellRefused(ValueError):
    """A sweep cell refused before anything is built."""


def sweep_cell_rows(settings, member: str, arm: str, payload: dict) -> List[tuple]:
    """One sweep cell, (draw, member, arm, seed pair), in this process: the rows
    (runner_id, race-day performance, VDOT0) of the 300-runner subsample, the arm trained and run under
    the installed settings at payload["seed_pair"] = [training seed, replicate seed]. Refused unless the settings
    are the ones installed, carry a re-derived drift table, and name the member's world and C; the arm is a matrix
    configuration and not a reference rung (the sweep holds F and A only, and excludes the rungs); the study
    store is named by absolute path and is the study cohort's; and the working directory is not the repository's
    (where the study run's stores live)."""
    from src.simulation import race_day_record
    from src.simulation import run_stores
    from src.simulation import settings_override as so
    from src.simulation import settings_sweep as SW
    if so.active() != settings:
        raise SweepCellRefused("refused: a sweep cell runs under the draw's settings, installed (settings_sweep_cell)")
    if settings.drift_reference_min is None:
        raise SweepCellRefused("refused: the draw's drift table is not re-derived (Settings.with_drift_table, the "
                               "driver's, over the drift cohort)")
    world, c = settings.world, settings.central_optimum_au_per_day
    if estimand.member_of(world, c) != member:
        raise SweepCellRefused(f"refused: the settings are world {world}, C {c!r} (member "
                               f"{estimand.member_of(world, c)}), and the cell is {member}'s")
    if arm not in CONFIGS:
        raise SweepCellRefused(f"refused: {arm!r} is not a matrix configuration")
    if arm in RUNG_CONFIGS:
        raise SweepCellRefused(f"refused: {arm} is a reference rung; the sweep holds F and A, and the rungs are "
                               f"excluded from both")
    pair = payload.get("seed_pair")
    if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, int) for x in pair)):
        raise SweepCellRefused(f"refused: the cell's seed pair is [training seed, replicate seed], not {pair!r}")
    t, r = pair
    path = payload.get(SWEEP_PROFILES_KEY)
    if not (isinstance(path, str) and os.path.isabs(path) and os.path.isfile(path)):
        raise SweepCellRefused(f"refused: the study store's profiles are named by absolute path in "
                               f"payload[{SWEEP_PROFILES_KEY!r}], not {path!r}")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if os.path.normcase(os.path.abspath(os.getcwd())) == os.path.normcase(root):
        raise SweepCellRefused("refused: a sweep cell runs in its own working directory, never the repository's, so "
                               "no sweep store is written into the study run's directories")
    stores = run_stores.RunStores.study(path)
    cohort = race_day_record.cohort_of(p.runner_id for p in stores.simulation)
    if cohort != run_stores.STUDY:
        raise SweepCellRefused(f"refused: a sweep cell runs on the study cohort's store; {path} holds runners of "
                               f"cohort {cohort!r} (store separation; a confirmatory store is never swept)")
    keep = set(SW.subsample_ids([p.runner_id for p in stores.simulation]))
    cell = _Arm(arm, t, world, c, stores=stores)
    cell.prepare()
    _cut_to(cell, keep)
    rows: List[tuple] = []
    real_write = race_day_record.write

    def write(driver, label, profiles, replicate_seed, **kw):
        rows.extend((row.runner_id, row.raceday_performance, row.vdot0)
                    for row in (race_day_record.runner_row(driver._physiology.of(p), p) for p in profiles))
        return real_write(driver, label, profiles, replicate_seed, **kw)
    race_day_record.write = write
    try:
        cell.simulate(r)
    finally:
        race_day_record.write = real_write
    if sorted(i for i, _, _ in rows) != sorted(keep):
        raise RuntimeError(f"the cell's run wrote {len(rows)} race-day rows, not the subsample's {len(keep)}")
    return rows


def _cut_to(cell: "_Arm", keep: set) -> None:
    """The trained cell's simulated runners cut to `keep`, in split order, wherever its driver holds them."""
    def cut(profiles):
        return [p for p in profiles if p.runner_id in keep]
    sim = cell.sim
    if getattr(cell, "_profiles", None) is not None:          # the TFN family: simulate(simulation, training)
        simulation, training = cell._profiles
        cell._profiles = (cut(simulation), training)
    if getattr(sim, "_split", None) is not None:               # the TFN ablations' drivers
        sim._split = (sim._split[0], cut(sim._split[1]))
    if getattr(sim, "_simulation", None) is not None:
        sim._simulation = cut(sim._simulation)
    cell.simulation_ids = [i for i in cell.simulation_ids if i in keep]
    if len(cell.simulation_ids) != len(keep):
        raise RuntimeError(f"the split's simulated half holds {len(cell.simulation_ids)} of the subsample's "
                           f"{len(keep)} runners")


# ---------------------------------------------------------------------------
# The training rows per week shape, counted at every cell's generation of its training logs, written beside the
# run's manifest, a shape with none flagged
# ---------------------------------------------------------------------------
# For each of the 36 week shapes, the runner-weeks that give a training row, in the 48 and in the 39 (the 48 less
# validation_runners), are counted for every member and training pair the generation makes; a shape with none in either
# is flagged for disclosure, with the evaluation pairs it affects (DISCLOSE_LOG; the cell's progress line).
# The shape is the committed rule's (tests/test_training_split_coverage.py: `kind`, DOMAIN_36, weeks 1 to 20),
# copied here because this code does not read tests/; a test pins SHAPE_DOMAIN_36 and
# rule_week_shape to the committed rule. The row rule is every learned arm's: an entry of the
# week in the plan-makers' observed view (parity_features.observed) whose prescribed type is not rest.
TRAINING_ROWS_FILE = "training_rows_by_shape.json"   # in each run's directory, hashed in its meta.json "files"
DISCLOSE_LOG = os.path.join(RESULTS_DIR, "training_rows_disclose.jsonl")
TRAINING_ROWS_SCHEMA = "talaria-training-rows-by-shape"
SHAPE_DOMAIN_36 = frozenset((ph, frozenset(s)) for ph, s in (
    ("base", ("cross_train", "easy_run")),
    ("base", ("cross_train", "easy_run", "long_run")),
    ("base", ("cross_train", "easy_run", "strength_train")),
    ("base", ("cross_train", "long_run")),
    ("base", ("cross_train", "long_run", "strength_train")),
    ("base", ("easy_run",)),
    ("base", ("easy_run", "long_run", "strength_train")),
    ("base", ("easy_run", "strength_train")),
    ("base", ("long_run",)),
    ("base", ("long_run", "strength_train")),
    ("build", ("easy_run",)),
    ("build", ("easy_run", "fartlek", "long_run", "strength_train", "tempo_run")),
    ("build", ("easy_run", "long_run", "strength_train")),
    ("build", ("easy_run", "strength_train")),
    ("build", ("fartlek",)),
    ("build", ("fartlek", "strength_train")),
    ("build", ("long_run",)),
    ("build", ("long_run", "strength_train")),
    ("build", ("strength_train", "tempo_run")),
    ("build", ("tempo_run",)),
    ("peak", ("easy_run",)),
    ("peak", ("easy_run", "interval", "long_run", "strength_train", "tempo_run")),
    ("peak", ("easy_run", "long_run", "strength_train")),
    ("peak", ("easy_run", "long_run", "strength_train", "tempo_run")),
    ("peak", ("easy_run", "strength_train")),
    ("peak", ("interval",)),
    ("peak", ("interval", "strength_train")),
    ("peak", ("long_run",)),
    ("peak", ("long_run", "strength_train")),
    ("peak", ("strength_train", "tempo_run")),
    ("peak", ("tempo_run",)),
    ("taper", ("cross_train", "easy_run")),
    ("taper", ("cross_train", "easy_run", "recovery_run")),
    ("taper", ("cross_train", "recovery_run")),
    ("taper", ("easy_run",)),
    ("taper", ("recovery_run",)),
))
SHAPE_WEEKS = range(1, SIMULATION_WEEKS + 1)


def _shape_order(shape) -> tuple:
    return shape[0], sorted(shape[1])


def rule_week_shape(profile, week: int) -> tuple:
    """The committed rule's shape of a training runner's week: the phase and the set of non-rest types of the week
    stamped from the behavior pick (harness_action_space.behavior_pick, stamp_day) over the week's catalog."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.simulation.harness_action_space import behavior_pick, stamp_day
    phase = MARATHON_PHASE_SCHEDULE[week]
    cands = build_plan_catalog(week, phase, profile)
    days = [stamp_day(c, behavior_pick(cands, profile.runner_id, week)) for c in cands]
    return phase, frozenset(d["prescribed_activity_type"] for d in days if d["prescribed_activity_type"] != "rest")


def count_rows_by_shape(training, logs) -> dict:
    """A count on a set of training logs (runner id -> entries): for each of the 36 shapes, the runner-weeks of
    the training runners in it (rw48, rw39) and of those the ones giving a training row (row48, row39); a shape with
    no row in the 48 or in the 39 is listed in "disclose". A training runner without logs gives no row in any week."""
    from src.data_gen import parity_features as pf
    from src.data_gen.validation_runners import validation_runners
    ids = [p.runner_id for p in training]
    held = set(validation_runners(ids))
    shapes = {k: {"rw48": 0, "rw39": 0, "row48": 0, "row39": 0} for k in SHAPE_DOMAIN_36}
    outside = mismatch = 0
    for p in training:
        entries = logs.get(p.runner_id, [])
        for w in SHAPE_WEEKS:
            shape = rule_week_shape(p, w)
            week = [e for e in entries if e.week_number == w]
            if week and frozenset(e.proposed_activity_type for e in week
                                  if e.proposed_activity_type != "rest") != shape[1]:
                mismatch += 1
            row = any(e.prescribed_activity_type != "rest" for e in pf.observed(week))
            if shape not in shapes:
                outside += 1
                continue
            s = shapes[shape]
            s["rw48"] += 1
            s["row48"] += int(row)
            if p.runner_id not in held:
                s["rw39"] += 1
                s["row39"] += int(row)
    ordered = sorted(shapes, key=_shape_order)
    return {
        "training_runners": len(ids), "held_out_runners": len(held),
        "split_runners_without_logs": sum(1 for i in ids if i not in logs),
        "log_runners_not_in_split": sum(1 for i in logs if i not in set(ids)),
        "outside_domain_runner_weeks": outside, "proposed_vs_rule_shape_mismatch": mismatch,
        "shapes": [{"phase": k[0], "types": sorted(k[1]), **shapes[k]} for k in ordered],
        "disclose": [{"phase": k[0], "types": sorted(k[1]),
                      "none_in": [n for n in ("48", "39") if shapes[k][f"row{n}"] == 0]}
                     for k in ordered if shapes[k]["row48"] == 0 or shapes[k]["row39"] == 0],
    }


def training_rows_by_shape(arm: "_Arm") -> Optional[dict]:
    """The cell's count, from its own training logs (arm.training_dir, as just generated) and the study split read as
    _check_inputs reads it; None for a configuration with no training logs (the references, type_blind, the rungs)."""
    if not getattr(arm, "training_dir", None):
        return None
    from src.data_gen.log_store import LogStore
    from src.data_gen.profile_loader import load_profiles
    from src.simulation.training_split import build_training_split
    training, _ = build_training_split(load_profiles())
    count = count_rows_by_shape(training, LogStore(log_dir=arm.training_dir).load_all_runners())
    return {"schema": TRAINING_ROWS_SCHEMA, "version": 1, "item": "the training rows by shape",
            "config": arm.config, "world": arm.world.value,
            "central_optimum_au_per_day": arm.central_optimum_au_per_day,
            "member": estimand.member_of(arm.world.value, arm.central_optimum_au_per_day),
            "training_seed": arm.t, "training_logs_sha256": _dir_sha256(arm.training_dir), **count}


def _disclose_rows(count: dict, replicates: List[int], cohort: dict) -> None:
    """A shape with no training row in the 48 or the 39: one line in DISCLOSE_LOG, with the evaluation pairs it
    affects (the cell's training seed with each of its replicates), and the cell's progress line."""
    if not count or not count["disclose"]:
        return
    pairs = [[count["training_seed"], r] for r in replicates]
    _append(DISCLOSE_LOG, json.dumps({"time": _now(), "run_cohort": cohort or {"cohort": "study"},
                                      "config": count["config"], "world": count["world"],
                                      "central_optimum_au_per_day": count["central_optimum_au_per_day"],
                                      "member": count["member"], "training_seed": count["training_seed"],
                                      "evaluation_pairs": pairs, "disclose": count["disclose"]}, sort_keys=True))
    _progress(f"  DISCLOSE: {count['config']} {count['world']} C={count['central_optimum_au_per_day']} "
              f"t={count['training_seed']}: {len(count['disclose'])} week shape(s) with no training row "
              f"({DISCLOSE_LOG})")


# ---------------------------------------------------------------------------
# Checking and writing one run
# ---------------------------------------------------------------------------

def _check_inputs(arm: _Arm) -> dict:
    """
    The cohort and the split, read again from disk for this run, checked
    against FROZEN, and against the runners the arm evaluated.
    """
    from src.data_gen.profile_loader import load_profiles
    from src.simulation.training_split import build_training_split
    cohort = {name: _file_sha256(os.path.join(PROFILES_DIR, name)) for name in ("profiles.json", "profiles.csv")}
    training, simulation = build_training_split(load_profiles())
    tr_ids  = [p.runner_id for p in training]
    sim_ids = [p.runner_id for p in simulation]
    split   = _sha256(json.dumps([tr_ids, sim_ids]).encode())
    problems = [f"{name} sha256 {sha} is not the frozen cohort's" for name, sha in cohort.items() if sha != FROZEN[name]]
    if split != FROZEN["split"]:
        problems.append(f"split sha256 {split} is not the frozen split's")
    stores = getattr(arm, "stores", None)
    evaluated = sim_ids
    if stores is not None and stores.cohort == "confirmatory":
        # C re-verified against its record; the arm simulated C, in store order
        try:
            evaluated = stores.verify_simulation_store()
        except ValueError as exc:
            problems.append(str(exc))
            evaluated = []
        if arm.simulation_ids != evaluated:
            problems.append("the arm simulated other runners than the member's store's, in store order")
    elif getattr(arm, "config", None) in RUNG_CONFIGS:
        # a rung evaluates the 300-runner subsample of the split's simulated half
        problem = rung_ids_problem(arm.simulation_ids, sim_ids)
        if problem:
            problems.append(problem)
        else:
            # The runners _check_outputs expects of a rung are the subsample just verified, in split order
            evaluated = list(arm.simulation_ids)
    elif arm.simulation_ids != sim_ids:
        problems.append("the arm evaluated other runners than the split's")
    if problems:
        raise RuntimeError("; ".join(problems))
    out = {"cohort": cohort,
           "split": {"sha256": split, "training_runners": len(tr_ids), "evaluation_runners": len(sim_ids),
                     "evaluation_ids_sha256": _sha256(json.dumps(sim_ids).encode())},
           "sim_ids": evaluated}
    if stores is None:
        # A study cell's stores are its driver's, the ones its manifests
        # record (run_stores.prepare_stores); an arm with no driver of its own gets S as RunStores.study() reads it.
        # Off (RECORD_STUDY_STORE_BLOCKS False), no block
        from src.simulation import run_stores
        if run_stores.RECORD_STUDY_STORE_BLOCKS:
            stores = run_stores.of(getattr(arm, "sim", None)) or run_stores.RunStores.study()
    if stores is not None and stores.records_blocks():
        # meta.json carries both stores. The meta key "cohort" (the
        # study store's file hashes) is kept; the run's cohort is simulation_store["cohort"]
        out.update(stores.manifest_blocks())
    return out


def _no_trial_to_match(arm: "_Arm") -> None:
    """
    An f cell's prepare() runs without the two seed-42 tuning checks (tuning_harness.check_cell and
    check_side_cell). Each compares the cell with the chosen trial's own training, and every trial was trained at f = 0;
    an f cell trains at the member's selected setting on logs generated under f, so it has no trial to match, as seeds
    1042 to 4042 have none. The setting is applied and recorded as before. Called on an f cell only; the main matrix's
    checks are untouched.
    """
    prepare = arm.prepare

    def at_f() -> None:
        real = tuning_harness.check_cell, tuning_harness.check_side_cell
        tuning_harness.check_cell = tuning_harness.check_side_cell = lambda *args, **kwargs: None
        try:
            prepare()
        finally:
            tuning_harness.check_cell, tuning_harness.check_side_cell = real
    arm.prepare = at_f


def _simulate_in_member_streams(driver, seed: int) -> None:
    """
    A confirmatory cell's driver runs its whole simulate() inside runner_physiology.cohort_streams(seed), seed the
    member's record's. Every driver builds its PhysiologyCohort, which keeps the PHYSIOLOGY_SEED in force at its
    construction, before its week loop enters run_stores.weeks, so without this the physiology stream would be asked for
    a confirmatory runner under the study's seed, and check_cohort_draw would refuse the cell. Called by _Arm.prepare
    on a confirmatory cell only, after the training side; no study cell reaches it.
    """
    from src.simulation import runner_physiology
    simulate = driver.simulate

    def in_streams(*args, **kwargs):
        with runner_physiology.cohort_streams(seed):
            return simulate(*args, **kwargs)
    driver.simulate = in_streams


def _require_study_fingerprint(arm: _Arm, fingerprint: dict) -> None:
    """
    A confirmatory cell is refused unless its
    training fingerprint equals the one the study run recorded for the same configuration, t, world and C (every
    study run of the cell's meta.json under this matrix's results, all of which must agree). Called by
    _Arm.prepare, before any confirmatory runner is simulated.
    """
    cell_dir = os.path.dirname(_run_dir(arm.config, arm.t, 0, arm.world, arm.central_optimum_au_per_day))
    recorded = []
    if os.path.isdir(cell_dir):
        for name in sorted(os.listdir(cell_dir)):
            meta = os.path.join(cell_dir, name, "meta.json")
            if name.startswith("r") and os.path.isfile(meta):
                with open(meta, encoding="utf-8") as f:
                    recorded.append(json.load(f)["training"])
    where = f"{arm.config} t={arm.t} ({arm.world.value}, C {arm.central_optimum_au_per_day!r})"
    if not recorded:
        raise RuntimeError(f"refused: no study run of {where} is recorded under {cell_dir}, so the "
                           f"confirmatory cell's model cannot be shown to be the study run's")
    if any(rec != recorded[0] for rec in recorded):
        raise RuntimeError(f"refused: the study runs of {where} record different training fingerprints")
    if fingerprint != recorded[0]:
        raise RuntimeError(f"refused: the confirmatory cell's training fingerprint {fingerprint} is not "
                           f"the study run's {recorded[0]} for {where}")


def _check_outputs(arm: _Arm, sim_ids: List[str]) -> tuple:
    """
    The run's logs and SPSS export: every evaluation runner of the split,
    LOG_ENTRIES_PER_RUNNER (140) entries each and that times the split's
    evaluation runners in all, distinct log ids, and SPSS_ROWS_PER_RUNNER (20)
    times the split's evaluation runners SPSS rows in all, covering exactly
    the split's runners. The totals come from sim_ids, the split
    _check_inputs has checked against FROZEN; an empty split fails. A doubled
    store fails here. Returns (counts, the log files' bytes by name).
    """
    problems = []
    if not sim_ids:
        problems.append("the split has no evaluation runners")
    n_log_entries = len(sim_ids) * LOG_ENTRIES_PER_RUNNER
    n_spss_rows   = len(sim_ids) * SPSS_ROWS_PER_RUNNER
    names = sorted(f for f in os.listdir(arm.log_dir) if f.endswith(".json"))
    if sorted(n[:-5] for n in names) != sorted(sim_ids):
        problems.append(f"the store holds {len(names)} runners' logs, not the {len(sim_ids)} evaluation runners'")
    logs, entries, log_ids, per_runner_bad = {}, 0, set(), 0
    for name in names:
        data = open(os.path.join(arm.log_dir, name), "rb").read()
        logs[name] = data
        runner = json.loads(data)
        entries += len(runner)
        log_ids.update(e["log_id"] for e in runner)
        per_runner_bad += len(runner) != SIMULATION_WEEKS * DAYS_PER_WEEK
    if entries != n_log_entries:
        problems.append(f"{entries} log entries, expected {n_log_entries}")
    if per_runner_bad:
        problems.append(f"{per_runner_bad} runners without {SIMULATION_WEEKS * DAYS_PER_WEEK} entries")
    if len(log_ids) != entries:
        problems.append(f"{entries - len(log_ids)} duplicate log ids")
    missing = [n for n in EVAL_FILES if not os.path.isfile(os.path.join(arm.eval_dir, n))]
    if missing:
        problems.append(f"not written: {', '.join(missing)}")
        spss_rows, spss_runners = 0, set()
    else:
        with open(os.path.join(arm.eval_dir, "spss_export.csv"), newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        spss_rows, spss_runners = len(rows), {row["runner_id"] for row in rows}
        if spss_rows != n_spss_rows:
            problems.append(f"{spss_rows} SPSS rows, expected {n_spss_rows}")
        if spss_runners != set(sim_ids):
            problems.append("the SPSS export covers other runners than the split's")
    if problems:
        raise RuntimeError("; ".join(problems))
    counts = {"log_runners": len(names), "log_entries": entries, "distinct_log_ids": len(log_ids),
              "spss_rows": spss_rows, "spss_runners": len(spss_runners)}
    return counts, logs


def _logs_archive(logs: Dict[str, bytes]) -> bytes:
    """The log files as a tar.gz with no times, owners or other varying fields, so equal logs give equal bytes."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(logs):
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(logs[name]), 0, 0o644
                tar.addfile(info, io.BytesIO(logs[name]))
    return buf.getvalue()


def _write_run(arm: _Arm, r: int, cell: dict, timing: dict, check=None) -> dict:
    """Check the run that has just finished and write its results to its directory, whole. Returns its meta.
    `check`, if given (run_cell gives cell_check.check_run), is called on the
    run's own outputs with the results directory still temporary, so a run that fails it is never made final; the
    temporary directory is removed and the failure raised. None: written without the check."""
    inputs = _check_inputs(arm)
    counts, logs = _check_outputs(arm, inputs.pop("sim_ids"))
    files = {name: open(os.path.join(arm.eval_dir, name), "rb").read() for name in EVAL_FILES}
    files["logs.tar.gz"] = _logs_archive(logs)
    if "training_rows_by_shape" in cell:   # beside meta.json, under its "files" hashes
        files[TRAINING_ROWS_FILE] = (json.dumps(cell["training_rows_by_shape"], indent=1, sort_keys=True)
                                     + "\n").encode("utf-8")
    meta = {
        "config":         arm.config,
        "world":          arm.world.value,
        "central_optimum_au_per_day": arm.central_optimum_au_per_day,
        "training_seed":  arm.t,
        "replicate_seed": r,
        "seeds": {"model": arm.t, "simulators_and_globals_in_weeks": r, "mc_dropout": r if arm.uq else None,
                  **({"training_draw": arm.t + TFN_REPLICATE_DRAW_OFFSET} if arm.config in TFN_REPLICATES else {})},
        **inputs,
        "counts":   counts,
        "training": cell["training"],
        "code_sha256": cell["code_sha256"],
        **_f_manifest(arm),   # settings_overrides under f; nothing at f = 0
        "files": {name: _sha256(data) for name, data in files.items()},
        "logs_sha256": _sha256("".join(f"{n}\t{_sha256(logs[n])}\n" for n in sorted(logs)).encode()),
    }
    final = _run_dir(arm.config, arm.t, r, arm.world, arm.central_optimum_au_per_day,
                     getattr(arm, "member", None),   # under its cohort
                     getattr(arm, "f", None))        # and its f
    tmp   = final + ".tmp"
    for path in (tmp, final):
        if os.path.exists(path):
            shutil.rmtree(path)
    os.makedirs(tmp)
    for name, data in files.items():
        with open(os.path.join(tmp, name), "wb") as f:
            f.write(data)
    with open(os.path.join(tmp, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=1, sort_keys=True)
    with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    if check is not None:   # the cell sanity check, before the run is made final
        try:
            check(arm, r, meta, tmp, cell)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    for attempt in range(10):
        try:
            os.replace(tmp, final)
            break
        except PermissionError:
            # A scanner holding a file open for a moment
            if attempt == 9:
                raise
            time.sleep(0.5)
    return meta


# ---------------------------------------------------------------------------
# A cell: one process, one configuration, one training seed
# ---------------------------------------------------------------------------

def run_cell(config: str, t: int, replicates: List[int], parent: int, done: int, total: int,
             attempt: int = 1, world: run_world.WorldArg = run_world.DEFAULT,
             central_optimum_au_per_day: float = run_world.DEFAULT_C, member: Optional[str] = None,
             store: Optional[str] = None, f: Optional[float] = None) -> int:
    """
    Train once, then run each replicate. Returns the process exit code.
    attempt is the cell's training attempt (run_matrix starts a cell again
    after a transient training failure, TRANSIENT_EXIT).
    f, an f matrix's cell: its settings installed from the environment before anything is built
    (refused unless they are its world, C and f), its runs and race-day files apart. None, the main matrix's:
    nothing installed.
    """
    world    = run_world.World(world)
    c_opt    = run_world.optimum(central_optimum_au_per_day)
    name     = _name(config, world, c_opt, member, f)
    attempts = os.path.join(CELLS_DIR, f"{name}_t{t}.attempts")
    faults   = _faults()
    cohort   = {} if member is None else {"cohort": "confirmatory", "member": member}
    f_rec    = {} if f is None else {"strength_aerobic_fraction": f}
    print(f"[cell] {name} t={t}: replicates {replicates}  ({_now()})", flush=True)
    start = time.perf_counter()
    try:
        if attempt == 1 and faults.get((config, t, "train")) == "lock":
            _hold_file(_training_dir(config))
        if f is not None:   # the f matrix's settings, installed before anything is built
            _install_f_cell_settings(world, c_opt, f, member)
        stores = None
        if member is not None:   # refused before anything is built unless the confirmatory conditions hold
            from src.simulation import run_stores
            stores = run_stores.RunStores.confirmatory(member, store, world=world, central_optimum_au_per_day=c_opt,
                                                       **({"rung": config} if config in RUNG_CONFIGS else {}))
        arm = _Arm(config, t, world, c_opt) if stores is None else _Arm(config, t, world, c_opt, stores=stores)
        if f is not None:   # _write_run's directory and meta.json's check read it
            arm.f = f
            _no_trial_to_match(arm)
        arm.prepare()
        # meta.json's "training" is the fingerprint _Arm.prepare kept on the driver, the one the race-day and panel
        # manifests record (with its "tuning" block in a tuned run), so cell_check's manifest check and _require_study_fingerprint
        # compare one value
        cell = {"training": arm.sim._training_fingerprint, "code_sha256": _code_sha256()}
        # The training rows per week shape, from the logs this cell's training just generated;
        # written beside each run's meta.json (_write_run) and a shape with none flagged (_disclose_rows)
        rows = training_rows_by_shape(arm)
        if rows is not None:
            cell["training_rows_by_shape"] = rows
            _disclose_rows(rows, replicates, cohort if f is None   # an f cell's line names f
                           else {**(cohort or {"cohort": "study"}), **f_rec})
    except Exception as e:
        transient = _transient(e)
        retry     = transient and attempt <= len(RETRY_WAITS_S)
        _record_failure({"kind": "training", **cohort, **f_rec, "config": config, "world": world.value,
                         "central_optimum_au_per_day": c_opt, "t": t, "attempt": attempt,
                         "transient": transient, "will_retry": retry, "error": repr(e),
                         "traceback": traceback.format_exc()})
        _release_held()
        _progress(f"[{done:>4}/{total}]  {name} t={t}  training FAILED (attempt {attempt}"
                  + (", transient: the cell starts again" if retry else "")
                  + f")  {type(e).__name__}: {e}"[:300])
        traceback.print_exc()
        return TRANSIENT_EXIT if retry else 2
    prepare_s = time.perf_counter() - start
    print(f"[cell] {name} t={t}: trained in {prepare_s:.1f} s", flush=True)

    for r in replicates:
        if parent and not _pid_alive(parent):
            print(f"[cell] the matrix process {parent} has gone; stopping before r={r}", flush=True)
            return 4
        if _done(config, t, r, world, c_opt, member, f):
            continue
        _append(attempts, str(r))
        fault = faults.get((config, t, r))
        if fault == "lock":
            _hold_file(arm.log_dir)
        for attempt in range(1, len(RETRY_WAITS_S) + 2):
            began, t0 = _now(), time.perf_counter()
            try:
                cell_check.begin_attempt(arm)   # only this attempt's files are its own
                arm.clear()
                with _f_race_day_directory(f):   # an f cell's race-day files apart
                    arm.simulate(r, fault=fault if fault in ("raise", "exit") else None)
                run_s = time.perf_counter() - t0
                meta = _write_run(arm, r, cell, {"started": began, "simulate_and_check_s": round(run_s, 2),
                                                 "cell_training_s": round(prepare_s, 2), "pid": os.getpid(),
                                                 "attempts": attempt},
                                  check=cell_check.check_run)   # the cell sanity check
                done += 1
                c = meta["counts"]
                _progress(f"[{done:>4}/{total}]  {name} t={t} r={r}  ok  {time.perf_counter() - t0:5.1f} s"
                          f"  log entries {c['log_entries']}  spss rows {c['spss_rows']}"
                          + (f"  (attempt {attempt})" if attempt > 1 else ""))
                break
            except Exception as e:
                transient = _transient(e)
                retry     = transient and attempt <= len(RETRY_WAITS_S)
                # A failed run is a failed cell's run; the race-day and panel files this
                # attempt wrote are removed, so the estimand cannot read them
                discarded = cell_check.discard_race_day_files(arm)
                _record_failure({"kind": "run", **cohort, **f_rec, "config": config, "world": world.value,
                                 "central_optimum_au_per_day": c_opt, "t": t, "r": r, "attempt": attempt,
                                 "transient": transient, "will_retry": retry, "error": repr(e),
                                 "traceback": traceback.format_exc(), "discarded": discarded})
                _release_held()
                _progress(f"[{done:>4}/{total}]  {name} t={t} r={r}  FAILED (attempt {attempt}"
                          + (f", transient: retrying in {RETRY_WAITS_S[attempt - 1]} s" if retry else "")
                          + f")  {time.perf_counter() - t0:5.1f} s  {type(e).__name__}: {e}"[:300])
                traceback.print_exc()
                if not retry:
                    break
                time.sleep(RETRY_WAITS_S[attempt - 1])
    return 0


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------

class _Tail:
    """Echo lines added to the progress log since the last call."""

    def __init__(self) -> None:
        self.offset = os.path.getsize(PROGRESS_LOG) if os.path.exists(PROGRESS_LOG) else 0

    def echo(self) -> None:
        if not os.path.exists(PROGRESS_LOG):
            return
        with open(PROGRESS_LOG, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n") + 1
        if end:
            sys.stdout.write(data[:end].decode("utf-8"))
            sys.stdout.flush()
            self.offset += end


def _take_lock() -> None:
    """Refuse to run beside another matrix process; wait for a cell a dead one left running to stop."""
    if os.path.exists(LOCK_PATH):
        with open(LOCK_PATH, encoding="utf-8") as f:
            lock = json.load(f)
        if _pid_alive(lock["pid"]) and lock["pid"] != os.getpid():
            raise SystemExit(f"Another replicate matrix (process {lock['pid']}) is running here. "
                             f"Stop it, or delete {LOCK_PATH} if it is not.")
        cell_pid = lock.get("cell_pid")
        waited = 0
        while cell_pid and _pid_alive(cell_pid):
            if waited == 0:
                _progress(f"waiting for cell process {cell_pid} of a previous matrix to stop "
                          f"(it stops after its current run)")
            if waited >= 900:
                raise SystemExit(f"Cell process {cell_pid} of a previous matrix is still running.")
            time.sleep(5)
            waited += 5
        # A parallel matrix records every running cell's process; each is waited for, as above
        cell_pids = [p for p in (lock.get("cell_pids") or []) if p]
        waited = 0
        while any(_pid_alive(p) for p in cell_pids):
            alive = [p for p in cell_pids if _pid_alive(p)]
            if waited == 0:
                _progress(f"waiting for cell processes {alive} of a previous matrix to stop "
                          f"(each stops after its current run)")
            if waited >= 900:
                raise SystemExit(f"Cell processes {alive} of a previous matrix are still running.")
            time.sleep(5)
            waited += 5
        _progress(f"previous matrix process {lock['pid']} has gone; resuming")
    _write_lock(None, None)


def _write_lock(cell_pid: Optional[int], cell: Optional[list]) -> None:
    with open(LOCK_PATH, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started": _now(), "cell_pid": cell_pid, "cell": cell}, f)


def _launch_cell(config: str, t: int, replicates: List[int], done: int, total: int, tail: _Tail,
                 attempt: int = 1, world: run_world.WorldArg = run_world.DEFAULT,
                 central_optimum_au_per_day: float = run_world.DEFAULT_C, member: Optional[str] = None,
                 store: Optional[str] = None, f: Optional[float] = None, settings_json: Optional[str] = None) -> tuple:
    """Run one cell in its own process, as its training attempt attempt. Returns (exit code, replicates it began).
    An f cell is launched with --strength-aerobic-fraction and its settings in TALARIA_SETTINGS; a
    main-matrix cell without either."""
    world    = run_world.World(world)
    c_opt    = run_world.optimum(central_optimum_au_per_day)
    name     = _name(config, world, c_opt, member, f)
    attempts = os.path.join(CELLS_DIR, f"{name}_t{t}.attempts")
    if os.path.exists(attempts):
        os.remove(attempts)
    cmd = [sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else []) + [
        "-m", "src.simulation.replicate_matrix", "--cell", config, str(t),
        "--replicate-list", ",".join(map(str, replicates)),
        "--parent", str(os.getpid()), "--done", str(done), "--total", str(total),
        "--attempt", str(attempt), "--world", world.value, "--central-optimum", repr(c_opt),
    ] + ([] if member is None else ["--cohort", "confirmatory", "--member", member, "--store", store]) \
      + ([] if f is None else ["--strength-aerobic-fraction", repr(float(f))])
    from src.simulation import settings_override as so
    child = {} if f is None else {"env": {**os.environ, so.ENV_NAME: settings_json}}
    with open(os.path.join(CELLS_DIR, f"{name}_t{t}.log"), "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, **child)
        _write_lock(proc.pid, [name, t])
        while proc.poll() is None:
            time.sleep(1)
            tail.echo()
    tail.echo()
    tried = []
    if os.path.exists(attempts):
        with open(attempts, encoding="utf-8") as f:
            tried = [int(line) for line in f if line.strip()]
    return proc.returncode, tried


# ---------------------------------------------------------------------------------------------------------------------
# The parallel driver.
# ---------------------------------------------------------------------------------------------------------------------

def _plan_cells(cells: List[tuple]) -> List[tuple]:
    """The parallel plan: the sequence arms' cells first, then the rest, each in the serial
    driver's order."""
    return ([c for c in cells if sequence_cap.is_sequence_arm(c[0])]
            + [c for c in cells if not sequence_cap.is_sequence_arm(c[0])])


def _cell_workdir(name: str, t: int) -> str:
    """A parallel cell's working directory, absolute, under the matrix's CELL_WORK_DIR."""
    return os.path.abspath(os.path.join(CELL_WORK_DIR, f"{name}_t{t}"))


def _prepare_cell_workdir(workdir: str, store: Optional[str]) -> None:
    """Fresh for each launch: whatever an earlier launch left is removed; the matrix's data/profiles copied in (every
    driver's load_profiles() and _check_inputs read it by relative path, and the store blocks record that path
    string); a relative --store copied to the same relative path, so the cell names it as the serial cell does."""
    if os.path.exists(workdir):
        shutil.rmtree(workdir)
    os.makedirs(workdir)
    shutil.copytree(PROFILES_DIR, os.path.join(workdir, PROFILES_DIR))
    if store is not None and not os.path.isabs(store):
        shutil.copytree(store, os.path.join(workdir, os.path.normpath(store)), dirs_exist_ok=True)


def _enter_cell_workdir(workdir: str, matrix_root: str) -> None:
    """In a parallel cell's process, before anything is built: the matrix's records (RESULTS_DIR and every path under
    it), the race-day directory (race_day_record.RACE_DAY_DIR and write's default directory) and src/ (_CODE_ROOT)
    are the matrix's, by absolute path; then the working directory becomes the cell's own, so every relative path
    an arm writes is the cell's, under the same relative string (log ids name the store's directory as given)."""
    global RESULTS_DIR, PROGRESS_LOG, FAILURES_LOG, CELLS_DIR, LOCK_PATH, CELL_WORK_DIR, DISCLOSE_LOG, _CODE_ROOT
    from src.simulation import race_day_record
    root, workdir = os.path.abspath(matrix_root), os.path.abspath(workdir)
    if os.path.normcase(root) == os.path.normcase(workdir):
        raise ValueError(f"refused: a parallel cell's working directory is its own, not the matrix's ({root})")
    RESULTS_DIR   = os.path.join(root, RESULTS_DIR)
    PROGRESS_LOG  = os.path.join(root, PROGRESS_LOG)
    FAILURES_LOG  = os.path.join(root, FAILURES_LOG)
    CELLS_DIR     = os.path.join(root, CELLS_DIR)
    LOCK_PATH     = os.path.join(root, LOCK_PATH)
    CELL_WORK_DIR = os.path.join(root, CELL_WORK_DIR)
    # The row-disclosure log is the matrix's record too; left relative, a cell whose
    # training rows miss a week shape would fail writing it in its own working directory
    DISCLOSE_LOG  = os.path.join(root, DISCLOSE_LOG)
    race_day_record.RACE_DAY_DIR = os.path.join(root, race_day_record.RACE_DAY_DIR)
    race_day_record.write.__kwdefaults__["directory"] = race_day_record.RACE_DAY_DIR
    _CODE_ROOT = root
    os.chdir(workdir)


def _install_stand_in() -> None:
    """The tests' stand-in cell (STAND_IN_ENV): a module under tests/, installed with this module. Unset, nothing."""
    name = os.environ.get(STAND_IN_ENV)
    if not name:
        return
    if not name.startswith("tests."):
        raise SystemExit(f"refused: {STAND_IN_ENV} names {name!r}; only a test module under tests/ stands in")
    importlib.import_module(name).install(sys.modules[__name__])


def _write_lock_cells(running: Dict[int, tuple]) -> None:
    """The lock of a parallel matrix: its process and every running cell's (cell_pids), by name and t."""
    with open(LOCK_PATH, "w", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "started": _now(), "cell_pid": None, "cell": None,
                   "cell_pids": [r[0].pid for _, r in sorted(running.items())],
                   "cells": [[r[2], r[3]] for _, r in sorted(running.items())]}, f)


def _start_cell(config: str, t: int, replicates: List[int], done: int, total: int, attempt: int,
                world: run_world.World, c_opt: float, member: Optional[str], store: Optional[str],
                f: Optional[float], settings_json: Optional[str]) -> tuple:
    """Start one cell in its own process and working directory, as _launch_cell does but without waiting (its
    command is _launch_cell's, with --workdir and --matrix-root). Returns (process, its log file, name, t, workdir)."""
    name     = _name(config, world, c_opt, member, f)
    attempts = os.path.join(CELLS_DIR, f"{name}_t{t}.attempts")
    if os.path.exists(attempts):
        os.remove(attempts)
    workdir = _cell_workdir(name, t)
    _prepare_cell_workdir(workdir, store)
    cmd = [sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else []) + [
        "-m", "src.simulation.replicate_matrix", "--cell", config, str(t),
        "--replicate-list", ",".join(map(str, replicates)),
        "--parent", str(os.getpid()), "--done", str(done), "--total", str(total),
        "--attempt", str(attempt), "--world", world.value, "--central-optimum", repr(c_opt),
    ] + ([] if member is None else ["--cohort", "confirmatory", "--member", member, "--store", store]) \
      + ([] if f is None else ["--strength-aerobic-fraction", repr(float(f))]) \
      + ["--workdir", workdir, "--matrix-root", os.path.abspath(".")]
    from src.simulation import settings_override as so
    child = {} if f is None else {"env": {**os.environ, so.ENV_NAME: settings_json}}
    log = open(os.path.join(CELLS_DIR, f"{name}_t{t}.log"), "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, **child)
    return proc, log, name, t, workdir


def _claim_tokens(pool: "slot_pool.SlotPool", startable: List[int], plan: List[tuple], k: int,
                  sequence_running: int) -> tuple:
    """A matrix run beside the rung searches (slot_pool.SLOT_POOL_ENV set)
    starts a cell only on tokens the orchestrator offered: a slot, and for a sasrec or transformer cell a sequence
    token too. Without a sequence token the first lighter cell in plan order takes the slot, as first_startable picks
    one at the cap; with none, the slot is given back. Returns (plan position or None, the tokens held)."""
    owner = str(os.getpid())
    slot = pool.claim("slot", owner)
    if slot is None:
        return None, []
    if not sequence_cap.is_sequence_arm(plan[k][0]):
        return k, [slot]
    seq = pool.claim("seq", owner)
    if seq is not None:
        return k, [slot, seq]
    k = sequence_cap.first_startable(startable, lambda j: plan[j][0], max(sequence_running, sequence_cap.SEQUENCE_CAP))
    if k is None:
        pool.give_back(slot)
        return None, []
    return k, [slot]


def _cell_tried(name: str, t: int) -> List[int]:
    """The replicates a cell's launch began (its .attempts file), as _launch_cell reads them."""
    attempts = os.path.join(CELLS_DIR, f"{name}_t{t}.attempts")
    if not os.path.exists(attempts):
        return []
    with open(attempts, encoding="utf-8") as fh:
        return [int(line) for line in fh if line.strip()]


def _run_cells_parallel(cells: List[tuple], per_cell: Dict[int, List[int]], processes: int, done: int, total: int,
                        tail: "_Tail", world: run_world.World, c_opt: float, member: Optional[str],
                        store: Optional[str], f: Optional[float], settings_json: Optional[str], start: float,
                        done0: int) -> int:
    """The cells, up to `processes` at once, in _plan_cells' order, at most sequence_cap.SEQUENCE_CAP sequence cells
    at once. Each cell's launches, retries and records are the serial loop's in run_matrix, read per cell: a cell
    with nothing pending is finished; exit 0 finishes it; a transient training failure starts it again after
    RETRY_WAITS_S (other cells run meanwhile); a dead cell is recorded and started again on the replicates it had
    not reached, unless it died in training. Returns the runs done."""
    if os.path.isdir(CELL_WORK_DIR):   # left by a matrix that stopped; _take_lock has waited for its cells
        shutil.rmtree(CELL_WORK_DIR)
    plan = _plan_cells(cells)
    began = {k: set() for k in range(len(plan))}
    launch = {k: 1 for k in range(len(plan))}
    ready_at = {k: 0.0 for k in range(len(plan))}
    ready = list(range(len(plan)))   # plan positions not running and not finished, in plan order
    running: Dict[int, tuple] = {}
    pool = slot_pool.from_env()   # None unless run beside the rung searches
    tokens: Dict[int, list] = {}

    def count_done() -> int:
        return sum(_done(cfg, s, r, world, c_opt, member, f) for cfg, s in cells for r in per_cell[s])

    def finished(k: int, done_now: int) -> None:
        config, t = plan[k]
        elapsed = time.perf_counter() - start
        rate = elapsed / max(done_now - done0, 1)
        _progress(f"cell {_name(config, world, c_opt, member, f)} t={t} finished; matrix {done_now}/{total} done, "
                  f"elapsed {elapsed / 3600:.2f} h, at this pace {rate * (total - done_now) / 3600:.2f} h to go")
        tail.echo()

    while ready or running:
        now = time.monotonic()
        while len(running) < processes:
            sequence_running = sum(sequence_cap.is_sequence_arm(plan[k][0]) for k in running)
            startable = [k for k in ready if ready_at[k] <= now]   # named, for _claim_tokens
            k = sequence_cap.first_startable(startable, lambda k: plan[k][0], sequence_running)
            if k is None:
                break
            held = []
            if pool is not None:   # only on the orchestrator's tokens
                k, held = _claim_tokens(pool, startable, plan, k, sequence_running)
                if k is None:
                    break
            ready.remove(k)
            config, t = plan[k]
            pending = [r for r in per_cell[t] if r not in began[k] and not _done(config, t, r, world, c_opt, member, f)]
            if not pending:
                for token in held:   # no process started on them
                    pool.give_back(token)
                finished(k, done)
                continue
            done = count_done()
            running[k] = _start_cell(config, t, pending, done, total, launch[k], world, c_opt, member, store, f,
                                     settings_json)
            if held:
                tokens[k] = held
            _write_lock_cells(running)
        time.sleep(1)
        tail.echo()
        for k in sorted(running):
            proc, log, name, t, workdir = running[k]
            if proc.poll() is None:
                continue
            log.close()
            del running[k]
            for token in tokens.pop(k, []):   # the cell's process has exited
                pool.release(token)
            _write_lock_cells(running)
            tail.echo()
            config = plan[k][0]
            tried = _cell_tried(name, t)
            began[k].update(tried)
            done = count_done()
            rc = proc.returncode
            if rc == 0:
                shutil.rmtree(workdir, ignore_errors=True)
                finished(k, done)
                continue
            if rc == TRANSIENT_EXIT and not tried:
                wait = RETRY_WAITS_S[launch[k] - 1]
                _progress(f"[{done:>4}/{total}]  {name} t={t}  training failed transiently (attempt {launch[k]}); "
                          f"starting the cell again in {wait} s")
                tail.echo()
                ready_at[k] = time.monotonic() + wait
                launch[k] += 1
                bisect.insort(ready, k)
                continue
            at = next((r for r in reversed(tried) if not _done(config, t, r, world, c_opt, member, f)), None)
            _record_failure({"kind": "cell", **({} if member is None else {"cohort": "confirmatory",
                                                                         "member": member}),
                             **({} if f is None else {"strength_aerobic_fraction": f}),
                             "config": config, "world": world.value,
                             "central_optimum_au_per_day": c_opt, "t": t, "exit_code": rc,
                             "during": f"r={at}" if at is not None else "training, before any replicate"})
            _progress(f"[{done:>4}/{total}]  {name} t={t}  cell process exited with code {rc} "
                      + (f"during r={at}; starting it again on the replicates after it" if at is not None
                         else "before its first replicate; going on to the next cell"))
            tail.echo()
            if not tried:
                finished(k, done)
                continue
            bisect.insort(ready, k)
    return done


def run_matrix(configs: List[str], training_seeds: List[int], replicates: Optional[List[int]] = None,
               world: run_world.WorldArg = run_world.DEFAULT,
               central_optimum_au_per_day: float = run_world.DEFAULT_C, member: Optional[str] = None,
               store: Optional[str] = None, f: Optional[float] = None, processes: int = 1) -> int:
    """
    With replicates None, the design, each training seed's cell runs the one replicate it is paired
    with (replicates_for), and a training seed that is in no pair is refused before anything runs. A replicates
    list, given only by the matrix's own tests, runs every cell at each of those replicates; its runs are no seed
    pair, so no race-day file can name them (race_day_record).
    processes, 1 (the serial driver) to MATRIX_PROCESSES_MAX, refused otherwise
    before anything is written; above 1, the cells run in parallel (_run_cells_parallel; the module docstring's
    "Parallel mode").
    """
    if isinstance(processes, bool) or not isinstance(processes, int) \
            or not 1 <= processes <= MATRIX_PROCESSES_MAX:
        raise ValueError(f"refused: processes is 1 to {MATRIX_PROCESSES_MAX}, not {processes!r}")
    if processes == 1 and slot_pool.from_env() is not None:
        raise ValueError(f"refused: a matrix run on the orchestrator's tokens ({slot_pool.SLOT_POOL_ENV}) is a parallel "
                         f"matrix; the serial driver does not read them")
    if processes > 1:
        if not os.path.isdir(PROFILES_DIR):
            raise ValueError(f"refused: a parallel matrix copies {PROFILES_DIR} into each cell's working directory, "
                             f"and there is none here")
        if store is not None and not os.path.isabs(store) and os.path.normpath(store).startswith(".."):
            raise ValueError(f"refused: a parallel matrix copies a relative --store into each cell's working "
                             f"directory under the same path; {store!r} is outside this directory (give it absolute)")
    world = run_world.World(world)
    c_opt = run_world.optimum(central_optimum_au_per_day)
    settings_json = None
    if f is not None:   # f checked, and its cells' settings derived once, before anything runs
        f = check_f_matrix(f, world, c_opt, member)
        settings_json = f_matrix_settings(world, c_opt, f).to_json()
    per_cell = {t: (list(replicates) if replicates is not None else replicates_for(t)) for t in training_seeds}
    os.makedirs(CELLS_DIR, exist_ok=True)
    tail = _Tail()
    _take_lock()
    cells  = [(c, t) for c in configs for t in training_seeds]
    total  = sum(len(per_cell[t]) for _, t in cells)
    done   = sum(_done(cfg, t, r, world, c_opt, member, f) for cfg, t in cells for r in per_cell[t])
    start  = time.perf_counter()
    done0  = done
    design = (f"{len(training_seeds)} seed pairs" if replicates is None
              else f"{len(training_seeds)} training seeds x {len(replicates)} replicates")
    _progress(f"matrix start: {len(configs)} configurations x {design} = {total} runs; "
              f"{done} done before, {total - done} to run"
              + f"; world {world.value}; C {c_opt!r}"
              + ("" if member is None else f"; confirmatory member {member}, store {store}")
              + ("" if f is None else f"; f {f!r} (a side run, never a family member)"))
    tail.echo()
    if processes > 1:   # the parallel driver; the serial loop below then runs nothing
        done = _run_cells_parallel(cells, per_cell, processes, done, total, tail, world, c_opt, member, store, f,
                                   settings_json, start, done0)
    for config, t in (cells if processes == 1 else []):
        began, launch = set(), 1
        name = _name(config, world, c_opt, member, f)
        while True:
            pending = [r for r in per_cell[t] if r not in began and not _done(config, t, r, world, c_opt, member, f)]
            if not pending:
                break
            more = {} if member is None else {"member": member, "store": store}
            if f is not None:
                more.update(f=f, settings_json=settings_json)
            rc, tried = _launch_cell(config, t, pending, done, total, tail, attempt=launch, world=world,
                                     central_optimum_au_per_day=c_opt, **more)
            began.update(tried)
            done = sum(_done(cfg, s, r, world, c_opt, member, f) for cfg, s in cells for r in per_cell[s])
            if rc == 0:
                break
            if rc == TRANSIENT_EXIT and not tried:
                # Its training failed transiently (recorded by the cell): start
                # the cell again, in a fresh process, after the attempt's wait
                wait = RETRY_WAITS_S[launch - 1]
                _progress(f"[{done:>4}/{total}]  {name} t={t}  training failed transiently (attempt {launch}); "
                          f"starting the cell again in {wait} s")
                tail.echo()
                time.sleep(wait)
                launch += 1
                continue
            # The cell's process died. Record it, and start the cell again on
            # the replicates it had not reached, unless it died in training
            at = next((r for r in reversed(tried) if not _done(config, t, r, world, c_opt, member, f)), None)
            _record_failure({"kind": "cell", **({} if member is None else {"cohort": "confirmatory",
                                                                         "member": member}),
                             **({} if f is None else {"strength_aerobic_fraction": f}),
                             "config": config, "world": world.value,
                             "central_optimum_au_per_day": c_opt, "t": t, "exit_code": rc,
                             "during": f"r={at}" if at is not None else "training, before any replicate"})
            _progress(f"[{done:>4}/{total}]  {name} t={t}  cell process exited with code {rc} "
                      + (f"during r={at}; starting it again on the replicates after it" if at is not None
                         else "before its first replicate; going on to the next cell"))
            tail.echo()
            if not tried:
                break
        elapsed = time.perf_counter() - start
        rate = elapsed / max(done - done0, 1)
        _progress(f"cell {name} t={t} finished; matrix {done}/{total} done, "
                  f"elapsed {elapsed / 3600:.2f} h, at this pace {rate * (total - done) / 3600:.2f} h to go")
        tail.echo()
    failed = total - done
    _progress(f"matrix end: {done}/{total} runs done, {failed} without results"
              + (f" (see {FAILURES_LOG}; run the matrix again to retry them)" if failed else ""))
    tail.echo()
    os.remove(LOCK_PATH)
    return 0 if failed == 0 else 1


def _cohort_args(parser, args) -> tuple:
    """(member, store), None and None for the study run. A study run takes the
    default world and C when none is given; a confirmatory run takes the member's, and refuses a
    --world or --central-optimum that is not the member's."""
    if args.cohort == "study":
        if args.member is not None or args.store is not None:
            parser.error("--member and --store are for --cohort confirmatory")
        args.world = run_world.DEFAULT.value if args.world is None else args.world
        args.central_optimum = run_world.DEFAULT_C if args.central_optimum is None else args.central_optimum
        return None, None
    if args.member is None or args.store is None:
        parser.error("--cohort confirmatory needs --member and --store")
    try:
        world, c = estimand.member_world_and_c(args.member)
    except Exception as exc:
        parser.error(f"--member: {exc}")
    if args.world is not None and args.world != world:
        parser.error(f"--world {args.world} is not member {args.member}'s ({world})")
    if args.central_optimum is not None and float(args.central_optimum) != c:
        parser.error(f"--central-optimum {args.central_optimum!r} is not member {args.member}'s ({c!r})")
    args.world, args.central_optimum = world, c
    return args.member, args.store


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digital Talaria — Replicate Matrix")
    parser.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS)
    parser.add_argument("--training-seeds", nargs="+", type=int, default=TRAINING_SEEDS)
    # The defaults are filled by _cohort_args (the study's, or the member's)
    parser.add_argument("--world", choices=[w.value for w in run_world.World], default=None,
                        help="The dose-response world: every arm is trained and run in it.")
    parser.add_argument("--central-optimum", type=float, default=None,
                        help="C, the central optimum k3 is solved for: "
                             "every arm is trained and run at it.")
    # Internal: one cell, as the matrix runs it
    parser.add_argument("--cell", nargs=2, metavar=("CONFIG", "T"), help=argparse.SUPPRESS)
    parser.add_argument("--replicate-list", help=argparse.SUPPRESS)
    parser.add_argument("--parent", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--done", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--total", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--attempt", type=int, default=1, help=argparse.SUPPRESS)
    # A confirmatory member's run
    parser.add_argument("--cohort", choices=["study", "confirmatory"], default="study",
                        help="study (the default, as before), or confirmatory: the arms train on the study "
                             "store and the weeks run every runner of --store, member --member's store.")
    parser.add_argument("--member", help="The confirmatory member (its world and C are the run's).")
    parser.add_argument("--store", help="The directory generate_confirmatory_member wrote the member into.")
    # The directory tuning_harness.select (or equal_at_zero) wrote each member's selection into. Every
    # cell this run starts inherits it (SELECTION_ENV) and trains its arm at the member's selected setting; a member
    # without a complete selection is refused. Absent: every arm at its default (equal at zero).
    parser.add_argument("--tuning-selection", default=None,
                        help="The tuning selection directory (one <member>.json per member).")
    # The directory of type_blind's searched schedules, one <member>.json per member
    # (type_blind_simulation.write_schedule). A type_blind cell without it, or given another member's, is refused.
    parser.add_argument("--type-blind-schedules", default=None,
                        help="type_blind's searched schedules (one <member>.json per member).")
    # The rung-2 search records (reference_rungs_simulation.search_member), one
    # <member>.json per member; both rungs read them, and --type-blind-schedules for the floor they started from.
    # The like-for-like's searched schedules, one <member>.json per member; a type_blind-ll cell
    # without it, or given another member's or type_blind's, is refused.
    parser.add_argument("--type-blind-ll-schedules", default=None,
                        help="type_blind-ll's searched schedules (one <member>.json per member).")
    parser.add_argument("--rung-schedules", default=None,
                        help="the reference rungs' searched schedules (one <member>.json per member).")
    # f. Every cell this run starts installs the settings under it.
    parser.add_argument("--strength-aerobic-fraction", type=float, default=None,
                        help="Strength's aerobic fraction f (0.3 or 0.6; C = 350; the study cohort): a side run, never a family member.")
    # The parallel driver; --workdir and --matrix-root are internal (a parallel cell)
    parser.add_argument("--processes", type=int, default=1,
                        help=f"Cells run at once, 1 (serial, the default) to {MATRIX_PROCESSES_MAX}; at most "
                             f"{sequence_cap.SEQUENCE_CAP} sasrec or transformer cells at once.")
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    parser.add_argument("--matrix-root", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tuning_selection:
        os.environ[tuning_harness.SELECTION_ENV] = os.path.abspath(args.tuning_selection)
    if args.type_blind_schedules:   # every cell this run starts inherits it
        os.environ[TYPE_BLIND_SCHEDULES_ENV] = os.path.abspath(args.type_blind_schedules)
    if args.type_blind_ll_schedules:
        os.environ[TYPE_BLIND_LL_SCHEDULES_ENV] = os.path.abspath(args.type_blind_ll_schedules)
    if args.rung_schedules:
        os.environ[RUNG_SCHEDULES_ENV] = os.path.abspath(args.rung_schedules)
    member, store = _cohort_args(parser, args)
    if args.cell:
        if args.workdir:   # a parallel cell, in its own working directory
            _enter_cell_workdir(args.workdir, args.matrix_root)
        _install_stand_in()   # the tests' stand-in cell; nothing unless STAND_IN_ENV is set
        os.makedirs(CELLS_DIR, exist_ok=True)
        sys.exit(run_cell(args.cell[0], int(args.cell[1]), [int(r) for r in args.replicate_list.split(",")],
                          args.parent, args.done, args.total, attempt=args.attempt, world=args.world,
                          central_optimum_au_per_day=args.central_optimum, member=member, store=store,
                          **({} if args.strength_aerobic_fraction is None
                             else {"f": args.strength_aerobic_fraction})))
    for t in args.training_seeds:
        if t not in TRAINING_SEEDS:
            parser.error(f"--training-seeds: {t} is not one of the seed pairs {SEED_PAIRS}")
    if not 1 <= args.processes <= MATRIX_PROCESSES_MAX:
        parser.error(f"--processes is 1 to {MATRIX_PROCESSES_MAX}")
    sys.exit(run_matrix(args.configs, args.training_seeds, world=args.world,
                        central_optimum_au_per_day=args.central_optimum, member=member, store=store,
                        **({} if args.strength_aerobic_fraction is None
                           else {"f": args.strength_aerobic_fraction}),
                        processes=args.processes))
