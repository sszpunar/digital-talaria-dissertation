"""
cell_check.py
-------------
Digital Talaria - the per-cell sanity check of the study run.

Every study-run cell gets a cheap sanity check: finite values, values in plausible ranges, and outputs matching their
manifests. A crash or a failed check means the cell is re-run, under the matrix's existing retry rule.

It reads one run's own outputs only, after its 20 weeks and before its results directory is made final
(replicate_matrix._write_run's `check`): the race-day file and the panel file race_day_record.write wrote, their
manifests, and the run's meta.json and results files. It reads no other run's output and compares nothing between
arms. It changes nothing: a run that passes is written byte for byte as before. A run that fails raises
CellCheckFailed; replicate_matrix.run_cell records it as a failed run (not transient, so not retried in that
invocation; the run has no results, so starting the matrix again re-runs it: "A run that has results is never run
again, so starting the matrix again resumes it, and retries what failed", replicate_matrix's docstring) and removes
the attempt's race-day and panel files (discard_race_day_files), so no failed run's file is left for the estimand.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import tarfile
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from src.data_gen.training_load import runner_vdot
from src.evaluation import estimand as E
from src.evaluation import panels as PN
from src.simulation import race_day_record

# The bounds, each with its source:
# performance >= 0: the clamp, ground_truth_physiology.py:1514 "capacity = max(0.0, raw_capacity)", and :1535
# "performance=float(capacity / economy_factor)" with a factor <= 0 refused (EconomyFactorNotPositiveError, :575,
# raised at :1466). The code gives no upper bound and none is declared, so none is checked.
PERFORMANCE_FLOOR = 0.0
# the minimum start-of-day performance is at most race-day performance: race_day_record.py:101 "least =
# min(float(physiology.morning_performance_min), race)", so exactly (a tolerance of 0)
MIN_START_OVER_RACE_DAY_TOLERANCE = 0.0
# a week of the panel file: race_day_record's panel rows read panels.runner_weeks; the bounds are the panel file's own
# (panels.py, _check_panel_file), read by PN.read_panel_file, and these two, restated here so a plant can loosen them
DAYS_PER_WEEK = PN.DAYS                      # nonrest and high-intensity sessions in [0, 7] (panels.py:98)
WEEKS = PN.WEEKS                             # 20 weeks per runner (panels.py:97)
# meta.json's counts, per simulated runner (replicate_matrix.LOG_ENTRIES_PER_RUNNER, SPSS_ROWS_PER_RUNNER)
LOG_ENTRIES_PER_RUNNER = 140
SPSS_ROWS_PER_RUNNER = 20
REFERENCES = ("heuristic", "oracle")         # no training seed in their race-day file (race_day_record.seed_pair_of)


class CellCheckFailed(RuntimeError):
    """A run whose own outputs are not finite, not in their code-stated ranges, or do not match their manifests."""


def _fail(problems: List[str], where: str) -> None:
    if problems:
        raise CellCheckFailed(f"cell check failed ({where}): " + "; ".join(problems[:12])
                              + (f"; and {len(problems) - 12} more" if len(problems) > 12 else ""))


def non_finite(value: object, path: str = "") -> List[str]:
    """Every number in a JSON value (nested dicts and lists) that is not finite, by its path."""
    out: List[str] = []
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return out
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            out.append(f"{path or '.'}={value!r}")
        return out
    if isinstance(value, Mapping):
        for k, v in value.items():
            out.extend(non_finite(v, f"{path}/{k}"))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            out.extend(non_finite(v, f"{path}[{i}]"))
    return out


def _load_json(path: str) -> object:
    with open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))   # json reads NaN and Infinity, so the finite-value check can see them


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def simulated_profiles(arm: object) -> list:
    """The runners the arm's 20 weeks ran, in order (as _Arm._train lists them)."""
    profiles = getattr(arm, "_profiles", None)
    if profiles is not None:                       # the TFN labels: (simulation, training)
        return list(profiles[0])
    sim = arm.sim
    split = getattr(sim, "_split", None)
    return list(split[1] if split else sim._simulation)


def begin_attempt(arm: object) -> None:
    """Before an attempt: forget the race-day and panel files of an earlier attempt, so only this attempt's are
    checked or discarded."""
    sim = getattr(arm, "sim", None)
    if sim is not None:
        sim.race_day_file = None
        sim.panel_file = None


def discard_race_day_files(arm: object) -> List[str]:
    """After a failed attempt: remove the race-day and panel files this attempt wrote, manifest first (a file
    without its manifest is refused by the reader). Returns the paths removed."""
    sim = getattr(arm, "sim", None)
    removed: List[str] = []
    for path in (getattr(sim, "race_day_file", None), getattr(sim, "panel_file", None)):
        if not path:
            continue
        for p in (str(E.manifest_path(path)), str(path)):
            if os.path.exists(p):
                os.remove(p)
                removed.append(p)
    if sim is not None:
        sim.race_day_file = None
        sim.panel_file = None
    return removed


# ---------------------------------------------------------------------------
# The race-day and panel files
# ---------------------------------------------------------------------------

def _expected_key(arm: object, r: int, ids: Sequence[str]):
    """(arm label, member, cohort, seed pair) the run's race-day file is named by, or None if it names none."""
    world = getattr(arm, "world", None)
    world = world.value if hasattr(world, "value") else world
    member = E.member_of(world, float(arm.central_optimum_au_per_day))
    cohort = race_day_record.cohort_of(ids)
    pair = race_day_record.seed_pair_of(None if arm.config in REFERENCES else int(arm.t), int(r))
    if member is None or cohort is None or pair is None:
        return None
    return member, cohort, pair


def check_race_day_files(arm: object, r: int, cell: Mapping, stores=None) -> List[str]:
    """The checks on the run's race-day and panel files."""
    problems: List[str] = []
    profiles = simulated_profiles(arm)
    ids = [p.runner_id for p in profiles]
    key = _expected_key(arm, r, ids)
    sim = arm.sim
    rpath, ppath = getattr(sim, "race_day_file", None), getattr(sim, "panel_file", None)
    if key is None:
        if rpath or ppath:
            problems.append("the run names no filed member, cohort and seed pair, yet wrote a race-day or panel file")
        return problems
    if not rpath or not ppath:
        return [f"the run is {key} but wrote no race-day file and panel file "
                f"({getattr(sim, 'race_day_not_written', None)!r})"]
    member, cohort, pair = key
    label = os.path.basename(rpath).split("__", 1)[0]
    try:   # each file against its manifest (file_sha256, ids, count, arm, member, cohort, seeds), and as
        # the readers refuse them (finite, >= 0, floored iff 0.0, vdot0 > 0; a panel week's bounds)
        rf = E.read_runner_file(rpath, member=member, cohort=cohort, seed_pair=pair)
        pf = PN.read_panel_file(ppath, member=member, cohort=cohort, arm=rf.arm, seed_pair=pair)
    except (E.RecordRefused, OSError, ValueError) as exc:
        return [f"a file is refused by its reader: {exc}"]
    if rf.arm != label:
        problems.append(f"the race-day file's arm {rf.arm!r} is not its name's {label!r}")
    by_id = {p.runner_id: p for p in profiles}
    if [row.runner_id for row in rf.rows] != ids:
        problems.append("the race-day file's runners are not the runners the arm simulated, in order")
    if [row.runner_id for row in pf.rows] != ids:
        problems.append("the panel file's runners are not the runners the arm simulated, in order")
    for row in rf.rows:
        p = by_id.get(row.runner_id)
        if row.raceday_performance < PERFORMANCE_FLOOR or row.min_start_of_day_performance < PERFORMANCE_FLOOR:
            problems.append(f"{row.runner_id}: performance below {PERFORMANCE_FLOOR}")
        if row.min_start_of_day_performance > row.raceday_performance + MIN_START_OVER_RACE_DAY_TOLERANCE:
            problems.append(f"{row.runner_id}: minimum start-of-day performance {row.min_start_of_day_performance!r} "
                            f"above race-day performance {row.raceday_performance!r}")
        # race_day_record.py:103 "vdot0=float(runner_vdot(profile))"
        if p is not None and row.vdot0 != float(runner_vdot(p)):
            problems.append(f"{row.runner_id}: vdot0 {row.vdot0!r} is not the profile's {float(runner_vdot(p))!r}")
        pace = E.race_day_pace(row.raceday_performance, row.vdot0)   # declared physical bound: pace positive (s/mi)
        if not (math.isfinite(pace) and pace > 0.0):
            problems.append(f"{row.runner_id}: race-day pace {pace!r} is not a finite positive number")
    race_vdot = {row.runner_id: row.vdot0 for row in rf.rows}
    for row in pf.rows:
        p = by_id.get(row.runner_id)
        if row.vdot0 != race_vdot.get(row.runner_id):
            problems.append(f"{row.runner_id}: the panel file's vdot0 is not the race-day file's")
        # race_day_record.py:131 "weekly_mileage_baseline_mi=float(profile.weekly_mileage_baseline_mi)"
        if p is not None and row.weekly_mileage_baseline_mi != float(p.weekly_mileage_baseline_mi):
            problems.append(f"{row.runner_id}: the panel file's baseline is not the profile's")
        if len(row.weeks) != WEEKS:
            problems.append(f"{row.runner_id}: {len(row.weeks)} weeks, not {WEEKS}")
        for w, wk in enumerate(row.weeks, start=1):
            if not (0 <= wk.nonrest_sessions <= DAYS_PER_WEEK and 0 <= wk.high_intensity_sessions
                    <= wk.nonrest_sessions):
                problems.append(f"{row.runner_id} week {w}: sessions outside [0, {DAYS_PER_WEEK}]")
    for path in (rpath, ppath):   # every number in both files and both manifests
        for doc_path in (path, str(E.manifest_path(path))):
            bad = non_finite(_load_json(doc_path))
            if bad:
                problems.append(f"{os.path.basename(doc_path)}: non-finite {bad[:3]}")
    # the identity blocks and the training fingerprint, where the run records them (run_stores.records_blocks)
    for path in (rpath, ppath):
        manifest = _load_json(str(E.manifest_path(path)))
        if stores is not None and stores.records_blocks():
            for name, block in stores.manifest_blocks().items():
                if manifest.get(name) != block:
                    problems.append(f"{os.path.basename(path)}'s manifest: {name} is not the run's")
            # the fingerprint _Arm.prepare kept on the driver, which the cell records as meta.json's "training"
            if manifest.get("training_fingerprint", "absent") != cell.get("training"):
                problems.append(f"{os.path.basename(path)}'s manifest: training_fingerprint is not the cell's")
    return problems


# ---------------------------------------------------------------------------
# meta.json and the results files
# ---------------------------------------------------------------------------

def check_results(arm: object, r: int, meta: Mapping, directory: str, cell: Mapping) -> List[str]:
    """The checks on meta.json (as it will be written) and the results files in `directory` (the run's temporary
    results directory, before it is made final)."""
    problems: List[str] = []
    ids = [p.runner_id for p in simulated_profiles(arm)]
    n = len(ids)
    bad = non_finite(meta)
    if bad:
        problems.append(f"meta.json: non-finite {bad[:3]}")
    world = arm.world.value if hasattr(arm.world, "value") else arm.world
    for key, want in (("config", arm.config), ("training_seed", arm.t), ("replicate_seed", r), ("world", world),
                      ("central_optimum_au_per_day", arm.central_optimum_au_per_day),
                      ("training", cell.get("training"))):
        if meta.get(key) != want:
            problems.append(f"meta.json: {key} is {meta.get(key)!r}, the run's {want!r}")
    counts = meta.get("counts") or {}
    for key, want in (("log_runners", n), ("log_entries", LOG_ENTRIES_PER_RUNNER * n),
                      ("distinct_log_ids", counts.get("log_entries")), ("spss_rows", SPSS_ROWS_PER_RUNNER * n),
                      ("spss_runners", n)):
        if counts.get(key) != want:                                 # the counts the run's n gives
            problems.append(f"meta.json: counts {key} is {counts.get(key)!r}, expected {want!r}")
    files = meta.get("files") or {}                                  # each file against meta.json's hash
    for name, want in files.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            problems.append(f"{name} is named in meta.json and not written")
            continue
        with open(path, "rb") as f:
            if _sha256(f.read()) != want:
                problems.append(f"{name}'s sha256 is not meta.json's")
    tar_path = os.path.join(directory, "logs.tar.gz")
    if os.path.isfile(tar_path):
        with open(tar_path, "rb") as f, gzip.GzipFile(fileobj=io.BytesIO(f.read())) as gz, \
                tarfile.open(fileobj=gz) as tar:
            logs = {m.name: tar.extractfile(m).read() for m in tar.getmembers()}
        if sorted(name[:-len(".json")] for name in logs) != sorted(ids):
            problems.append("logs.tar.gz holds other runners' logs than the run's")
        if _sha256("".join(f"{k}\t{_sha256(logs[k])}\n" for k in sorted(logs)).encode()) != meta.get("logs_sha256"):
            problems.append("logs.tar.gz's logs do not hash to meta.json's logs_sha256")
        entries = sum(len(json.loads(v)) for v in logs.values())
        if entries != counts.get("log_entries"):
            problems.append(f"logs.tar.gz holds {entries} entries, meta.json counts {counts.get('log_entries')!r}")
    else:
        problems.append("logs.tar.gz is not written")
    spss = os.path.join(directory, "spss_export.csv")
    if os.path.isfile(spss):
        with open(spss, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != counts.get("spss_rows") or {row.get("runner_id") for row in rows} != set(ids):
            problems.append("spss_export.csv's rows or runners are not meta.json's counts and the run's runners")
    return problems


def check_run(arm: object, r: int, meta: Mapping, directory: str, cell: Mapping) -> None:
    """The cell sanity check of one run: raises CellCheckFailed, naming every problem found, unless
    the run's race-day and panel files, their manifests, meta.json and its results files all pass the checks. The
    stores the run recorded are the arm's (a confirmatory run) or its driver's (a study run)."""
    from src.simulation import run_stores
    stores = getattr(arm, "stores", None) or run_stores.of(getattr(arm, "sim", None))
    problems = check_race_day_files(arm, r, cell, stores) + check_results(arm, r, meta, directory, cell)
    if stores is not None and stores.records_blocks():
        for name, block in stores.manifest_blocks().items():
            if meta.get(name) != block:
                problems.append(f"meta.json: {name} is not the run's")
    _fail(problems, f"{arm.config} t={arm.t} r={r}")
