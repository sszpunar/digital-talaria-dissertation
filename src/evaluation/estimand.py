"""
The estimand: race-day pace, the floor, class values, selection, Delta, alpha, the nested bootstrap and the
descriptive figures.

The design
----------
F and A are selected on the study cohort and scored on the confirmatory cohort, and re-selected in every
resample. Resampling is paired, pace is taken per runner before averaging, and no ratio of improvements is formed.
The bootstrap resamples the five seed pairs, then the runners. The percentile interval is numpy's "linear"
percentile. Exact ties go to the first label in code-point order. The like-for-like `type_blind` and TFN-noG
figures put the substitute in its original's place inside its class and re-select there, in the headline and in
every resample (`ClassLists.substitutes`). `floor_sensitivity` re-runs selection and the interval at 0.25 and
0.75. The floored counts are kept per seed pair with their sum over the five. `per_arm_table` gives each arm's
descriptive figures.

What it reads
-------------
Only the per-runner files, in the format defined here (`RunnerFile`): per runner after week 20, `runner_id`,
race-day performance, `floored_raceday`, the minimum start-of-day performance over t = 0 to 140, and `vdot0`
(written by the drivers from `runner_vdot(profile)`; a runner with two VDOT0s across one member's files is
refused); one file per (arm, member, cohort, seed pair), each with a manifest (`manifest_path`), on the
training-log manifests' pattern, and the reader refuses a file without its own. Writers import
`write_runner_file` from here. The class lists are data, never code: `ClassLists` is built by the caller.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.data_gen.daniels import race_time_from_vdot
from src.data_gen.training_load import runner_vdot

# ---------------------------------------------------------------------------
# Declared values
# ---------------------------------------------------------------------------

RACE_DISTANCE_KM = 42.195                       # the study block is a "20-week marathon plan"
KM_PER_MILE = 1.609344                          # the international mile, exact
RACE_DISTANCE_MI = RACE_DISTANCE_KM / KM_PER_MILE   # 26.2188 mi: every reported pace is s/mi
PACE_FLOOR = 0.5                                # max(performance, 0.5), every runner and arm
FLOOR_SENSITIVITY: Tuple[float, float] = (0.25, 0.75)   # declared unanchored
BOOTSTRAP_B = 2000
BOOTSTRAP_ROOT = 9312                           # default_rng([9312, member index])
INTERVAL_PERCENTILES: Tuple[float, float] = (2.5, 97.5)
# numpy's default, method="linear" (Hyndman and Fan type 7), declared.
PERCENTILE_METHOD: str = "linear"
INTAKE_PERFORMANCE = 1.0                        # tests/test_race_ready_start.py

# Five (training seed, replicate seed) pairs, in a fixed order; index k is the seed pair's index.
SEED_PAIRS: Tuple[Tuple[int, int], ...] = ((42, 42), (1042, 43), (2042, 44), (3042, 45), (4042, 46))

# The members are numbered 0-5 and never renumbered.
MEMBERS: Tuple[str, ...] = ("C300-turnover", "C300-monotone", "C350-turnover",
                            "C350-monotone", "C400-turnover", "C400-monotone")

# The cohorts the estimand reads, and their sizes (the bootstrap draws 2,952 and 3,000).
COHORTS: Tuple[str, ...] = ("study", "confirmatory")
FILED_COHORT_SIZES: Dict[str, int] = {"study": 2952, "confirmatory": 3000}

SCHEMA_NAME = "talaria-estimand-runner-file"
# VDOT0 is the fifth field, so the module reads only its files; a version-1 file is refused.
SCHEMA_VERSION = 2
RUNNER_FIELDS: Tuple[str, ...] = ("runner_id", "raceday_performance", "floored_raceday",
                                  "min_start_of_day_performance", "vdot0")
_FIELDS = RUNNER_FIELDS

# Each file's manifest, on the pattern of the training-log manifests
# (src/data_gen/log_provenance.py). Named <file name without .json>.manifest, not *.json, as
# provenance.manifest is; removed BEFORE its file is written and written only AFTER, so an interrupted write leaves
# no manifest; the reader refuses a file without one, or with one that does not match the file on every key field.
MANIFEST_SCHEMA = 1
MANIFEST_SUFFIX = ".manifest"
_MANIFEST_KEYS = ("schema", "file_schema", "file_schema_version", "arm", "member", "member_index", "world",
                  "central_optimum_au_per_day", "cohort", "training_seed", "replicate_seed", "runner_ids", "runners",
                  "file_sha256")


class RecordRefused(ValueError):
    """A per-runner file, or a set of them, that the estimand does not accept."""


# ---------------------------------------------------------------------------
# The pace
# ---------------------------------------------------------------------------

def intake_vdot(profile) -> float:
    """VDOT0: `runner_vdot(profile)`, the value the simulator paces every session from."""
    return runner_vdot(profile)


def race_day_pace(performance: float, vdot0: float, floor: float = PACE_FLOOR) -> float:
    """Race-day pace, s/mi: 60 x race_time_from_vdot(42.195, VDOT0 x max(performance,
    floor)) / 26.2188, the marathon in miles (42.195 / 1.609344). Every pace this layer reports is this one.
    """
    return 60.0 * race_time_from_vdot(RACE_DISTANCE_KM, vdot0 * max(performance, floor)) / RACE_DISTANCE_MI


def intake_pace(vdot0: float) -> float:
    """Intake pace, s/mi: the race-day pace at performance 1.0."""
    return race_day_pace(INTAKE_PERFORMANCE, vdot0)


def intake_race_speed_kmh(vdot0: float) -> float:
    """The speed for the read, km/h: 60 x 42.195 / race_time_from_vdot(42.195, VDOT0)."""
    return 60.0 * RACE_DISTANCE_KM / race_time_from_vdot(RACE_DISTANCE_KM, vdot0)


# ---------------------------------------------------------------------------
# The per-runner file (its format is defined once here)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunnerRow:
    """One runner, after week 20. Types traced: `runner_id` is a str (`profile_generator.py`, RunnerProfile);
    `performance` is a float (`PhysiologicalState.performance`); `floored_raceday` is race-day performance
    exactly 0.0, so a bool. `vdot0` is `runner_vdot(profile)`, a float > 0."""
    runner_id: str
    raceday_performance: float
    floored_raceday: bool
    min_start_of_day_performance: float
    vdot0: float


@dataclass(frozen=True)
class RunnerFile:
    arm: str
    member: str
    cohort: str
    seed_pair: Tuple[int, int]
    rows: Tuple[RunnerRow, ...]


def member_index(member: str) -> int:
    """The member's index, 0-5 (the bootstrap's `default_rng([9312, member index])`)."""
    if member not in MEMBERS:
        raise RecordRefused(f"member {member!r} is not one of the filed members {MEMBERS}")
    return MEMBERS.index(member)


def member_world_and_c(member: str) -> Tuple[str, float]:
    """The member's world and C, as its name gives them ("C300-turnover": ("turnover", 300.0))."""
    member_index(member)
    c, world = member.split("-", 1)
    return world, float(c[1:])


def member_of(world: str, central_optimum_au_per_day: float) -> Optional[str]:
    """The member a run of this world and C is, or None if it is none of the six."""
    for m in MEMBERS:
        if member_world_and_c(m) == (str(world), float(central_optimum_au_per_day)):
            return m
    return None


def _check_key(arm: str, member: str, cohort: str, seed_pair: Sequence[int]) -> Tuple[int, int]:
    member_index(member)
    if cohort not in COHORTS:
        raise RecordRefused(f"cohort {cohort!r} is not one the estimand reads {COHORTS}")
    if len(seed_pair) != 2:
        raise RecordRefused(f"seed pair {tuple(seed_pair)!r} is not a (training, replicate) pair")
    pair = (int(seed_pair[0]), int(seed_pair[1]))
    if pair not in SEED_PAIRS:
        raise RecordRefused(f"seed pair {tuple(seed_pair)!r} is not one of the seed pairs {SEED_PAIRS}")
    if not arm or "__" in arm or any(c in arm for c in '/\\:*?"<>|') or arm != arm.strip():
        raise RecordRefused(f"arm label {arm!r} cannot be written in a file name")
    return pair


def runner_file_name(arm: str, member: str, cohort: str, seed_pair: Sequence[int]) -> str:
    """`<arm>__<member>__<cohort>__t<training seed>_r<replicate seed>.json`."""
    t, r = _check_key(arm, member, cohort, seed_pair)
    return f"{arm}__{member}__{cohort}__t{t}_r{r}.json"


def _check_row(row: RunnerRow, where: str) -> None:
    if not isinstance(row.runner_id, str) or not row.runner_id:
        raise RecordRefused(f"{where}: runner_id {row.runner_id!r} is not a non-empty str")
    for name in ("raceday_performance", "min_start_of_day_performance"):
        v = getattr(row, name)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0.0:
            raise RecordRefused(f"{where}: {row.runner_id} {name}={v!r} is not a finite float >= 0 (the clamp)")
    if not isinstance(row.floored_raceday, bool):
        raise RecordRefused(f"{where}: {row.runner_id} floored_raceday={row.floored_raceday!r} is not a bool")
    if row.floored_raceday != (row.raceday_performance == 0.0):
        raise RecordRefused(f"{where}: {row.runner_id} floored_raceday={row.floored_raceday} but race-day "
                            f"performance is {row.raceday_performance!r} (floored means exactly 0.0)")
    v = row.vdot0
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0.0:
        raise RecordRefused(f"{where}: {row.runner_id} vdot0={v!r} is not a finite float > 0")


def _check_file(rf: RunnerFile, where: str) -> None:
    _check_key(rf.arm, rf.member, rf.cohort, rf.seed_pair)
    ids = [r.runner_id for r in rf.rows]
    if len(set(ids)) != len(ids):
        raise RecordRefused(f"{where}: duplicate runner_id")
    if not ids:
        raise RecordRefused(f"{where}: no runners")
    for r in rf.rows:
        _check_row(r, where)


def manifest_path(path: Union[str, Path]) -> Path:
    """The manifest beside a per-runner file: `<arm>__<member>__<cohort>__t<t>_r<r>.manifest`."""
    path = Path(path)
    return path.with_name(path.name[:-len(".json")] + MANIFEST_SUFFIX if path.name.endswith(".json")
                          else path.name + MANIFEST_SUFFIX)


def _manifest_for(rf: RunnerFile, data: bytes) -> Dict[str, object]:
    """The key fields a file's manifest carries, from the file itself: what the reader compares, field by field."""
    world, c = member_world_and_c(rf.member)
    return {
        "schema": MANIFEST_SCHEMA,
        "file_schema": SCHEMA_NAME,
        "file_schema_version": SCHEMA_VERSION,
        "arm": rf.arm,
        "member": rf.member,
        "member_index": member_index(rf.member),
        "world": world,
        "central_optimum_au_per_day": c,
        "cohort": rf.cohort,
        "training_seed": int(rf.seed_pair[0]),
        "replicate_seed": int(rf.seed_pair[1]),
        "runner_ids": sorted(r.runner_id for r in rf.rows),
        "runners": len(rf.rows),
        "file_sha256": hashlib.sha256(data).hexdigest(),
    }


def write_runner_file(directory: Union[str, Path], rf: RunnerFile,
                      provenance: Optional[Mapping[str, object]] = None) -> Path:
    """Write one per-runner file under its canonical name, and its manifest; return the file's path. Refuses what
    the reader refuses. `provenance` is what the writer records of where the rows came
    from, as the training-log manifests record it (`log_provenance.expected_manifest`: the profiles' hash, the
    generator's source closure and hash, the runtime versions); it may not overwrite a key field."""
    _check_file(rf, "write")
    provenance = dict(provenance or {})
    clash = sorted(set(provenance) & set(_MANIFEST_KEYS))
    if clash:
        raise RecordRefused(f"provenance may not set the manifest's key fields {clash}")
    path = Path(directory) / runner_file_name(rf.arm, rf.member, rf.cohort, rf.seed_pair)
    doc = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "arm": rf.arm,
        "member": rf.member,
        "member_index": member_index(rf.member),
        "cohort": rf.cohort,
        "training_seed": int(rf.seed_pair[0]),
        "replicate_seed": int(rf.seed_pair[1]),
        "fields": list(_FIELDS),
        "runners": [[r.runner_id, float(r.raceday_performance), bool(r.floored_raceday),
                     float(r.min_start_of_day_performance), float(r.vdot0)] for r in rf.rows],
    }
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode("utf-8")
    manifest = dict(_manifest_for(rf, data), **provenance)
    mpath = manifest_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mpath.exists():
        mpath.unlink()                       # first: an interrupted write leaves no manifest
    path.write_bytes(data)
    tmp = mpath.with_name(mpath.name + ".tmp")
    tmp.write_bytes((json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    os.replace(tmp, mpath)                   # last: the file is written
    return path


def _check_manifest(path: Path, rf: RunnerFile, data: bytes) -> None:
    """Refuse a file without its manifest, or whose manifest is not this file's on every key field."""
    mpath = manifest_path(path)
    try:
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise RecordRefused(f"{path.name}: no readable manifest {mpath.name} ({exc})") from exc
    if not isinstance(manifest, dict):
        raise RecordRefused(f"{path.name}: manifest {mpath.name} is not an object")
    for key, value in _manifest_for(rf, data).items():
        if manifest.get(key) != value:
            raise RecordRefused(f"{path.name}: its manifest's {key} is {manifest.get(key)!r}, the file's {value!r}")


def read_runner_file(path: Union[str, Path], *, member: str, cohort: str, arm: Optional[str] = None,
                     seed_pair: Optional[Sequence[int]] = None) -> RunnerFile:
    """Read one per-runner file. Refuses a file from another member or cohort (by its header, whatever its
    name), a header that does not match its file name, and any malformed row; and a file
    without its manifest, or whose manifest names another arm, member, cohort or seed pair, other runners, or
    other bytes."""
    path = Path(path)
    member_index(member)
    try:
        data = path.read_bytes()
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise RecordRefused(f"{path.name}: unreadable ({exc})") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_NAME or doc.get("schema_version") != SCHEMA_VERSION:
        raise RecordRefused(f"{path.name}: not a {SCHEMA_NAME} v{SCHEMA_VERSION} file")
    if doc.get("member") != member:
        raise RecordRefused(f"{path.name}: member {doc.get('member')!r}, expected {member!r}")
    if doc.get("member_index") != member_index(member):
        raise RecordRefused(f"{path.name}: member_index {doc.get('member_index')!r} does not match {member!r}")
    if doc.get("cohort") != cohort:
        raise RecordRefused(f"{path.name}: cohort {doc.get('cohort')!r}, expected {cohort!r}")
    if doc.get("fields") != list(_FIELDS):
        raise RecordRefused(f"{path.name}: fields {doc.get('fields')!r}, expected {list(_FIELDS)}")
    pair = (doc.get("training_seed"), doc.get("replicate_seed"))
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in pair):
        raise RecordRefused(f"{path.name}: seed pair {pair!r} is not two integers")
    file_arm = doc.get("arm")
    if not isinstance(file_arm, str):
        raise RecordRefused(f"{path.name}: arm {file_arm!r} is not a str")
    if path.name != runner_file_name(file_arm, member, cohort, pair):
        raise RecordRefused(f"{path.name}: header names {runner_file_name(file_arm, member, cohort, pair)}")
    if arm is not None and file_arm != arm:
        raise RecordRefused(f"{path.name}: arm {file_arm!r}, expected {arm!r}")
    if seed_pair is not None and pair != tuple(seed_pair):
        raise RecordRefused(f"{path.name}: seed pair {pair!r}, expected {tuple(seed_pair)!r}")
    raw = doc.get("runners")
    if not isinstance(raw, list) or not all(isinstance(r, list) and len(r) == len(_FIELDS) for r in raw):
        raise RecordRefused(f"{path.name}: runners are not rows of {len(_FIELDS)} fields")
    rf = RunnerFile(arm=file_arm, member=member, cohort=cohort, seed_pair=(pair[0], pair[1]),
                    rows=tuple(RunnerRow(*r) for r in raw))
    _check_file(rf, path.name)
    _check_manifest(path, rf, data)          # last, so a malformed row is refused as one
    return rf


# ---------------------------------------------------------------------------
# One member's records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CohortRecords:
    """One cohort of one member: arrays indexed [arm, seed pair (SEED_PAIRS order), runner (sorted runner_id)];
    `vdot0` indexed [runner] (one value per runner in every file, or refused)."""
    cohort: str
    arms: Tuple[str, ...]
    runner_ids: Tuple[str, ...]
    performance: np.ndarray
    floored_raceday: np.ndarray
    min_start_of_day: np.ndarray
    vdot0: np.ndarray

    @property
    def n_runners(self) -> int:
        return len(self.runner_ids)

    def arm_index(self, arm: str) -> int:
        return self.arms.index(arm)


@dataclass(frozen=True)
class MemberRecords:
    member: str
    study: CohortRecords
    confirmatory: CohortRecords

    @property
    def member_index(self) -> int:
        return member_index(self.member)


def _assemble(files: Sequence[RunnerFile], cohort: str, arms: Sequence[str]) -> CohortRecords:
    by_key = {(f.arm, f.seed_pair): f for f in files}
    ids0: Optional[Tuple[str, ...]] = None
    vdot0: Optional[Tuple[float, ...]] = None
    shape = (len(arms), len(SEED_PAIRS))
    perf = flo = mins = None
    for a, arm in enumerate(arms):
        for k, pair in enumerate(SEED_PAIRS):
            f = by_key.get((arm, pair))
            if f is None:
                raise RecordRefused(f"{cohort}: no file for arm {arm!r} at seed pair {pair}")
            rows = sorted(f.rows, key=lambda r: r.runner_id)
            ids = tuple(r.runner_id for r in rows)
            if ids0 is None:
                ids0 = ids
                perf = np.empty(shape + (len(ids),), dtype=float)
                flo = np.empty(shape + (len(ids),), dtype=bool)
                mins = np.empty(shape + (len(ids),), dtype=float)
            elif ids != ids0:
                raise RecordRefused(f"{cohort}: arm {arm!r} at seed pair {pair} has other runners than "
                                    f"{arms[0]!r} at {SEED_PAIRS[0]}: the comparison would not be paired")
            vs = tuple(float(r.vdot0) for r in rows)
            if vdot0 is None:
                vdot0 = vs
            elif vs != vdot0:
                bad = next(rid for rid, x, y in zip(ids, vs, vdot0) if x != y)
                raise RecordRefused(f"{cohort}: runner {bad}'s vdot0 in arm {arm!r} at seed pair {pair} is not its "
                                    f"vdot0 in {arms[0]!r} at {SEED_PAIRS[0]}: one runner has one VDOT0")
            perf[a, k] = [r.raceday_performance for r in rows]
            flo[a, k] = [r.floored_raceday for r in rows]
            mins[a, k] = [r.min_start_of_day_performance for r in rows]
    assert ids0 is not None and vdot0 is not None
    return CohortRecords(cohort=cohort, arms=tuple(arms), runner_ids=ids0, performance=perf,
                         floored_raceday=flo, min_start_of_day=mins, vdot0=np.array(vdot0, dtype=float))


def load_member(directory: Union[str, Path], *, member: str, arms: Iterable[str]) -> MemberRecords:
    """Read every (arm, cohort, seed pair) file of one member by its canonical name. Only that member's files
    are opened; each is refused if its header names another member, cohort, arm or seed pair."""
    member_index(member)
    arms_t = tuple(sorted(set(arms)))
    if not arms_t:
        raise RecordRefused("no arms")
    directory = Path(directory)
    out = {}
    named = {}   # (cohort, arm, pair) -> the manifest's training store and fingerprint
    for cohort in COHORTS:
        files = []
        for arm in arms_t:
            for pair in SEED_PAIRS:
                path = directory / runner_file_name(arm, member, cohort, pair)
                if not path.is_file():
                    raise RecordRefused(f"missing {path.name}")
                files.append(read_runner_file(path, member=member, cohort=cohort, arm=arm, seed_pair=pair))
                manifest = json.loads(manifest_path(path).read_bytes().decode("utf-8"))   # read and checked above
                named[(cohort, arm, pair)] = (manifest.get("training_store"), manifest.get("training_fingerprint"))
        out[cohort] = _assemble(files, cohort, arms_t)
    _check_training_stores(named, arms_t)
    return MemberRecords(member=member, study=out["study"], confirmatory=out["confirmatory"])


def _check_training_stores(named: Mapping, arms: Sequence[str]) -> None:
    """Refuse a member whose files name different
    training stores (the manifests' `training_store` blocks, absent counted as one value, so a cohort that records
    one and a cohort that does not differ), or whose study and confirmatory files of one arm at one seed pair name
    different training fingerprints."""
    stores = {json.dumps(ts, sort_keys=True) for ts, _ in named.values()}
    if len(stores) > 1:
        raise RecordRefused(f"the member's files name {len(stores)} different training stores: its two "
                            f"cohorts were not trained on one study store, or one cohort does not record it")
    for arm in arms:
        for pair in SEED_PAIRS:
            study, conf = named[("study", arm, pair)][1], named[("confirmatory", arm, pair)][1]
            if study != conf:
                raise RecordRefused(f"arm {arm!r} at seed pair {pair}: the study and confirmatory files name "
                                    f"different training fingerprints: {study!r} and {conf!r}")


# ---------------------------------------------------------------------------
# Class lists (data, never code)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClassLists:
    """Built by the caller. `excluded`: the exclusion list (the like-for-like
    type_blind, the interaction side variant, the TFN ablations, the reference rungs), which never enter F or A.
    `universal`: the universal fixed realizations (type_blind). `talaria`: the arms left out of the
    without-Talaria figure (the gap without TFN).
    `substitutes`: (original, substitute) pairs, data as the rest are: the like-for-like
    `type_blind` for `type_blind` and TFN-noG for TFN. Each substitute replaces its original
    inside the original's class, and F and A are re-selected by the headline's machinery (`with_substitute`)."""
    fixed: Tuple[str, ...]
    adaptive: Tuple[str, ...]
    excluded: Tuple[str, ...] = ()
    universal: Tuple[str, ...] = ()
    talaria: Tuple[str, ...] = ()
    substitutes: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        both = set(self.fixed) & set(self.adaptive)
        if both:
            raise RecordRefused(f"arms in both classes: {sorted(both)}")
        # A universal realization is a fixed policy (the fixed class is the superset, "superset maximum"), so it is
        # never adaptive. Universal within fixed (type_blind) stays accepted.
        universal_adaptive = set(self.universal) & set(self.adaptive)
        if universal_adaptive:
            raise RecordRefused(f"universal arms in the adaptive class: {sorted(universal_adaptive)}")
        # And every universal realization is in the fixed class, so universal_split = P_U - P_F always has U
        # inside F.
        universal_not_fixed = set(self.universal) - set(self.fixed)
        if universal_not_fixed:
            raise RecordRefused(f"universal arms not in the fixed class: {sorted(universal_not_fixed)}")
        seen = set()
        for pair in self.substitutes:
            if len(pair) != 2 or pair[0] == pair[1]:
                raise RecordRefused(f"substitute {pair!r} is not an (original, substitute) pair of two arms")
            original, substitute = pair
            if original not in set(self.fixed) | set(self.adaptive) or original in set(self.excluded):
                raise RecordRefused(f"substitute {substitute!r}: its original {original!r} is not a candidate of "
                                    f"either class")
            if substitute in seen:
                raise RecordRefused(f"substitute {substitute!r} is named twice")
            seen.add(substitute)

    def with_substitute(self, original: str, substitute: str) -> "ClassLists":
        """These class lists with `substitute` in `original`'s place inside its class, and off the exclusion
        list. Only F and A are formed on them: no universal, Talaria or further
        substitute figure."""
        if (original, substitute) not in self.substitutes:
            raise RecordRefused(f"({original!r}, {substitute!r}) is not one of the filed substitutes")

        def put(arms: Tuple[str, ...]) -> Tuple[str, ...]:
            return tuple(substitute if a == original else a for a in arms if a != substitute)

        return ClassLists(fixed=put(self.fixed), adaptive=put(self.adaptive),
                          excluded=tuple(a for a in self.excluded if a != substitute))

    def candidates(self, which: str) -> Tuple[str, ...]:
        source = {"fixed": self.fixed, "adaptive": self.adaptive, "universal": self.universal}[which]
        out = tuple(a for a in source if a not in set(self.excluded))
        if not out:
            raise RecordRefused(f"the {which} class has no candidate outside the exclusion list")
        return out

    def adaptive_without_talaria(self) -> Tuple[str, ...]:
        out = tuple(a for a in self.candidates("adaptive") if a not in set(self.talaria))
        if not out:
            raise RecordRefused("no adaptive candidate is left with Talaria left out")
        return out

    def all_arms(self) -> Tuple[str, ...]:
        return tuple(sorted(set(self.fixed) | set(self.adaptive) | set(self.universal) | set(self.excluded)
                            | set(self.talaria) | {s for _, s in self.substitutes}))


def _alphabetical_first(labels: Sequence[str]) -> str:
    """The tie rule's collation: plain code-point order of the arm labels, Python's `sorted` on the label
    strings."""
    return sorted(labels)[0]


def select_lowest(values: Mapping[str, float], candidates: Sequence[str]) -> str:
    """The candidate with the lowest P-bar; exact ties to the arm label first in alphabetical order."""
    if not candidates:
        raise RecordRefused("no candidates")
    best = min(values[c] for c in candidates)
    tied = [c for c in candidates if values[c] == best]
    return tied[0] if len(tied) == 1 else _alphabetical_first(tied)


def select_pair(values: Mapping[str, float], classes: ClassLists) -> Tuple[str, str]:
    """(F, A): the lowest P-bar in each class, outside the exclusions."""
    return select_lowest(values, classes.candidates("fixed")), select_lowest(values, classes.candidates("adaptive"))


# ---------------------------------------------------------------------------
# Pace tables and P-bar
# ---------------------------------------------------------------------------

def pace_table(records: CohortRecords, floor: float = PACE_FLOOR) -> np.ndarray:
    """Per-runner race-day pace, s/mi, indexed like records.performance, from the files' own `vdot0`."""
    out = np.empty_like(records.performance)
    for i, rid in enumerate(records.runner_ids):
        v = float(records.vdot0[i])
        cache: Dict[float, float] = {}
        col = records.performance[:, :, i]
        for idx in np.ndindex(col.shape):
            p = float(col[idx])
            if p not in cache:
                cache[p] = race_day_pace(p, v, floor)
            out[idx + (i,)] = cache[p]
    return out


def counts(indices: np.ndarray, size: int) -> np.ndarray:
    """How many times each of 0..size-1 was drawn."""
    return np.bincount(np.asarray(indices, dtype=np.int64), minlength=size).astype(float)


def arm_means(pace: np.ndarray, seed_counts: np.ndarray, runner_counts: np.ndarray) -> np.ndarray:
    """P-bar per arm: the mean of per-runner pace over the drawn (seed pair, runner) cells, each counted as
    often as it was drawn; the same seed pairs and runners for every arm (paired). With every count 1, the plain
    mean over runners and the five seed pairs."""
    total = seed_counts.sum() * runner_counts.sum()
    return np.einsum("s,asr,r->a", seed_counts, pace, runner_counts) / total


def _means_dict(arms: Sequence[str], vals: np.ndarray) -> Dict[str, float]:
    return {a: float(v) for a, v in zip(arms, vals)}


def _check_sizes(records: MemberRecords, classes: ClassLists, require_filed_sizes: bool) -> None:
    for c in (records.study, records.confirmatory):
        missing = [a for a in classes.all_arms() if a not in c.arms]
        if missing:
            raise RecordRefused(f"{c.cohort}: no records for arms {missing}")
        if require_filed_sizes and c.n_runners != FILED_COHORT_SIZES[c.cohort]:
            raise RecordRefused(f"{c.cohort}: {c.n_runners} runners, filed {FILED_COHORT_SIZES[c.cohort]}")
    if records.study.arms != records.confirmatory.arms:
        raise RecordRefused("the two cohorts hold different arms")


# ---------------------------------------------------------------------------
# The counts reported beside every figure
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FloorCounts:
    """Per seed pair, in SEED_PAIRS order. `floored_raceday`: race-day performance exactly 0.0, from the harness's own
    flag. `floored_ever`: the minimum start-of-day read, t = 0 to 140, exactly 0.0. `between_zero_and_floor`:
    0 < race-day performance < 0.5 (expected 0). `less_race_ready`: race-day performance below intake, 1.0,
    by any amount."""
    n_records: Tuple[int, ...]
    floored_raceday: Tuple[int, ...]
    floored_ever: Tuple[int, ...]
    between_zero_and_floor: Tuple[int, ...]
    less_race_ready: Tuple[int, ...]

    def total(self, name: str) -> int:
        return int(sum(getattr(self, name)))


def floor_counts(records: CohortRecords) -> Dict[str, FloorCounts]:
    out = {}
    for a, arm in enumerate(records.arms):
        p, f, m = records.performance[a], records.floored_raceday[a], records.min_start_of_day[a]
        out[arm] = FloorCounts(
            n_records=tuple(int(x) for x in np.full(p.shape[0], p.shape[1])),
            floored_raceday=tuple(int(x) for x in f.sum(axis=1)),
            floored_ever=tuple(int(x) for x in (m == 0.0).sum(axis=1)),
            between_zero_and_floor=tuple(int(x) for x in ((p > 0.0) & (p < PACE_FLOOR)).sum(axis=1)),
            less_race_ready=tuple(int(x) for x in (p < INTAKE_PERFORMANCE).sum(axis=1)),
        )
    return out


# ---------------------------------------------------------------------------
# The point estimates
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemberEstimate:
    member: str
    member_index: int
    floor: float
    fixed_best: str
    adaptive_best: str
    delta: float                      # P_F - P_A on the confirmatory cohort, s/mi; > 0: the adaptive best is faster
    alpha: float                      # P_F / P_A on race-day pace; not a ratio of improvements
    study_means: Dict[str, float]
    confirmatory_means: Dict[str, float]     # every arm but F and A: descriptive
    floor_counts: Dict[str, Dict[str, FloorCounts]]
    universal_best: Optional[str] = None
    universal_gap: Optional[float] = None    # P_U - P_A (descriptive)
    universal_split: Optional[float] = None  # P_U - P_F: the first term; universal_gap = this + delta
    without_talaria_adaptive_best: Optional[str] = None
    without_talaria_delta: Optional[float] = None   # descriptive
    substitutions: Dict[str, "SubstituteFigure"] = field(default_factory=dict)   # by substitute


@dataclass(frozen=True)
class SubstituteFigure:
    """The gap with `substitute` in `original`'s place inside its class, F and A
    re-selected on the study cohort and scored on the confirmatory cohort; descriptive.
    `original_selected`: whether the original was F or A in the headline, so a reader can tell where
    TFN is the adaptive maximum; the figure is computed in every case."""
    original: str
    substitute: str
    fixed_best: str
    adaptive_best: str
    delta: float
    alpha: float
    original_selected: bool


def _figures(study: Dict[str, float], conf: Dict[str, float], classes: ClassLists) -> Dict[str, object]:
    F, A = select_pair(study, classes)
    out: Dict[str, object] = {"F": F, "A": A, "delta": conf[F] - conf[A], "alpha": conf[F] / conf[A],
                              "U": None, "ugap": None, "usplit": None, "A_nt": None, "delta_nt": None, "subs": {}}
    if classes.universal:
        U = select_lowest(study, classes.candidates("universal"))
        out.update(U=U, ugap=conf[U] - conf[A], usplit=conf[U] - conf[F])
    if classes.talaria:
        A_nt = select_lowest(study, classes.adaptive_without_talaria())
        out.update(A_nt=A_nt, delta_nt=conf[F] - conf[A_nt])
    for original, substitute in classes.substitutes:   # the headline's machinery
        F2, A2 = select_pair(study, classes.with_substitute(original, substitute))
        out["subs"][substitute] = SubstituteFigure(original=original, substitute=substitute, fixed_best=F2,
                                                   adaptive_best=A2, delta=conf[F2] - conf[A2],
                                                   alpha=conf[F2] / conf[A2], original_selected=original in (F, A))
    return out


def estimate_member(records: MemberRecords, classes: ClassLists, *,
                    floor: float = PACE_FLOOR, require_filed_sizes: bool = True) -> MemberEstimate:
    """The headline pair and the descriptive figures for one member: F and A selected on the full study cohort
    (all runners, the five seed pairs), scored on the full confirmatory cohort."""
    _check_sizes(records, classes, require_filed_sizes)
    sp, cp = pace_table(records.study, floor), pace_table(records.confirmatory, floor)
    ns, nc = records.study.n_runners, records.confirmatory.n_runners
    ones5 = np.ones(len(SEED_PAIRS))
    study = _means_dict(records.study.arms, arm_means(sp, ones5, np.ones(ns)))
    conf = _means_dict(records.confirmatory.arms, arm_means(cp, ones5, np.ones(nc)))
    fig = _figures(study, conf, classes)
    return MemberEstimate(
        member=records.member, member_index=records.member_index, floor=floor,
        fixed_best=fig["F"], adaptive_best=fig["A"], delta=fig["delta"], alpha=fig["alpha"],
        study_means=study, confirmatory_means=conf,
        floor_counts={"study": floor_counts(records.study), "confirmatory": floor_counts(records.confirmatory)},
        universal_best=fig["U"], universal_gap=fig["ugap"], universal_split=fig["usplit"],
        without_talaria_adaptive_best=fig["A_nt"], without_talaria_delta=fig["delta_nt"],
        substitutions=fig["subs"])


# ---------------------------------------------------------------------------
# The nested, paired bootstrap with re-selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SubstituteReplicates:
    """A substitute's figure in every resample, (B,) each, re-selected on the resample."""
    original: str
    substitute: str
    fixed_best: np.ndarray
    adaptive_best: np.ndarray
    delta: np.ndarray
    alpha: np.ndarray
    original_selected: np.ndarray          # (B,) bool: the original was that resample's F or A

@dataclass(frozen=True)
class BootstrapReplicates:
    member: str
    member_index: int
    B: int
    floor: float
    arms: Tuple[str, ...]
    seed_draws: np.ndarray                 # (B, 5): indices into SEED_PAIRS, step (1)
    fixed_best: np.ndarray                 # (B,) labels re-selected in step (3)
    adaptive_best: np.ndarray
    delta: np.ndarray                      # (B,) step (5)
    alpha: np.ndarray
    confirmatory_means: np.ndarray         # (B, n arms): every arm's P-bar on the resample, descriptive
    universal_best: Optional[np.ndarray] = None
    universal_gap: Optional[np.ndarray] = None
    universal_split: Optional[np.ndarray] = None
    without_talaria_adaptive_best: Optional[np.ndarray] = None
    without_talaria_delta: Optional[np.ndarray] = None
    study_draws: Optional[np.ndarray] = None          # (B, n study), kept only on request
    confirmatory_draws: Optional[np.ndarray] = None   # (B, n confirmatory), kept only on request
    study_means: Optional[np.ndarray] = None          # (B, n arms): step (3)'s P-bar per arm
    substitutions: Dict[str, SubstituteReplicates] = field(default_factory=dict)


def bootstrap_member(records: MemberRecords, classes: ClassLists, *,
                     B: int = BOOTSTRAP_B, floor: float = PACE_FLOOR, require_filed_sizes: bool = True,
                     keep_draws: bool = False) -> BootstrapReplicates:
    """The bootstrap, per member, from `default_rng([9312, member index])`. In each resample, in this order:
    (1) five seed pairs drawn with replacement; (2) the study runners drawn with replacement, the same
    indices for every arm and at every drawn seed pair; (3) F and A re-selected on that resample; (4) the
    confirmatory runners drawn with replacement, the same indices for every arm; (5) Delta_b and alpha_b for the
    re-selected pair on that confirmatory resample, at the drawn seed pairs. A draw with replacement of n from n
    is `rng.integers(0, n, size=n)`, the stream `rng.choice(n, n, replace=True)` also gives. Runner index i is
    the i-th runner_id in sorted order. The descriptive figures are computed on the same resample: every arm's
    P-bar on both cohorts and each substitute's figure, re-selected. The draws are not changed by them."""
    _check_sizes(records, classes, require_filed_sizes)
    sp, cp = pace_table(records.study, floor), pace_table(records.confirmatory, floor)
    ns, nc, n_seed = records.study.n_runners, records.confirmatory.n_runners, len(SEED_PAIRS)
    arms = records.study.arms
    rng = np.random.default_rng([BOOTSTRAP_ROOT, records.member_index])

    seed_draws = np.empty((B, n_seed), dtype=np.int64)
    study_draws = np.empty((B, ns), dtype=np.int64) if keep_draws else None
    conf_draws = np.empty((B, nc), dtype=np.int64) if keep_draws else None
    F_b, A_b = np.empty(B, dtype=object), np.empty(B, dtype=object)
    delta, alpha = np.empty(B), np.empty(B)
    conf_means = np.empty((B, len(arms)))
    study_means = np.empty((B, len(arms)))
    has_u, has_t = bool(classes.universal), bool(classes.talaria)
    U_b = np.empty(B, dtype=object) if has_u else None
    ugap, usplit = (np.empty(B), np.empty(B)) if has_u else (None, None)
    At_b = np.empty(B, dtype=object) if has_t else None
    dnt = np.empty(B) if has_t else None
    subs = {s: {"F": np.empty(B, dtype=object), "A": np.empty(B, dtype=object), "delta": np.empty(B),
                "alpha": np.empty(B), "sel": np.empty(B, dtype=bool)} for _, s in classes.substitutes}   # each substitute's replicates

    for b in range(B):
        s = rng.integers(0, n_seed, size=n_seed)                          # (1)
        r = rng.integers(0, ns, size=ns)                                  # (2)
        seed_w = counts(s, n_seed)
        sm = arm_means(sp, seed_w, counts(r, ns))
        study = _means_dict(arms, sm)                                     # (3), inside _figures
        c = rng.integers(0, nc, size=nc)                                  # (4)
        cm = arm_means(cp, seed_w, counts(c, nc))
        fig = _figures(study, _means_dict(arms, cm), classes)             # (5)
        seed_draws[b] = s
        if keep_draws:
            study_draws[b], conf_draws[b] = r, c
        F_b[b], A_b[b], delta[b], alpha[b] = fig["F"], fig["A"], fig["delta"], fig["alpha"]
        conf_means[b] = cm
        study_means[b] = sm
        if has_u:
            U_b[b], ugap[b], usplit[b] = fig["U"], fig["ugap"], fig["usplit"]
        if has_t:
            At_b[b], dnt[b] = fig["A_nt"], fig["delta_nt"]
        for name, sf in fig["subs"].items():
            out = subs[name]
            out["F"][b], out["A"][b], out["delta"][b], out["alpha"][b], out["sel"][b] = (
                sf.fixed_best, sf.adaptive_best, sf.delta, sf.alpha, sf.original_selected)

    return BootstrapReplicates(
        member=records.member, member_index=records.member_index, B=B, floor=floor, arms=arms,
        seed_draws=seed_draws, fixed_best=F_b, adaptive_best=A_b, delta=delta, alpha=alpha,
        confirmatory_means=conf_means, universal_best=U_b, universal_gap=ugap, universal_split=usplit,
        without_talaria_adaptive_best=At_b, without_talaria_delta=dnt,
        study_draws=study_draws, confirmatory_draws=conf_draws, study_means=study_means,
        substitutions={s: SubstituteReplicates(original=o, substitute=s, fixed_best=subs[s]["F"],
                                               adaptive_best=subs[s]["A"], delta=subs[s]["delta"],
                                               alpha=subs[s]["alpha"], original_selected=subs[s]["sel"])
                       for o, s in classes.substitutes})


def percentile_interval(values: np.ndarray, method: str = PERCENTILE_METHOD) -> Tuple[float, float]:
    """The interval: the 2.5th and 97.5th percentiles of the replicates, by numpy's "linear" method."""
    lo, hi = INTERVAL_PERCENTILES
    v = np.asarray(values, dtype=float)
    return float(np.percentile(v, lo, method=method)), float(np.percentile(v, hi, method=method))


# ---------------------------------------------------------------------------
# The floor sensitivity and the per-arm table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FloorSensitivity:
    """One declared floor (unanchored): the estimate and the bootstrap re-run in full there."""
    floor: float
    estimate: MemberEstimate
    replicates: BootstrapReplicates
    delta_interval: Tuple[float, float]
    alpha_interval: Tuple[float, float]


def floor_sensitivity(records: MemberRecords, classes: ClassLists, *,
                      floors: Sequence[float] = FLOOR_SENSITIVITY, B: int = BOOTSTRAP_B,
                      require_filed_sizes: bool = True) -> Dict[float, FloorSensitivity]:
    """The floor sensitivity at 0.25 and 0.75: selection and the interval are re-run in
    full at each floor. Each floor's estimate and bootstrap are `estimate_member` and `bootstrap_member` at that
    floor, from the member's own generator, so every floor meets the same draws."""
    out: Dict[float, FloorSensitivity] = {}
    for floor in floors:
        est = estimate_member(records, classes, floor=floor, require_filed_sizes=require_filed_sizes)
        reps = bootstrap_member(records, classes, B=B, floor=floor, require_filed_sizes=require_filed_sizes)
        out[floor] = FloorSensitivity(floor=floor, estimate=est, replicates=reps,
                                      delta_interval=percentile_interval(reps.delta),
                                      alpha_interval=percentile_interval(reps.alpha))
    return out


@dataclass(frozen=True)
class ArmRow:
    """One arm's line of the per-arm table: descriptive only."""
    arm: str
    study_mean: float
    study_interval: Tuple[float, float]
    confirmatory_mean: float
    confirmatory_interval: Tuple[float, float]
    floor_counts_study: FloorCounts
    floor_counts_confirmatory: FloorCounts


def per_arm_table(estimate: MemberEstimate, replicates: BootstrapReplicates) -> Dict[str, ArmRow]:
    """Each arm's P-bar on the study and confirmatory cohorts, each with its interval from the
    same resamples, plus its floored counts; all descriptive. The point values are the estimate's; the intervals
    are the percentiles of step (3)'s and step (5)'s P-bar per arm, in the member's resamples."""
    if (estimate.member, estimate.floor) != (replicates.member, replicates.floor):
        raise RecordRefused(f"the estimate ({estimate.member}, floor {estimate.floor}) and the resamples "
                            f"({replicates.member}, floor {replicates.floor}) are not of one member at one floor")
    if replicates.study_means is None:
        raise RecordRefused("the resamples carry no study-cohort P-bar per arm")
    return {arm: ArmRow(arm=arm,
                        study_mean=estimate.study_means[arm],
                        study_interval=percentile_interval(replicates.study_means[:, i]),
                        confirmatory_mean=estimate.confirmatory_means[arm],
                        confirmatory_interval=percentile_interval(replicates.confirmatory_means[:, i]),
                        floor_counts_study=estimate.floor_counts["study"][arm],
                        floor_counts_confirmatory=estimate.floor_counts["confirmatory"][arm])
            for i, arm in enumerate(replicates.arms)}
