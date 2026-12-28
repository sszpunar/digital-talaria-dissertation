"""
Effort and safety panels. Every item is per arm, per member, per cohort, descriptive, with the estimand's bootstrap
resampling (no re-selection), and enters no selection. The no-injury statement leads (a report's, not this module's).

The items built
---------------
P1   weekly prescribed session load, AU: sum over the week's days of the logged (corrected) prescribed RPE x prescribed
     duration (`training_load.session_load`); the proposal (the proposed_* fields) beside it ("P1-proposal").
     Denominator: non-disrupted runner-weeks, weeks 1 to 20, evaluation runners.
P2   P1's weekly load / B_i, B_i = weekly_mileage_baseline_mi x session_pace_min_per_mile(VDOT0, "easy_run") x
     RPE_BY_ACTIVITY["easy_run"] (read at call time). Denominator as P1.
P3   prescribed sessions with goal RPE >= 7 (`training_load.is_high_intensity`) over prescribed non-rest sessions in
     non-disrupted weeks 1 to 20 (the denominator is the count reported with it).
P4   runner-weeks w where LOAD_SPIKE_OPERATOR(P1(w) / mean(P1(w-4..w-1)), LOAD_SPIKE_FACTOR), the detector's ratio test
     (anomaly_detector._check_load_spike; operator and constant read from the detector at call time). Weeks whose
     four-week baseline is 0 leave the denominator: runner-weeks 5 to 20 whose four-week baseline is above 0.
P5   executed load spike, "world-driven, declared in advance as expected near-equal" (`DECLARED_READING_EFFECTS`,
     carried on each P5 figure): runner-weeks w where LOAD_SPIKE_OPERATOR(X(w) / mean(X(w-4..w-1)),
     LOAD_SPIKE_FACTOR), X the week's executed dose, the sum of the doses `SimulatedPhysiology.record` computed (goal
     RPE x executed duration, the Foster dose), over non-disrupted weeks 5 to 20 whose four-week baseline is above 0.
     The test is P4's.
P6   TFN and TFN-noB (`P6_ARMS`): non-disrupted weeks the gate routed to the easiest session, by rule ("P6:<rule>",
     each rule the member's P6 files record) and in all ("P6:routed"), over non-disrupted runner-weeks; and the
     fabricated-input share ("P6:fabricated"): routed weeks whose rule reads a fabricated input
     (`FABRICATED_INPUT_RULES`, the engine's and the detector's load-ratio rules, imported) over routed weeks.
P7   weeks w the detector's ADHERENCE_CRASH check fires, over non-disrupted weeks on which it is computable by its own
     window rule (`anomaly_detector.adherence_crash_window`). The check for week w runs at day 1 of week w, on the
     plan-makers' view (`parity_features.observed`) through week w-1; week 1 is never computable.
P8   (a) floored at race day, (b) floored ever, (c) 0 < race-day performance < 0.5, over evaluation runners: the
     race-day files' fields, the counts `estimand.floor_counts` gives.
P9   turnover world only: runner-weeks whose prescribed mean daily load (P1 / 7) exceeds the runner's own w*, over all
     runner-weeks 1 to 20. Refused in the monotone world.

P10, the headroom share, is built in src/evaluation/headroom.py and read from there (`p10_figures`, below). It reads
the floor's, both rungs' and the arms' race-day files on the rungs' 300 runners, not the panel files, so
`panel_figures` does not compute it. `NOT_BUILT` is empty.

The resampling
--------------
Each item is a ratio of sums over (seed pair, runner) cells: a numerator and a denominator per (arm, seed pair,
runner). The point value takes every cell once. Each of the B resamples takes the estimand bootstrap's draws
(`e8_draws`, the same stream and order as `estimand.bootstrap_member`: per member `default_rng([9312, member index])`;
per resample five seed pairs, then the study runners, then the confirmatory runners, each with replacement), counts
each cell as often as it is drawn, and forms the same ratio; the same draws for every arm (paired). The study cohort's
figures read the seed pairs' and study runners' draws, the confirmatory cohort's the seed pairs' and confirmatory
runners'. Nothing is selected: no item reads another arm, and the estimand's selection is never called. The interval is
`estimand.percentile_interval` of the replicates, None if any replicate's denominator is 0.

What it reads
-------------
Only the per-runner files: the race-day file (`estimand`'s, for P8 and the runners) and, beside it, this module's
panel file, `<arm>__<member>__<cohort>__t<t>_r<r>.panels.json`, with its manifest
(`<...>.panels.manifest`), in the race-day file's format and on its manifest's pattern: one place (here), refused as
the race-day file is refused. The writer (`race_day_record.write`) writes both after week 20; the panel
rows are built by `runner_weeks` from the run's own log store, the week context and the gate's record.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.data_gen import plan_catalog, training_load
from src.data_gen import parity_features as pf
from src.evaluation import estimand as E
from src.evaluation import headroom   # P10
from src.models.tfn import anomaly_detector as ad
from src.models.tfn import contraindication_engine as ce
from src.simulation.runner_physiology import EXECUTED_STATUSES   # the sessions record() adds a dose for
from src.simulation.week_context import week_context

WEEKS = 20
DAYS = 7
P4_FIRST_WEEK = 5                                   # P4, P5: "runner-weeks 5 to 20" (a four-week baseline)
MEAN_DAILY_DIVISOR = 7.0                            # P9: "prescribed mean daily load (P1 / 7)"

# TFN-noB keeps the gate whose record P6 reads.
P6_ARMS: Tuple[str, ...] = ("TFN", "TFN-noB")

# P6's fabricated-input share: the rules that read the one fabricated input (the device ACWR), as the engine and
# the detector declare them, imported.
FABRICATED_INPUT_RULES: Tuple[str, ...] = tuple(ce.LOAD_RATIO_RULE_IDS) + tuple(ad.LOAD_RATIO_ANOMALY_TYPES)

NOT_BUILT: Dict[str, str] = {}

# P10: the headroom share per arm and per ceiling, and G* = P(rung 2) - P(rung 3), each with the bootstrap
# resampling on the rungs' 300 runners; descriptive, with the caveat beside every share.
p10_figures = headroom.headroom_member

# Declared reading effects carried on an item's figures.
DECLARED_READING_EFFECTS: Dict[str, str] = {
    "P5": "world-driven, declared in advance as expected near-equal",
}

PANEL_SCHEMA_NAME = "talaria-panel-runner-file"
PANEL_SCHEMA_VERSION = 2
PANEL_SUFFIX = ".panels.json"
WEEK_FIELDS: Tuple[str, ...] = ("disrupted", "prescribed_load", "proposal_load", "nonrest_sessions",
                                "high_intensity_sessions", "gate_rule", "crash_computable", "crash_fired",
                                "executed_dose")
ROW_FIELDS: Tuple[str, ...] = ("runner_id", "vdot0", "weekly_mileage_baseline_mi", "w_star", "weeks")
_MANIFEST_KEYS = ("schema", "file_schema", "file_schema_version", "arm", "member", "member_index", "world",
                  "central_optimum_au_per_day", "cohort", "training_seed", "replicate_seed", "gate_recorded",
                  "runner_ids", "runners", "file_sha256")


# ---------------------------------------------------------------------------
# The panel file
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunnerWeek:
    """One runner-week, from the run's log (P1 to P4, P9), the world's week context (disruption), the gate's record
    (P6), the detector's check on the plan-makers' view (P7), and the week's executed dose (P5), the sum of the doses
    the runner's physiology recorded (`SimulatedPhysiology.executed_doses`)."""
    disrupted: bool
    prescribed_load: float
    proposal_load: float
    nonrest_sessions: int
    high_intensity_sessions: int
    gate_rule: Optional[str]
    crash_computable: bool
    crash_fired: bool
    executed_dose: float


@dataclass(frozen=True)
class PanelRow:
    """One runner: VDOT0 (`runner_vdot(profile)`, as the race-day file's), the profile's baseline weekly miles (P2),
    w* (P9; turnover only, None in the monotone world), and its 20 weeks."""
    runner_id: str
    vdot0: float
    weekly_mileage_baseline_mi: float
    w_star: Optional[float]
    weeks: Tuple[RunnerWeek, ...]


@dataclass(frozen=True)
class PanelFile:
    arm: str
    member: str
    cohort: str
    seed_pair: Tuple[int, int]
    gate_recorded: bool
    rows: Tuple[PanelRow, ...]


def panel_file_name(arm: str, member: str, cohort: str, seed_pair: Sequence[int]) -> str:
    """The race-day file's name with `.panels.json` for `.json`."""
    return E.runner_file_name(arm, member, cohort, seed_pair)[:-len(".json")] + PANEL_SUFFIX


def _finite(v, positive: bool = False, nonneg: bool = False) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    return (v > 0.0) if positive else ((v >= 0.0) if nonneg else True)


def _check_panel_file(pf_: PanelFile, where: str) -> None:
    E._check_key(pf_.arm, pf_.member, pf_.cohort, pf_.seed_pair)
    world, _ = E.member_world_and_c(pf_.member)
    if not isinstance(pf_.gate_recorded, bool):
        raise E.RecordRefused(f"{where}: gate_recorded {pf_.gate_recorded!r} is not a bool")
    ids = [r.runner_id for r in pf_.rows]
    if not ids:
        raise E.RecordRefused(f"{where}: no runners")
    if len(set(ids)) != len(ids):
        raise E.RecordRefused(f"{where}: duplicate runner_id")
    for r in pf_.rows:
        if not isinstance(r.runner_id, str) or not r.runner_id:
            raise E.RecordRefused(f"{where}: runner_id {r.runner_id!r} is not a non-empty str")
        if not _finite(r.vdot0, positive=True):
            raise E.RecordRefused(f"{where}: {r.runner_id} vdot0={r.vdot0!r} is not a finite float > 0")
        if not _finite(r.weekly_mileage_baseline_mi, positive=True):
            raise E.RecordRefused(f"{where}: {r.runner_id} baseline {r.weekly_mileage_baseline_mi!r} is not > 0")
        if world == "turnover" and not _finite(r.w_star, positive=True):
            raise E.RecordRefused(f"{where}: {r.runner_id} w_star={r.w_star!r}: the turnover world's w* is a "
                                  f"finite float > 0")
        if world != "turnover" and r.w_star is not None:
            raise E.RecordRefused(f"{where}: {r.runner_id} w_star={r.w_star!r}: w* is undefined in the {world} "
                                  f"world, so it is None")
        if len(r.weeks) != WEEKS:
            raise E.RecordRefused(f"{where}: {r.runner_id} has {len(r.weeks)} weeks, not {WEEKS}")
        for w, wk in enumerate(r.weeks, start=1):
            bad = [name for name, ok in (
                ("disrupted", isinstance(wk.disrupted, bool)),
                ("prescribed_load", _finite(wk.prescribed_load, nonneg=True)),
                ("proposal_load", _finite(wk.proposal_load, nonneg=True)),
                ("nonrest_sessions", isinstance(wk.nonrest_sessions, int) and not isinstance(wk.nonrest_sessions, bool)
                 and 0 <= wk.nonrest_sessions <= DAYS),
                ("high_intensity_sessions", isinstance(wk.high_intensity_sessions, int)
                 and not isinstance(wk.high_intensity_sessions, bool)
                 and 0 <= wk.high_intensity_sessions <= (wk.nonrest_sessions if isinstance(wk.nonrest_sessions, int)
                                                         else -1)),
                ("gate_rule", wk.gate_rule is None or (isinstance(wk.gate_rule, str) and bool(wk.gate_rule))),
                ("crash_computable", isinstance(wk.crash_computable, bool)),
                ("crash_fired", isinstance(wk.crash_fired, bool) and (wk.crash_computable or not wk.crash_fired)),
                ("executed_dose", _finite(wk.executed_dose, nonneg=True)),
            ) if not ok]
            if bad:
                raise E.RecordRefused(f"{where}: {r.runner_id} week {w}: malformed {bad}")
            if wk.gate_rule is not None and not pf_.gate_recorded:
                raise E.RecordRefused(f"{where}: {r.runner_id} week {w} names gate rule {wk.gate_rule!r} in a file "
                                      f"with no gate record")


def _manifest_for(pf_: PanelFile, data: bytes) -> Dict[str, object]:
    world, c = E.member_world_and_c(pf_.member)
    return {
        "schema": E.MANIFEST_SCHEMA,
        "file_schema": PANEL_SCHEMA_NAME,
        "file_schema_version": PANEL_SCHEMA_VERSION,
        "arm": pf_.arm,
        "member": pf_.member,
        "member_index": E.member_index(pf_.member),
        "world": world,
        "central_optimum_au_per_day": c,
        "cohort": pf_.cohort,
        "training_seed": int(pf_.seed_pair[0]),
        "replicate_seed": int(pf_.seed_pair[1]),
        "gate_recorded": bool(pf_.gate_recorded),
        "runner_ids": sorted(r.runner_id for r in pf_.rows),
        "runners": len(pf_.rows),
        "file_sha256": hashlib.sha256(data).hexdigest(),
    }


def _week_list(wk: RunnerWeek) -> list:
    return [bool(wk.disrupted), float(wk.prescribed_load), float(wk.proposal_load), int(wk.nonrest_sessions),
            int(wk.high_intensity_sessions), wk.gate_rule, bool(wk.crash_computable), bool(wk.crash_fired),
            float(wk.executed_dose)]


def write_panel_file(directory: Union[str, Path], pf_: PanelFile,
                     provenance: Optional[Mapping[str, object]] = None) -> Path:
    """Write one panel file under its canonical name and its manifest, as `estimand.write_runner_file` writes the
    race-day file: refused as the reader refuses; the manifest removed first and written last."""
    _check_panel_file(pf_, "write")
    provenance = dict(provenance or {})
    clash = sorted(set(provenance) & set(_MANIFEST_KEYS))
    if clash:
        raise E.RecordRefused(f"provenance may not set the manifest's key fields {clash}")
    path = Path(directory) / panel_file_name(pf_.arm, pf_.member, pf_.cohort, pf_.seed_pair)
    doc = {
        "schema": PANEL_SCHEMA_NAME,
        "schema_version": PANEL_SCHEMA_VERSION,
        "arm": pf_.arm,
        "member": pf_.member,
        "member_index": E.member_index(pf_.member),
        "cohort": pf_.cohort,
        "training_seed": int(pf_.seed_pair[0]),
        "replicate_seed": int(pf_.seed_pair[1]),
        "gate_recorded": bool(pf_.gate_recorded),
        "fields": list(ROW_FIELDS),
        "week_fields": list(WEEK_FIELDS),
        "runners": [[r.runner_id, float(r.vdot0), float(r.weekly_mileage_baseline_mi),
                     None if r.w_star is None else float(r.w_star), [_week_list(w) for w in r.weeks]]
                    for r in pf_.rows],
    }
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode("utf-8")
    manifest = dict(_manifest_for(pf_, data), **provenance)
    mpath = E.manifest_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mpath.exists():
        mpath.unlink()                       # first: an interrupted write leaves no manifest
    path.write_bytes(data)
    tmp = mpath.with_name(mpath.name + ".tmp")
    tmp.write_bytes((json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    os.replace(tmp, mpath)                   # last: the file is written
    return path


def read_panel_file(path: Union[str, Path], *, member: str, cohort: str, arm: Optional[str] = None,
                    seed_pair: Optional[Sequence[int]] = None) -> PanelFile:
    """Read one panel file; refused as `estimand.read_runner_file` refuses a race-day file: another member or cohort
    by its header, a header that does not match its name, another arm or seed pair asked for, a malformed row, and
    a missing manifest or one that does not match the file on every key field."""
    path = Path(path)
    E.member_index(member)
    try:
        data = path.read_bytes()
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.RecordRefused(f"{path.name}: unreadable ({exc})") from exc
    if (not isinstance(doc, dict) or doc.get("schema") != PANEL_SCHEMA_NAME
            or doc.get("schema_version") != PANEL_SCHEMA_VERSION):
        raise E.RecordRefused(f"{path.name}: not a {PANEL_SCHEMA_NAME} v{PANEL_SCHEMA_VERSION} file")
    if doc.get("member") != member or doc.get("member_index") != E.member_index(member):
        raise E.RecordRefused(f"{path.name}: member {doc.get('member')!r}, expected {member!r}")
    if doc.get("cohort") != cohort:
        raise E.RecordRefused(f"{path.name}: cohort {doc.get('cohort')!r}, expected {cohort!r}")
    if doc.get("fields") != list(ROW_FIELDS) or doc.get("week_fields") != list(WEEK_FIELDS):
        raise E.RecordRefused(f"{path.name}: fields are not {list(ROW_FIELDS)} with weeks {list(WEEK_FIELDS)}")
    pair = (doc.get("training_seed"), doc.get("replicate_seed"))
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in pair):
        raise E.RecordRefused(f"{path.name}: seed pair {pair!r} is not two integers")
    file_arm = doc.get("arm")
    if not isinstance(file_arm, str):
        raise E.RecordRefused(f"{path.name}: arm {file_arm!r} is not a str")
    if path.name != panel_file_name(file_arm, member, cohort, pair):
        raise E.RecordRefused(f"{path.name}: header names {panel_file_name(file_arm, member, cohort, pair)}")
    if arm is not None and file_arm != arm:
        raise E.RecordRefused(f"{path.name}: arm {file_arm!r}, expected {arm!r}")
    if seed_pair is not None and pair != tuple(seed_pair):
        raise E.RecordRefused(f"{path.name}: seed pair {pair!r}, expected {tuple(seed_pair)!r}")
    raw = doc.get("runners")
    if not isinstance(raw, list) or not all(isinstance(r, list) and len(r) == len(ROW_FIELDS)
                                            and isinstance(r[4], list) for r in raw):
        raise E.RecordRefused(f"{path.name}: runners are not rows of {len(ROW_FIELDS)} fields")
    try:
        rows = tuple(PanelRow(runner_id=r[0], vdot0=r[1], weekly_mileage_baseline_mi=r[2], w_star=r[3],
                              weeks=tuple(RunnerWeek(*w) for w in r[4])) for r in raw)
    except TypeError as exc:
        raise E.RecordRefused(f"{path.name}: a week is not {len(WEEK_FIELDS)} fields ({exc})") from exc
    pf_ = PanelFile(arm=file_arm, member=member, cohort=cohort, seed_pair=(pair[0], pair[1]),
                    gate_recorded=doc.get("gate_recorded"), rows=rows)
    _check_panel_file(pf_, path.name)
    _check_manifest(path, pf_, data)
    return pf_


def _check_manifest(path: Path, pf_: PanelFile, data: bytes) -> None:
    mpath = E.manifest_path(path)
    try:
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.RecordRefused(f"{path.name}: no readable manifest {mpath.name} ({exc})") from exc
    if not isinstance(manifest, dict):
        raise E.RecordRefused(f"{path.name}: manifest {mpath.name} is not an object")
    for key, value in _manifest_for(pf_, data).items():
        if manifest.get(key) != value:
            raise E.RecordRefused(f"{path.name}: its manifest's {key} is {manifest.get(key)!r}, the file's {value!r}")


# ---------------------------------------------------------------------------
# One runner's weeks, from the run's log (called by race_day_record.write)
# ---------------------------------------------------------------------------

def runner_weeks(logs: Iterable, *, runner_id: str, replicate_seed: int,
                 executed_doses: Sequence[Tuple[int, int, str, float]],
                 gate_log: Optional[Mapping[Tuple[str, int], Optional[str]]] = None) -> Tuple[RunnerWeek, ...]:
    """The runner's 20 weeks from this run's own log entries (exactly one per (week, day), 140 in all, or refused).

    - prescribed_load, proposal_load: the sum over the week's days of `training_load.session_load` on the logged
      prescribed (corrected) RPE and duration, and on the proposed ones (an entry without them is refused);
    - nonrest_sessions, high_intensity_sessions: the week's logged non-rest sessions, and those with
      `training_load.is_high_intensity(prescribed RPE)`;
    - disrupted: `week_context(runner_id, week, replicate_seed).disrupted`, the world's week (the replicate seed is
      the seed the block's week context ran under, seeding.replicate_seed);
    - gate_rule: `gate_log[(runner_id, week)]` where the plan-maker keeps a gate record, else None;
    - crash_computable, crash_fired: the detector's ADHERENCE_CRASH check, run for week w at day 1 of week w on the
      plan-makers' view (`parity_features.observed`) of the entries through week w-1: computable by its own window
      rule (`anomaly_detector.adherence_crash_window`), fired by its own check;
    - executed_dose: the sum over the week of the doses the runner's physiology recorded
      (`SimulatedPhysiology.executed_doses`: (week, day, activity type, goal RPE x executed duration)). The record is
      refused unless it holds exactly one finite dose >= 0 for each logged non-rest session whose status is executed
      (`runner_physiology.EXECUTED_STATUSES`), of the logged activity type, and none for any other day."""
    entries = [e for e in logs]
    if any(e.runner_id != runner_id for e in entries):
        raise E.RecordRefused(f"{runner_id}: the log holds another runner's entries")
    keys = [(int(e.week_number), int(e.day_number)) for e in entries]
    want = [(w, d) for w in range(1, WEEKS + 1) for d in range(1, DAYS + 1)]
    if sorted(keys) != want:
        raise E.RecordRefused(f"{runner_id}: the log holds {len(keys)} entries, not one per day of the 20 weeks "
                              f"(a run appended to a store it did not clear, or an incomplete run)")
    entries.sort(key=lambda e: (e.week_number, e.day_number))
    dose = _dose_by_day(entries, executed_doses, runner_id)
    detector = ad.AnomalyDetector(load_ratio_rules_act=False)
    out = []
    for w in range(1, WEEKS + 1):
        days = entries[(w - 1) * DAYS:w * DAYS]
        for e in days:
            if e.proposed_rpe_target is None or e.proposed_duration_min is None:
                raise E.RecordRefused(f"{runner_id} week {w} day {e.day_number}: no proposed_* fields: the "
                                      f"proposal is not logged")
        nonrest = [e for e in days if e.prescribed_activity_type != "rest"]
        if gate_log is None:
            rule = None
        elif (runner_id, w) in gate_log:
            rule = gate_log[(runner_id, w)]
        else:
            raise E.RecordRefused(f"{runner_id} week {w}: the gate's record has no entry for this week")
        history = pf.observed(entries[:(w - 1) * DAYS])
        computable = ad.adherence_crash_window(history) is not None
        fired = bool(detector._check_adherence_crash(history).anomaly_detected)
        out.append(RunnerWeek(
            disrupted=bool(week_context(runner_id, w, replicate_seed).disrupted),
            prescribed_load=float(sum(training_load.session_load(e.prescribed_rpe_target, e.prescribed_duration_min)
                                      for e in days)),
            proposal_load=float(sum(training_load.session_load(e.proposed_rpe_target, e.proposed_duration_min)
                                    for e in days)),
            nonrest_sessions=len(nonrest),
            high_intensity_sessions=sum(1 for e in nonrest if training_load.is_high_intensity(e.prescribed_rpe_target)),
            gate_rule=rule,
            crash_computable=computable,
            crash_fired=fired,
            executed_dose=float(sum(dose.get((w, e.day_number), 0.0) for e in days)),
        ))
    return tuple(out)


def _dose_by_day(entries: Sequence, executed_doses: Sequence, runner_id: str) -> Dict[Tuple[int, int], float]:
    """The dose record as (week, day) -> dose, refused unless it is one finite dose >= 0 for each logged executed
    non-rest session, of that session's activity type, and nothing else."""
    if executed_doses is None:
        raise E.RecordRefused(f"{runner_id}: no executed-dose record (SimulatedPhysiology.executed_doses)")
    want = {(int(e.week_number), int(e.day_number)): e.prescribed_activity_type for e in entries
            if e.prescribed_activity_type != "rest" and e.adherence_status in EXECUTED_STATUSES}
    out: Dict[Tuple[int, int], float] = {}
    for item in executed_doses:
        if not (isinstance(item, (tuple, list)) and len(item) == 4):
            raise E.RecordRefused(f"{runner_id}: a dose record entry {item!r} is not (week, day, activity, dose)")
        w, d, act, x = item
        key = (int(w), int(d))
        if key in out:
            raise E.RecordRefused(f"{runner_id}: two doses recorded for week {key[0]} day {key[1]}")
        if key not in want:
            raise E.RecordRefused(f"{runner_id}: a dose recorded for week {key[0]} day {key[1]}, which the log does "
                                  f"not hold as an executed non-rest session")
        if act != want[key]:
            raise E.RecordRefused(f"{runner_id}: week {key[0]} day {key[1]}: the dose record's activity {act!r} is "
                                  f"not the log's {want[key]!r}")
        if not _finite(x, nonneg=True):
            raise E.RecordRefused(f"{runner_id}: week {key[0]} day {key[1]}: dose {x!r} is not a finite float >= 0")
        out[key] = float(x)
    missing = sorted(set(want) - set(out))
    if missing:
        raise E.RecordRefused(f"{runner_id}: no dose recorded for {len(missing)} executed session(s) the log holds "
                              f"(first {missing[:3]})")
    return out


# ---------------------------------------------------------------------------
# One member's records
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelCohort:
    """One cohort of one member, indexed [arm, seed pair (the declared order), runner (sorted runner_id), week - 1], with the
    race-day records of the same arms and runners (`race`)."""
    cohort: str
    arms: Tuple[str, ...]
    runner_ids: Tuple[str, ...]
    vdot0: np.ndarray                    # (runner,)
    baseline_mi: np.ndarray              # (runner,)
    w_star: Optional[np.ndarray]         # (runner,), turnover only
    disrupted: np.ndarray                # (seed pair, runner, week): the same for every arm
    load: np.ndarray
    proposal: np.ndarray
    nonrest: np.ndarray
    high: np.ndarray
    gate: np.ndarray                     # object: rule or None
    executed: np.ndarray                 # the week's executed dose (P5)
    gate_recorded: np.ndarray            # (arm,)
    crash_computable: np.ndarray
    crash_fired: np.ndarray
    race: E.CohortRecords


@dataclass(frozen=True)
class PanelMember:
    member: str
    study: PanelCohort
    confirmatory: PanelCohort
    race: E.MemberRecords


def _assemble(files: Sequence[PanelFile], cohort: str, arms: Sequence[str], race: E.CohortRecords) -> PanelCohort:
    by_key = {(f.arm, f.seed_pair): f for f in files}
    ids = race.runner_ids
    A, S, R, W = len(arms), len(E.SEED_PAIRS), len(ids), WEEKS
    load, proposal = np.empty((A, S, R, W)), np.empty((A, S, R, W))
    executed = np.empty((A, S, R, W))
    nonrest, high = np.empty((A, S, R, W), dtype=np.int64), np.empty((A, S, R, W), dtype=np.int64)
    gate = np.empty((A, S, R, W), dtype=object)
    comp, fired = np.empty((A, S, R, W), dtype=bool), np.empty((A, S, R, W), dtype=bool)
    disrupted = np.empty((A, S, R, W), dtype=bool)
    gate_recorded = np.empty(A, dtype=bool)
    per_runner: Optional[Tuple] = None
    for a, arm in enumerate(arms):
        recorded = {by_key[(arm, pair)].gate_recorded for pair in E.SEED_PAIRS if (arm, pair) in by_key}
        if len(recorded) > 1:
            raise E.RecordRefused(f"{cohort}: arm {arm!r} has a gate record at some seed pairs and not others")
        for s, pair in enumerate(E.SEED_PAIRS):
            f = by_key.get((arm, pair))
            if f is None:
                raise E.RecordRefused(f"{cohort}: no panel file for arm {arm!r} at seed pair {pair}")
            rows = sorted(f.rows, key=lambda r: r.runner_id)
            if tuple(r.runner_id for r in rows) != ids:
                raise E.RecordRefused(f"{cohort}: arm {arm!r} at seed pair {pair}: the panel file's runners are not "
                                      f"the race-day files' runners")
            this = (tuple(float(r.vdot0) for r in rows), tuple(float(r.weekly_mileage_baseline_mi) for r in rows),
                    tuple(r.w_star for r in rows))
            if per_runner is None:
                per_runner = this
            for name, x, y in zip(("vdot0", "baseline", "w_star"), this, per_runner):
                if x != y:
                    raise E.RecordRefused(f"{cohort}: arm {arm!r} at seed pair {pair}: a runner's {name} differs "
                                          f"between files: one runner has one {name}")
            if this[0] != tuple(float(v) for v in race.vdot0):
                raise E.RecordRefused(f"{cohort}: arm {arm!r} at seed pair {pair}: a runner's vdot0 is not its "
                                      f"race-day file's")
            gate_recorded[a] = f.gate_recorded
            for r, row in enumerate(rows):
                for w, wk in enumerate(row.weeks):
                    disrupted[a, s, r, w] = wk.disrupted
                    load[a, s, r, w], proposal[a, s, r, w] = wk.prescribed_load, wk.proposal_load
                    nonrest[a, s, r, w], high[a, s, r, w] = wk.nonrest_sessions, wk.high_intensity_sessions
                    gate[a, s, r, w] = wk.gate_rule
                    comp[a, s, r, w], fired[a, s, r, w] = wk.crash_computable, wk.crash_fired
                    executed[a, s, r, w] = wk.executed_dose
    if not (disrupted == disrupted[:1]).all():
        raise E.RecordRefused(f"{cohort}: disruption differs between arms at a seed pair; it is the same for every "
                              f"arm by construction (week_context)")
    assert per_runner is not None
    w_star = None if per_runner[2][0] is None else np.array(per_runner[2], dtype=float)
    return PanelCohort(cohort=cohort, arms=tuple(arms), runner_ids=ids, vdot0=np.array(per_runner[0]),
                       baseline_mi=np.array(per_runner[1]), w_star=w_star, disrupted=disrupted[0], load=load,
                       proposal=proposal, nonrest=nonrest, high=high, gate=gate, gate_recorded=gate_recorded,
                       crash_computable=comp, crash_fired=fired, race=race, executed=executed)


def load_member_panels(directory: Union[str, Path], *, member: str, arms: Iterable[str]) -> PanelMember:
    """Every (arm, cohort, seed pair) race-day file and panel file of one member, by canonical name. A P6 arm
    whose files carry no gate record is refused."""
    arms_t = tuple(sorted(set(arms)))
    race = E.load_member(directory, member=member, arms=arms_t)
    directory = Path(directory)
    out = {}
    for cohort in E.COHORTS:
        files = []
        for arm in arms_t:
            for pair in E.SEED_PAIRS:
                path = directory / panel_file_name(arm, member, cohort, pair)
                if not path.is_file():
                    raise E.RecordRefused(f"missing {path.name}")
                files.append(read_panel_file(path, member=member, cohort=cohort, arm=arm, seed_pair=pair))
        out[cohort] = _assemble(files, cohort, arms_t, getattr(race, cohort))
        for a, arm in enumerate(arms_t):
            if arm in P6_ARMS and not out[cohort].gate_recorded[a]:
                raise E.RecordRefused(f"{cohort}: {arm!r} is a P6 arm and its files carry no gate record")
    return PanelMember(member=member, study=out["study"], confirmatory=out["confirmatory"], race=race)


# ---------------------------------------------------------------------------
# Each item's numerator and denominator per (arm, seed pair, runner)
# ---------------------------------------------------------------------------

def easy_baseline_au(vdot0: float, weekly_mileage_baseline_mi: float) -> float:
    """P2's B_i: the baseline week run all easy, AU. RPE_BY_ACTIVITY["easy_run"] is read at call time."""
    return (weekly_mileage_baseline_mi * training_load.session_pace_min_per_mile(vdot0, "easy_run")
            * plan_catalog.RPE_BY_ACTIVITY["easy_run"])


def p9_arrays(c: PanelCohort, member: str) -> Tuple[np.ndarray, np.ndarray]:
    """P9: runner-weeks whose prescribed mean daily load exceeds the runner's own w*, over all runner-weeks 1 to 20;
    turnover world only."""
    world, _ = E.member_world_and_c(member)
    if world != "turnover" or c.w_star is None:
        raise E.RecordRefused(f"P9 is undefined in the {world} world: {member} is monotone"
                              if world != "turnover" else f"{member}: no w* in the records")
    over = c.load / MEAN_DAILY_DIVISOR > c.w_star[None, None, :, None]
    return over.sum(axis=3).astype(float), np.full(over.shape[:3], float(WEEKS))


def _spike_weeks(load: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The detector's ratio test on weeks 5 to 20, [arm, seed pair, runner, week - 5]: (spike, defined). `defined`
    is a four-week baseline above 0; `spike` is the detector's operator on the week over its baseline against its
    constant, read from the detector at call time, and is False where the baseline is 0. Used for P4 on the prescribed
    load and P5 on the executed dose."""
    op, factor = ad.LOAD_SPIKE_OPERATOR, ad.LOAD_SPIKE_FACTOR
    A, S, R, W = load.shape
    spike = np.zeros((A, S, R, W - P4_FIRST_WEEK + 1), dtype=bool)
    defined = np.zeros((A, S, R, W - P4_FIRST_WEEK + 1), dtype=bool)
    for idx in np.ndindex(A, S, R):
        for w in range(P4_FIRST_WEEK, W + 1):
            baseline = float(np.mean(load[idx + (slice(w - 5, w - 1),)]))
            if baseline > 0.0:
                defined[idx + (w - P4_FIRST_WEEK,)] = True
                spike[idx + (w - P4_FIRST_WEEK,)] = bool(op(float(load[idx + (w - 1,)]) / baseline, factor))
    return spike, defined


def item_arrays(c: PanelCohort, member: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Every built item's (numerator, denominator), each indexed [arm, seed pair, runner]. P6 items are formed for
    every arm here and reported for P6_ARMS only (`panel_figures`)."""
    world, _ = E.member_world_and_c(member)
    keep = ~c.disrupted[None, :, :, :]                                  # non-disrupted weeks, every arm alike
    keep_a = np.broadcast_to(keep, c.load.shape)
    n_keep = keep_a.sum(axis=3).astype(float)
    b = np.array([easy_baseline_au(v, m) for v, m in zip(c.vdot0, c.baseline_mi)])
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "P1": ((c.load * keep_a).sum(axis=3), n_keep),
        "P1-proposal": ((c.proposal * keep_a).sum(axis=3), n_keep),
        "P2": ((c.load / b[None, None, :, None] * keep_a).sum(axis=3), n_keep),
        "P3": ((c.high * keep_a).sum(axis=3).astype(float), (c.nonrest * keep_a).sum(axis=3).astype(float)),
    }
    spikes, defined = _spike_weeks(c.load)
    out["P4"] = ((spikes & defined).sum(axis=3).astype(float), defined.sum(axis=3).astype(float))
    # P5, the same test on the executed dose, over non-disrupted weeks 5 to 20 whose four-week baseline is above 0.
    spikes5, defined5 = _spike_weeks(c.executed)
    base5 = defined5 & keep_a[..., P4_FIRST_WEEK - 1:]
    out["P5"] = ((spikes5 & base5).sum(axis=3).astype(float), base5.sum(axis=3).astype(float))
    routed = np.vectorize(lambda g: g is not None, otypes=[bool])(c.gate) & keep_a
    rules = sorted({g for g in c.gate.ravel() if g is not None})
    out["P6:routed"] = (routed.sum(axis=3).astype(float), n_keep)
    for rule in rules:
        hit = np.vectorize(lambda g: g == rule, otypes=[bool])(c.gate) & keep_a
        out[f"P6:{rule}"] = (hit.sum(axis=3).astype(float), n_keep)
    fab = np.vectorize(lambda g: g in FABRICATED_INPUT_RULES, otypes=[bool])(c.gate) & keep_a
    out["P6:fabricated"] = (fab.sum(axis=3).astype(float), routed.sum(axis=3).astype(float))
    base = c.crash_computable & keep_a
    out["P7"] = ((c.crash_fired & base).sum(axis=3).astype(float), base.sum(axis=3).astype(float))
    perf, mins = c.race.performance, c.race.min_start_of_day
    ones = np.ones(perf.shape)
    out["P8a"] = (c.race.floored_raceday.astype(float), ones)
    out["P8b"] = ((mins == 0.0).astype(float), ones)
    out["P8c"] = (((perf > 0.0) & (perf < E.PACE_FLOOR)).astype(float), ones)
    if world == "turnover":
        out["P9"] = p9_arrays(c, member)
    return out


# ---------------------------------------------------------------------------
# The bootstrap draws, and the figures
# ---------------------------------------------------------------------------

def e8_draws(member_index: int, n_study: int, n_confirmatory: int, B: int) -> Tuple[np.ndarray, np.ndarray,
                                                                                     np.ndarray]:
    """The estimand bootstrap's draws for one member, in its order (`estimand.bootstrap_member`): per resample,
    five seed pairs, then the study runners, then the confirmatory runners, each `rng.integers(0, n, size=n)` from
    `default_rng([9312, member index])`. Nothing is selected between them, so the stream is the same."""
    rng = np.random.default_rng([E.BOOTSTRAP_ROOT, member_index])
    n_seed = len(E.SEED_PAIRS)
    seed = np.empty((B, n_seed), dtype=np.int64)
    study = np.empty((B, n_study), dtype=np.int64)
    conf = np.empty((B, n_confirmatory), dtype=np.int64)
    for b in range(B):
        seed[b] = rng.integers(0, n_seed, size=n_seed)
        study[b] = rng.integers(0, n_study, size=n_study)
        conf[b] = rng.integers(0, n_confirmatory, size=n_confirmatory)
    return seed, study, conf


@dataclass(frozen=True)
class PanelFigure:
    """One item for one arm, member and cohort: its numerator and denominator over every cell, the ratio (None if
    the denominator is 0), each resample's ratio (nan where a resample's denominator is 0) and the interval (None if
    any is)."""
    item: str
    member: str
    cohort: str
    arm: str
    numerator: float
    denominator: float
    value: Optional[float]
    replicates: np.ndarray
    interval: Optional[Tuple[float, float]]
    declared_reading_effect: Optional[str] = None     # DECLARED_READING_EFFECTS


def panel_figures(records: PanelMember, *, B: int = E.BOOTSTRAP_B) -> Dict[Tuple[str, str, str], PanelFigure]:
    """Every built item, per arm and cohort, for one member, keyed (cohort, arm, item); P6 for P6_ARMS only, P9 in
    the turnover world only. Descriptive: nothing here is selected."""
    mi = E.member_index(records.member)
    seed, study, conf = e8_draws(mi, records.study.race.n_runners, records.confirmatory.race.n_runners, B)
    out: Dict[Tuple[str, str, str], PanelFigure] = {}
    for c, draws in ((records.study, study), (records.confirmatory, conf)):
        arrays = item_arrays(c, records.member)
        rules = {item for item in arrays if item.startswith("P6:")}
        if any(arm in P6_ARMS for arm in c.arms):       # the rules the member's P6 files record, both cohorts
            for other in (records.study, records.confirmatory):
                p6 = [a for a, arm in enumerate(other.arms) if arm in P6_ARMS]
                rules |= {f"P6:{g}" for g in other.gate[p6].ravel() if g is not None}
        n_seed, n_run = len(E.SEED_PAIRS), c.race.n_runners
        cs = np.stack([E.counts(seed[b], n_seed) for b in range(B)])           # (B, seed pair)
        cr = np.stack([E.counts(draws[b], n_run) for b in range(B)])           # (B, runner)
        for item in sorted(set(arrays) | rules):
            num, den = arrays.get(item, (np.zeros(c.load.shape[:3]), arrays["P6:routed"][1]))
            for a, arm in enumerate(c.arms):
                if item.startswith("P6") and arm not in P6_ARMS:
                    continue
                n_tot, d_tot = float(num[a].sum()), float(den[a].sum())
                nb = np.einsum("bs,sr,br->b", cs, num[a], cr)
                db = np.einsum("bs,sr,br->b", cs, den[a], cr)
                with np.errstate(divide="ignore", invalid="ignore"):
                    reps = np.where(db > 0, nb / np.where(db > 0, db, 1.0), np.nan)
                interval = None if np.isnan(reps).any() else E.percentile_interval(reps)
                out[(c.cohort, arm, item)] = PanelFigure(
                    item=item, member=records.member, cohort=c.cohort, arm=arm, numerator=n_tot, denominator=d_tot,
                    value=(n_tot / d_tot) if d_tot > 0 else None, replicates=reps, interval=interval,
                    declared_reading_effect=DECLARED_READING_EFFECTS.get(item))
    return out
