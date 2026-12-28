"""
The estimand's study-run caller: the declared class lists, the estimand per member, and the six-member range.
It runs once, on the study run's frozen outputs, after the freeze.

What it reads, and nothing else
-------------------------------
- The class lists, as data: the file data/study_inputs/class_lists.json, whose bytes must hash to the pinned
  sha256 (CLASS_LISTS_SHA256). The lists are never typed here. `outside_class_lists`
  (heuristic, oracle, the two rungs) are references outside `ClassLists` and are not read; any other key the file
  adds is refused, so no list is dropped unread.
- The per-runner race-day files `estimand.load_member` reads, for every arm the lists name
  (`ClassLists.all_arms()`), both cohorts, the five seed pairs, each of the six members.

What it computes (`src.evaluation.estimand`; nothing is re-implemented here)
- per member: `estimate_member` (F and A selected on the study cohort, scored on the confirmatory cohort, Delta and
  alpha, the universal gap and split, the without-Talaria figure, each substitute's figure, the floored counts);
  `bootstrap_member` (B = 2000, each member from its own generator) and `percentile_interval` on every figure;
  `floor_sensitivity` (0.25 and 0.75, selection and interval re-run in full); `per_arm_table`;
- the headline range: the minimum and maximum of each family member's Delta (and alpha) with the member that gives
  each end, beside every member's own figure and interval. Nothing is pooled across members, and every one of the six
  is required.

The headline family
-------------------
`run` reads the frozen acceptance result (`acceptance_frozen.FROZEN_ACCEPTANCE_RESULT`, checked by
`acceptance_frozen.check_frozen_acceptance_result`) after the code marker, and refuses if it is absent or names
another marker. On PASS at C the headline range is across that C's two members (both worlds), and the other four (the
other two Cs) are computed and reported as a sensitivity table, not the headline; on FAIL the range is across the six.
Every member is still loaded and checked, and each keeps its own bootstrap generator.

The XGBoost prediction
----------------------
Per member, D_X = P-bar of `xgb` minus P-bar of `TFN` on the confirmatory cohort (`estimate_member`'s confirmatory
means; s/mi), the pair fixed (no re-selection; not `xgb-fixed`, not an ablation). D_X above 0 means TFN is faster.
Its interval is the percentile interval of the paired difference in the member's own resamples
(`bootstrap_member`'s per-arm confirmatory P-bar: the drawn seed pairs and confirmatory runners, the same for both
arms), not a combination of the two arms' own intervals. Outcome: confirmed when the whole interval is below 0
(favors `xgb`), wrong when the whole interval is above 0 (favors TFN), undecided otherwise (an end exactly at 0 is
undecided). The count of members in each outcome is across all six members, whatever the headline family.
Descriptive: not the estimand, and nothing in Delta, alpha, the range or selection reads it. `run` refuses a table
in which any member has no D_X (lists that do not name both arms), after the read, so that every refusal the
entry made before keeps its order.

Its guards (the frozen measurement's, `src.evaluation.acceptance_frozen`, applied to this read)
- the code marker (`acceptance.check_code_marker`): refused before it exists, or if any file it names is not the
  file on disk. `run` also refuses a marker that does not name `src/evaluation/estimand.py` and
  `src/evaluation/headline.py` (MARKER_MUST_NAME);
- the registered cohorts only: every study runner in the study cohort's registered indices (0 to 2999), every
  confirmatory runner in the confirmatory cohort's declared indices (2,000,000 to 2,002,999), and each cohort at its
  declared size (2,952 and 3,000; `estimand.FILED_COHORT_SIZES`, no override). A stand-in, practice or calibration
  runner is refused;
- the study cohort: every member's study runner ids must equal the simulation side of
  `training_split.build_training_split` on the registered profiles (`acceptance.registered_cohort_profiles`), called,
  not copied: a training-split runner is refused;
- only finished outputs of the orchestrator are read (the study run ledger);
- the read changes nothing: the race-day directory's listing (every file's path and sha256) is taken before and after
  and must not move; the table is written to --out, created exclusively (an existing table is refused) and never under
  the data directory. It writes nothing else.

usage: python -X utf8 -B -m src.evaluation.headline --race-day-dir data/race_day --out <table.json>
       [--data-dir data]
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.data_gen import profile_generator as pg
from src.evaluation import acceptance as A
from src.evaluation import acceptance_frozen as AF
from src.evaluation import estimand as E

REPO_ROOT = Path(__file__).resolve().parents[2]
CLASS_LISTS_FILE = REPO_ROOT / "data" / "study_inputs" / "class_lists.json"
# The declared lists' sha256. A pin, not a copy: the lists are read from the file and refused unless their bytes
# hash to it.
CLASS_LISTS_SHA256 = "27f6cf836e491c86acdbe717dbd106407615374c7f20798b647f389d38e51f33"
CLASS_LISTS_SCHEMA = "talaria-class-lists"
LIST_KEYS: Tuple[str, ...] = ("fixed", "adaptive", "excluded", "universal", "talaria", "substitutes")
NOT_READ_KEYS: Tuple[str, ...] = ("schema", "status", "notes", "outside_class_lists")

# The registered cohorts' runner indices: the study cohort's registered range (acceptance.REGISTERED_*, the
# acceptance holdout is the same cohort) and the confirmatory cohort's range (profile_generator.in_confirmatory_range).
STUDY_RANGE: Tuple[int, int] = (A.REGISTERED_FIRST_INDEX, A.REGISTERED_FIRST_INDEX + A.REGISTERED_SIZE - 1)
CONFIRMATORY_RANGE: Tuple[int, int] = (pg.CONFIRMATORY_FIRST_INDEX,
                                       pg.CONFIRMATORY_FIRST_INDEX + pg.CONFIRMATORY_SIZE - 1)
TABLE_SCHEMA = "talaria-headline-table"
TABLE_SCHEMA_VERSION = 3

# The XGBoost prediction's pair, as the class lists label the arms, and its three outcomes.
XGB_PREDICTION_ARMS: Tuple[str, str] = ("xgb", "TFN")       # D_X = P-bar(xgb) - P-bar(TFN); above 0, TFN is faster
XGB_PREDICTION_OUTCOMES: Tuple[str, ...] = ("confirmed", "wrong", "undecided")

# The frozen acceptance result, written by the frozen measurement after the freeze; the code the marker must name.
FROZEN_ACCEPTANCE_RESULT = Path(AF.FROZEN_ACCEPTANCE_RESULT)
MARKER_MUST_NAME: Tuple[str, ...] = ("src/evaluation/estimand.py", "src/evaluation/headline.py")
FAMILY_RANGE_NOTE = ("If the frozen generator passes at a selectable C, the family is that C in both worlds (2 members); "
                "otherwise six.")


class HeadlineRefused(ValueError):
    """The caller refuses: the lists are not the filed ones, the generator is not frozen, a cohort is not the
    registered one, a member is missing, or the read would change or overwrite something."""


# ---------------------------------------------------------------------------
# Only the orchestrator's finished outputs are read
# ---------------------------------------------------------------------------

# study_orchestrator.LEDGER_PATH, run from the repository root. The orchestrator records each output's path relative
# to the directory holding data/, LEDGER_ROOT_DEPTH levels above the ledger's own directory. Its reader is not
# imported: the orchestrator is not frozen code, and descriptive refuses a process holding unfrozen code.
STUDY_RUN_LEDGER = REPO_ROOT / "data" / "study_run" / "ledger.jsonl"
LEDGER_ROOT_DEPTH = 2
LEDGER_STATE_EVENTS = ("finished", "damaged", "cleaned", "failed", "mismatch")   # study_orchestrator.STATE_EVENTS


def ledger_outputs(ledger: Union[str, Path]) -> Dict[str, list]:
    """Every output, path to [size, sha256], of a unit whose last state line in the study run ledger is "finished"; the
    ledger's lines read as study_orchestrator.read_ledger reads them (a line failing its check is not counted)."""
    path = Path(ledger)
    if not path.is_file():
        raise HeadlineRefused(f"no study run ledger at {path}: race-day outputs are read only as the orchestrator's "
                              f"finished units")
    states: Dict[str, dict] = {}
    for raw in path.read_bytes().split(b"\n"):
        if not raw.strip(b"\0 \r\t"):
            continue
        try:
            entry = json.loads(raw.decode("utf-8"))
            check = entry.pop("check")
        except (ValueError, KeyError, AttributeError, TypeError, UnicodeDecodeError):
            continue
        line = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if check != hashlib.sha256(line).hexdigest():
            continue
        if entry.get("event") in LEDGER_STATE_EVENTS and "unit" in entry:
            states[entry["unit"]] = entry
    outputs: Dict[str, list] = {}
    for entry in states.values():
        if entry["event"] == "finished" and isinstance(entry.get("outputs"), dict):
            outputs.update(entry["outputs"])
    return outputs


def check_ledgered(race_day_dir: Union[str, Path], ledger: Optional[Union[str, Path]] = None) -> int:
    """Refuse unless every file under `race_day_dir` is an output of a unit the study run ledger (STUDY_RUN_LEDGER
    unless a test passes a stand-in) records as finished, at the size and sha256 it recorded; returns how many
    files."""
    path = Path(STUDY_RUN_LEDGER if ledger is None else ledger)
    recorded = ledger_outputs(path)
    root = path.resolve().parents[LEDGER_ROOT_DEPTH]
    unledgered: list = []
    differ: list = []
    count = 0
    for base, dirs, names in os.walk(race_day_dir):
        dirs.sort()
        for name in sorted(names):
            p = Path(base, name).resolve()
            count += 1
            try:
                key = p.relative_to(root).as_posix()
            except ValueError:
                key = str(p)
            if key not in recorded:
                unledgered.append(key)
                continue
            data = p.read_bytes()
            if [len(data), hashlib.sha256(data).hexdigest()] != list(recorded[key]):
                differ.append(key)
    if unledgered:
        raise HeadlineRefused(f"{len(unledgered)} race-day files are not ledgered as a finished unit's output, "
                              f"first {unledgered[:3]}")
    if differ:
        raise HeadlineRefused(f"{len(differ)} race-day files differ from the bytes the ledger recorded, "
                              f"first {differ[:3]}")
    return count


# ---------------------------------------------------------------------------
# The declared class lists
# ---------------------------------------------------------------------------

def class_lists_bytes(lists_file: Union[str, Path] = CLASS_LISTS_FILE, sha256: str = CLASS_LISTS_SHA256) -> bytes:
    """The class-list file's bytes, refused unless they hash to `sha256`."""
    raw = Path(lists_file).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise HeadlineRefused(f"the class lists hash to {got}, not the filed {sha256}: not the filed lists")
    return raw


def class_lists_from_file(lists_file: Union[str, Path] = CLASS_LISTS_FILE,
                            sha256: str = CLASS_LISTS_SHA256) -> Tuple[E.ClassLists, Dict[str, Any]]:
    """`estimand.ClassLists` built from the declared lists (data, never code), and the parsed record."""
    doc = json.loads(class_lists_bytes(lists_file, sha256).decode("utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != CLASS_LISTS_SCHEMA:
        raise HeadlineRefused(f"the class lists are not a {CLASS_LISTS_SCHEMA!r} record")
    unknown = sorted(set(doc) - set(LIST_KEYS) - set(NOT_READ_KEYS))
    if unknown:
        raise HeadlineRefused(f"the class-list record carries keys this caller does not read: {unknown}")
    missing = [k for k in ("fixed", "adaptive") if k not in doc]
    if missing:
        raise HeadlineRefused(f"the class-list record has no {missing}")
    for k in LIST_KEYS:
        v = doc.get(k, [])
        if not isinstance(v, list):
            raise HeadlineRefused(f"the class lists' {k!r} is not a list")
    subs = []
    for pair in doc.get("substitutes", []):
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            raise HeadlineRefused(f"the class lists' substitute {pair!r} is not a pair of labels")
        subs.append((pair[0], pair[1]))
    try:
        classes = E.ClassLists(fixed=tuple(doc["fixed"]), adaptive=tuple(doc["adaptive"]),
                               excluded=tuple(doc.get("excluded", [])), universal=tuple(doc.get("universal", [])),
                               talaria=tuple(doc.get("talaria", [])), substitutes=tuple(subs))
    except E.RecordRefused as exc:
        raise HeadlineRefused(f"the filed lists are refused by ClassLists: {exc}") from None
    return classes, doc


# ---------------------------------------------------------------------------
# The registered cohorts
# ---------------------------------------------------------------------------

def check_registered_cohorts(records: E.MemberRecords, *, require_filed_sizes: bool = True) -> None:
    """Refuse any runner outside its cohort's registered indices, and (by default) a cohort not at its filed size."""
    for c, (lo, hi) in ((records.study, STUDY_RANGE), (records.confirmatory, CONFIRMATORY_RANGE)):
        bad = []
        for rid in c.runner_ids:
            k = pg.runner_index(rid)
            if k is None or not lo <= k <= hi:
                bad.append(rid)
        if bad:
            raise HeadlineRefused(f"{records.member}, {c.cohort}: {len(bad)} runner(s) outside the registered "
                                  f"indices {lo} to {hi} (first: {bad[:3]}); not the registered cohort")
        if require_filed_sizes and c.n_runners != E.FILED_COHORT_SIZES[c.cohort]:
            raise HeadlineRefused(f"{records.member}, {c.cohort}: {c.n_runners} runners, filed "
                                  f"{E.FILED_COHORT_SIZES[c.cohort]}")


def registered_study_ids() -> Tuple[str, ...]:
    """The study cohort's runner ids, the simulation side of `build_training_split` on the registered profiles
    (built as `acceptance.registered_cohort_profiles` builds them and checked by
    `acceptance.check_registered_cohort`). The split is called, not copied: its seed is re-derived at the freeze."""
    from src.simulation import training_split as TS
    profiles = A.registered_cohort_profiles()
    A.check_registered_cohort(profiles)
    _, simulation = TS.build_training_split(profiles)
    return tuple(p.runner_id for p in simulation)


def check_study_split(records: E.MemberRecords, study_ids: Sequence[str]) -> None:
    """Refuse unless the member's study runner ids are exactly `study_ids` (the evaluation side of the training
    split), each once: a training-split runner in their place is refused."""
    want = set(study_ids)
    if len(want) != len(study_ids):
        raise HeadlineRefused("the study ids given hold a runner twice")
    got = list(records.study.runner_ids)
    extra = sorted(set(got) - want)
    missing = sorted(want - set(got))
    if extra or missing or len(set(got)) != len(got):
        raise HeadlineRefused(f"{records.member}, study: not the simulation side of the training split "
                              f"({len(extra)} runner(s) outside it, a training or other runner: {extra[:3]}; "
                              f"{len(missing)} evaluation runner(s) absent: {missing[:3]})")


# ---------------------------------------------------------------------------
# The frozen acceptance result, and the family it selects
# ---------------------------------------------------------------------------

def read_frozen_acceptance_result(path: Union[str, Path], marker_sha: str) -> Tuple[Dict[str, Any], str]:
    """The frozen acceptance result record and its sha256; refused if absent, not in the frozen measurement's form (or
    not the acceptance rule on its own limb tables), or naming another code marker than `marker_sha`."""
    p = Path(path)
    if not p.is_file():
        raise HeadlineRefused(f"no acceptance result at {p}: the frozen measurement has not run (it runs after the freeze)")
    raw = p.read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HeadlineRefused(f"the acceptance result is not a JSON record: {exc}") from None
    try:
        AF.check_frozen_acceptance_result(doc)
    except A.RemeasurementRefused as exc:
        raise HeadlineRefused(f"the acceptance result is refused: {exc}") from None
    if doc["code_marker_sha256"] != marker_sha:
        raise HeadlineRefused(f"the acceptance result names another code marker ({doc['code_marker_sha256']}) than the "
                              f"one on disk ({marker_sha})")
    return doc, hashlib.sha256(raw).hexdigest()


def headline_family(doc: Mapping[str, Any]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(the headline family, the sensitivity members), each in E.MEMBERS order: on PASS at C, that C's two members and
    the other four; on FAIL, the six and none."""
    if doc["verdict"] == "FAIL":
        return tuple(E.MEMBERS), ()
    if doc["verdict"] != "PASS":
        raise HeadlineRefused(f"the acceptance result's verdict is {doc['verdict']!r}, not PASS or FAIL")
    family = tuple(m for m in E.MEMBERS if E.member_world_and_c(m)[1] == float(doc["c"]))
    if len(family) != 2:
        raise HeadlineRefused(f"PASS at C {doc['c']!r} names {len(family)} filed members, not two")
    return family, tuple(m for m in E.MEMBERS if m not in family)


# ---------------------------------------------------------------------------
# The figures: per member, then the range
# ---------------------------------------------------------------------------

def _interval(values: Optional[np.ndarray]) -> Optional[list]:
    return None if values is None else list(E.percentile_interval(np.asarray(values, dtype=float)))


def _counts(fc: Mapping[str, E.FloorCounts]) -> Dict[str, Any]:
    return {arm: {**{k: list(v) for k, v in dataclasses.asdict(c).items()},
                  "totals": {k: c.total(k) for k in ("floored_raceday", "floored_ever", "between_zero_and_floor",
                                                       "less_race_ready")}}
            for arm, c in sorted(fc.items())}


def member_figures(records: E.MemberRecords, classes: E.ClassLists, *, B: int = E.BOOTSTRAP_B,
                   require_filed_sizes: bool = True) -> Dict[str, Any]:
    """One member's figures, each with its own interval, by the estimand module's functions."""
    est = E.estimate_member(records, classes, require_filed_sizes=require_filed_sizes)
    reps = E.bootstrap_member(records, classes, B=B, require_filed_sizes=require_filed_sizes)
    sens = E.floor_sensitivity(records, classes, B=B, require_filed_sizes=require_filed_sizes)
    table = E.per_arm_table(est, reps)
    world, c = E.member_world_and_c(records.member)
    xgb_pred = xgb_prediction_figure(est, reps)      # the XGBoost prediction, descriptive
    return {
        "member": records.member, "member_index": est.member_index, "world": world, "C": c, "floor": est.floor,
        "fixed_best": est.fixed_best, "adaptive_best": est.adaptive_best,
        "delta": est.delta, "delta_interval": _interval(reps.delta),
        "alpha": est.alpha, "alpha_interval": _interval(reps.alpha),
        "universal_best": est.universal_best,
        "universal_gap": est.universal_gap, "universal_gap_interval": _interval(reps.universal_gap),
        "universal_split": est.universal_split, "universal_split_interval": _interval(reps.universal_split),
        "without_talaria_adaptive_best": est.without_talaria_adaptive_best,
        "without_talaria_delta": est.without_talaria_delta,
        "without_talaria_delta_interval": _interval(reps.without_talaria_delta),
        "substitutions": {s: {"original": f.original, "fixed_best": f.fixed_best, "adaptive_best": f.adaptive_best,
                              "delta": f.delta, "delta_interval": _interval(reps.substitutions[s].delta),
                              "alpha": f.alpha, "alpha_interval": _interval(reps.substitutions[s].alpha),
                              "original_selected": f.original_selected}
                          for s, f in sorted(est.substitutions.items())},
        "floor_sensitivity": {str(fl): {"fixed_best": fs.estimate.fixed_best,
                                        "adaptive_best": fs.estimate.adaptive_best,
                                        "delta": fs.estimate.delta, "delta_interval": list(fs.delta_interval),
                                        "alpha": fs.estimate.alpha, "alpha_interval": list(fs.alpha_interval)}
                              for fl, fs in sorted(sens.items())},
        "floor_counts": {"study": _counts(est.floor_counts["study"]),
                         "confirmatory": _counts(est.floor_counts["confirmatory"])},
        "per_arm": {arm: {"study_mean": r.study_mean, "study_interval": list(r.study_interval),
                          "confirmatory_mean": r.confirmatory_mean,
                          "confirmatory_interval": list(r.confirmatory_interval)}
                    for arm, r in sorted(table.items())},
        "xgb_prediction": xgb_pred,
        "B": reps.B,
    }


# ---------------------------------------------------------------------------
# The XGBoost prediction's quantity, D_X, its interval and outcome; descriptive, not the estimand
# ---------------------------------------------------------------------------

def xgb_prediction_difference(xgb: Union[float, np.ndarray], tfn: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """D_X from the two arms' P-bar (a point, or one value per resample): P-bar(xgb) minus P-bar(TFN); above
    0, TFN is faster."""
    return xgb - tfn


def xgb_prediction_outcome(interval: Sequence[float]) -> str:
    """The rule on D_X's 95% interval: "confirmed" when the whole interval favors `xgb` (below 0), "wrong" when
    the whole interval favors TFN (above 0), "undecided" otherwise, an end exactly at 0 included."""
    lo, hi = float(interval[0]), float(interval[1])
    if hi < 0.0:
        return "confirmed"
    if lo > 0.0:
        return "wrong"
    return "undecided"


def xgb_prediction_figure(estimate: E.MemberEstimate, replicates: E.BootstrapReplicates,
                arms: Tuple[str, str] = XGB_PREDICTION_ARMS) -> Optional[Dict[str, Any]]:
    """One member's D_X: the point from the estimate's confirmatory P-bar (every runner and seed pair), the interval
    from the paired difference of the two arms' confirmatory P-bar in each of the member's resamples (the same draws
    for both arms), the pair fixed; and its outcome. None when the records do not hold both arms (a stand-in's lists;
    `run` refuses that on the real path)."""
    if (estimate.member, estimate.floor) != (replicates.member, replicates.floor):
        raise HeadlineRefused(f"the estimate ({estimate.member}, floor {estimate.floor}) and the resamples "
                              f"({replicates.member}, floor {replicates.floor}) are not of one member at one floor")
    x, t = arms
    if x not in replicates.arms or t not in replicates.arms:
        return None
    point = float(xgb_prediction_difference(estimate.confirmatory_means[x], estimate.confirmatory_means[t]))
    reps = xgb_prediction_difference(replicates.confirmatory_means[:, replicates.arms.index(x)],
                           replicates.confirmatory_means[:, replicates.arms.index(t)])
    interval = list(E.percentile_interval(np.asarray(reps, dtype=float)))
    return {"xgb_arm": x, "tfn_arm": t, "d_x": point, "d_x_interval": interval,
            "outcome": xgb_prediction_outcome(interval), "B": replicates.B, "descriptive": True}


def xgb_prediction_summary(members: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The XGBoost prediction's report: each of the six members' outcome and the count in each outcome, across all six
    members (not only the headline family). None when any member has no D_X; refused unless the six are given once
    each."""
    names = [m["member"] for m in members]
    if names != list(E.MEMBERS):
        raise HeadlineRefused(f"the D_X prediction is counted across the six filed members in order; given {names}")
    if any(m.get("xgb_prediction") is None for m in members):
        return None
    outcomes = {m["member"]: m["xgb_prediction"]["outcome"] for m in members}
    return {"members": outcomes,
            "counts": {o: sum(1 for v in outcomes.values() if v == o) for o in XGB_PREDICTION_OUTCOMES},
            "arms": list(XGB_PREDICTION_ARMS),
            "reading": ("D_X = P-bar(xgb) - P-bar(TFN) on the confirmatory cohort, s/mi, the "
                        "pair fixed; above 0, TFN is faster. Confirmed when the whole 95% interval is below 0, wrong "
                        "when it is above 0, undecided otherwise. Descriptive: not the estimand.")}


def _check_family(family: Sequence[str]) -> Tuple[str, ...]:
    """The family is the six members, or one C's two (both worlds), in E.MEMBERS order."""
    fam = tuple(family)
    pairs = {tuple(m for m in E.MEMBERS if E.member_world_and_c(m)[1] == c) for c in {E.member_world_and_c(n)[1]
                                                                                     for n in E.MEMBERS}}
    if fam != tuple(E.MEMBERS) and fam not in pairs:
        raise HeadlineRefused(f"the family {list(fam)} is neither the six filed members nor one C's two")
    return fam


def member_range(members: Sequence[Mapping[str, Any]], key: str, family: Sequence[str]) -> Dict[str, Any]:
    """The range of `key` across the headline family (the acceptance result's selection), each end with the member that
    gives it, and every member's own figure and interval beside it. Refused unless exactly the family's members are
    given, once each."""
    fam = _check_family(family)
    names = [m["member"] for m in members]
    if sorted(names) != sorted(fam) or len(names) != len(fam):
        raise HeadlineRefused(f"the range is across the headline family {list(fam)}; given {names}")
    vals = {m["member"]: float(m[key]) for m in members}
    lo = min(fam, key=lambda n: (vals[n], fam.index(n)))
    hi = max(fam, key=lambda n: (vals[n], -fam.index(n)))
    by = {m["member"]: m for m in members}
    return {"min": vals[lo], "min_member": lo, "max": vals[hi], "max_member": hi,
            "members": {n: {"value": vals[n], "interval": by[n][f"{key}_interval"]} for n in fam}}


def headline(directory: Union[str, Path], classes: E.ClassLists, *, family: Sequence[str],
             study_ids: Union[Sequence[str], Callable[[], Sequence[str]]], B: int = E.BOOTSTRAP_B,
             require_filed_sizes: bool = True) -> Dict[str, Any]:
    """Every one of the six members' figures; the range across the headline family, the other members as a sensitivity
    table. Each member is loaded and checked against the registered cohorts, and its study runners against the
    training split's simulation side (`study_ids`, or a callable giving them, called once after the cheaper checks),
    before any figure is computed."""
    fam = _check_family(family)
    arms = classes.all_arms()
    records = {}
    for member in E.MEMBERS:
        r = E.load_member(directory, member=member, arms=arms)
        check_registered_cohorts(r, require_filed_sizes=require_filed_sizes)
        records[member] = r
    ids = tuple(study_ids() if callable(study_ids) else study_ids)
    for member in E.MEMBERS:
        check_study_split(records[member], ids)
    figures = {m: member_figures(records[m], classes, B=B, require_filed_sizes=require_filed_sizes)
               for m in E.MEMBERS}
    members = [figures[m] for m in fam]
    others = [figures[m] for m in E.MEMBERS if m not in fam]
    return {"members": members, "family": list(fam),
            "range": {"delta": member_range(members, "delta", fam), "alpha": member_range(members, "alpha", fam)},
            "sensitivity": None if not others else {
                "members": others,
                "reading": "the other Cs' members, computed and reported as a sensitivity table, not the headline"},
            "family_range_note": ("the range across the headline family, each member with its own interval; no member selected or "
                     "weighted after reading. " + FAMILY_RANGE_NOTE),
            "xgb_prediction": xgb_prediction_summary([figures[m] for m in E.MEMBERS])}     # across all six members


# ---------------------------------------------------------------------------
# The entry: the guards, then the read, then one file
# ---------------------------------------------------------------------------

def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_marker_names_code(marker: Optional[Path], marker_sha: str) -> None:
    """Refuse unless the code marker (whose bytes must still hash to `marker_sha`, the sha256
    `check_code_marker` returned after checking every named file) names every file of MARKER_MUST_NAME."""
    path = A.CODE_MARKER if marker is None else Path(marker)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != marker_sha:
        raise HeadlineRefused("the code marker changed during the read")
    files = json.loads(raw.decode("utf-8"))["files"]
    unnamed = [f for f in MARKER_MUST_NAME if f not in files]
    if unnamed:
        raise HeadlineRefused(f"code not frozen: the code marker does not name {unnamed}")


def run(race_day_dir: Union[str, Path], *, marker: Optional[Path] = None,
        lists_file: Union[str, Path] = CLASS_LISTS_FILE, lists_sha256: str = CLASS_LISTS_SHA256,
        frozen_acceptance_result: Optional[Union[str, Path]] = None,
        study_ids: Optional[Sequence[str]] = None, B: int = E.BOOTSTRAP_B,
        ledger: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """The guarded read: the code marker first (nothing is opened before it passes), and it must name estimand.py
    and headline.py; then the frozen acceptance result, the class lists, and the six members on the registered cohorts
    at their declared sizes, the study runners the training split's simulation side; refused if the race-day
    directory's listing moved during the read. `marker`, `lists_file`, `lists_sha256`, `frozen_acceptance_result` and
    `study_ids` are the real ones unless a test passes stand-ins."""
    try:
        marker_sha = A.check_code_marker(marker)
    except A.RemeasurementRefused as exc:
        raise HeadlineRefused(f"before the freeze: {exc}") from None
    check_marker_names_code(marker, marker_sha)
    acceptance_doc, acceptance_sha = read_frozen_acceptance_result(FROZEN_ACCEPTANCE_RESULT if frozen_acceptance_result is None else frozen_acceptance_result, marker_sha)
    family, sensitivity = headline_family(acceptance_doc)
    classes, doc = class_lists_from_file(lists_file, lists_sha256)
    race_day_dir = Path(race_day_dir)
    if not race_day_dir.is_dir():
        raise HeadlineRefused(f"no race-day directory at {race_day_dir}")
    check_ledgered(race_day_dir, ledger)   # before any race-day file is read
    before = AF.data_listing(str(race_day_dir))
    table = headline(race_day_dir, classes, family=family,
                     study_ids=registered_study_ids if study_ids is None else study_ids,
                     B=B, require_filed_sizes=True)
    if AF.data_listing(str(race_day_dir)) != before:
        raise HeadlineRefused(f"the race-day directory {race_day_dir} changed during the read")
    if table.get("xgb_prediction") is None:          # the declared lists name both arms, so never reached on them
        raise HeadlineRefused(f"the XGBoost prediction's D_X was not computed for every member: the lists do not "
                              f"name both {list(XGB_PREDICTION_ARMS)}")
    here = Path(__file__).resolve()
    table.update({
        "schema": TABLE_SCHEMA, "schema_version": TABLE_SCHEMA_VERSION,
        "acceptance_result_sha256": acceptance_sha, "acceptance_verdict": acceptance_doc["verdict"], "acceptance_c": acceptance_doc["c"],
        "sensitivity_members": list(sensitivity),
        "code_marker_sha256": marker_sha, "class_lists_sha256": lists_sha256,
        "class_lists_status": doc.get("status"), "race_day_listing_sha256": before,
        "code_sha256": {"src/evaluation/headline.py": _sha(here),
                        "src/evaluation/estimand.py": _sha(here.with_name("estimand.py"))},
        "class_lists": {k: doc.get(k, []) for k in LIST_KEYS},
    })
    return table


def check_out(out: Union[str, Path], *, data_dir: Union[str, Path]) -> str:
    """Refuse an output path under the data directory, or one that exists (the headline is written once)."""
    out_p, data_p = os.path.abspath(out), os.path.abspath(data_dir)
    if os.path.commonpath([out_p, data_p]) == data_p:
        raise HeadlineRefused("the table may not be written under the data directory")
    if os.path.exists(out_p):
        raise HeadlineRefused(f"{out_p} exists: the headline is written once")
    return out_p


def write_table(table: Mapping[str, Any], out: Union[str, Path], *, data_dir: Union[str, Path]) -> Path:
    """The table, to `out`, created exclusively, never under the data directory."""
    out_p = check_out(out, data_dir=data_dir)
    with open(out_p, "x", encoding="utf-8", newline="\n") as fh:
        json.dump(table, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return Path(out_p)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The estimand's study-run caller: the class lists, the family the "
                                             "acceptance result selects, the range")
    ap.add_argument("--race-day-dir", default=os.path.join(str(REPO_ROOT), "data", "race_day"))
    ap.add_argument("--out", required=True, help="the headline table, a JSON file that must not exist")
    ap.add_argument("--data-dir", default=os.path.join(str(REPO_ROOT), "data"))
    a = ap.parse_args(argv)
    try:
        check_out(a.out, data_dir=a.data_dir)          # before anything is read
        table = run(a.race_day_dir)
        write_table(table, a.out, data_dir=a.data_dir)
    except (HeadlineRefused, E.RecordRefused) as exc:
        raise SystemExit(f"refused: {exc}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
