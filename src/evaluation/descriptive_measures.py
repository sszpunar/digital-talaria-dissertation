"""
Three descriptive outputs of the study run, each computed after the run from its
frozen outputs only. None reads another arm to choose anything, none enters a selection, and none is a figure of the
estimand.

Breakdown incidence per arm: `floored_ever` (the minimum start-of-day performance over t = 0 to 140
exactly 0.0, `estimand.floor_counts`), per arm and seed pair with its sum and share, per member (world and C) and
cohort, from the race-day files. It describes the model's capacity clamp, not injury.

Safety-gate firings by rule: per arm, the count of runner-weeks whose panel file names each gate rule
(`panels.RunnerWeek.gate_rule`), per seed pair with its sum, per member and cohort, from the panel files. An arm whose
files carry no gate record (`gate_recorded` False) has no count: it is reported as not recorded, never as 0.

TFN's MC-dropout uncertainty calibration: the uncertainty file written beside the
panel file for every plan-maker that keeps `uq_log` (`tfn_recommender.record_uncertainty`: the (mean, spread) TFN
already computed for each pick, adding no predict call), and its analysis:
- per runner-week of a Uq arm: the pick's mean m and spread s, as computed at selection;
- the realized adherence a: the mean `adherence_score` of the week's logged sessions carrying the pick's activity, the
  proposal's (`proposed_activity_type`, the plan the scorer scored), from the run's own log store. Two views,
  both fixed here before any read and both reported: "all", every such session,
  and "observed", the plan-makers' view (`parity_features.observed`: skipped and disrupted sessions removed), which is
  the population the scorer is trained on (`TFNRecommender.train` reads `pf.observed(logs)`);
- statistics, per arm, member, cohort and seed pair: (i) Spearman's correlation between s and |a - m|; (ii) the share
  of weeks with a inside m +/- 1.96 s (`uncertainty.Z_95`), set against 95%; (iii) a binned table of s in ten
  rank-ordered bins (`N_BINS`) against the mean |a - m|.
Weeks the gate routed, or where nothing was scored, carry no (m, s) and leave every statistic; so do scored weeks with
no session carrying the pick's activity. Each is counted on the figure.

What the calibration can claim: whether TFN's MC-dropout spread tracks the error of its own adherence prediction on the
study's simulated logs, per member. What it cannot: that the spread improves TFN's plans (it is not used at selection,
`tfn_recommender.py`, select_plan), anything about human runners (a is the simulator's adherence model), or that
uncertainty acts anywhere.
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
from scipy.stats import rankdata

from src.data_gen.parity_features import MISSED_STATUSES
from src.evaluation import estimand as E
from src.evaluation import panels as PN
from src.models.tfn.uncertainty import Z_95

WEEKS = PN.WEEKS
DAYS = PN.DAYS
N_BINS = 10                                  # (iii): ten rank-ordered bins of s ("deciles of s")
MIN_SPEARMAN_WEEKS = 3                       # (i): fewer paired weeks give no correlation
VIEWS: Tuple[str, ...] = ("all", "observed")


# ---------------------------------------------------------------------------
# Breakdown incidence per arm
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BreakdownIncidence:
    """One arm of one cohort of one member: per seed pair in the estimand's order, the runners scored and those with
    `floored_ever`; the sum over seed pairs, and its share of the records."""
    n_records: Tuple[int, ...]
    floored_ever: Tuple[int, ...]

    @property
    def total(self) -> int:
        return int(sum(self.floored_ever))

    @property
    def share(self) -> float:
        return self.total / float(sum(self.n_records))


def breakdown_incidence(records: E.CohortRecords) -> Dict[str, BreakdownIncidence]:
    """Breakdown incidence for one cohort: `estimand.floor_counts`'s `floored_ever` per arm, on the same runners for every arm."""
    return {arm: BreakdownIncidence(n_records=fc.n_records, floored_ever=fc.floored_ever)
            for arm, fc in E.floor_counts(records).items()}


def member_breakdown_incidence(directory: Union[str, Path], *, member: str,
                               arms: Iterable[str]) -> Dict[str, Dict[str, BreakdownIncidence]]:
    """Breakdown incidence for one member, {cohort: {arm: ...}}, from its race-day files (`estimand.load_member`, refused as it
    refuses)."""
    records = E.load_member(directory, member=member, arms=arms)
    return {cohort: breakdown_incidence(getattr(records, cohort)) for cohort in E.COHORTS}


# ---------------------------------------------------------------------------
# Safety-gate firings by rule
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GateFirings:
    """One arm of one cohort of one member. `recorded` False: the arm keeps no gate record, so `by_rule` is None (not
    recorded, never 0). Else, per seed pair in the estimand's order: the runner-weeks in the files (`weeks`), and for each rule
    the files name, the runner-weeks it routed."""
    recorded: bool
    weeks: Tuple[int, ...]
    by_rule: Optional[Dict[str, Tuple[int, ...]]]

    def total(self, rule: str) -> int:
        if self.by_rule is None:
            raise E.RecordRefused("this arm keeps no gate record: its firings are not recorded, not 0")
        return int(sum(self.by_rule.get(rule, (0,) * len(self.weeks))))

    @property
    def routed(self) -> Optional[Tuple[int, ...]]:
        """Runner-weeks routed by any rule, per seed pair; None where not recorded."""
        if self.by_rule is None:
            return None
        return tuple(int(sum(v[s] for v in self.by_rule.values())) for s in range(len(self.weeks)))


def gate_firings(cohort: PN.PanelCohort) -> Dict[str, GateFirings]:
    """Safety-gate firings for one cohort: per arm, the runner-weeks each rule routed, from the panel files' `gate_rule`."""
    out = {}
    S = cohort.gate.shape[1]
    for a, arm in enumerate(cohort.arms):
        weeks = tuple(int(cohort.gate[a, s].size) for s in range(S))
        if not bool(cohort.gate_recorded[a]):
            out[arm] = GateFirings(recorded=False, weeks=weeks, by_rule=None)
            continue
        rules = sorted({r for r in cohort.gate[a].ravel() if r is not None})
        by_rule = {rule: tuple(int(sum(1 for r in cohort.gate[a, s].ravel() if r == rule)) for s in range(S))
                   for rule in rules}
        out[arm] = GateFirings(recorded=True, weeks=weeks, by_rule=by_rule)
    return out


def member_gate_firings(directory: Union[str, Path], *, member: str,
                        arms: Iterable[str]) -> Dict[str, Dict[str, GateFirings]]:
    """Safety-gate firings for one member, {cohort: {arm: ...}}, from its race-day and panel files (`panels.load_member_panels`,
    refused as it refuses)."""
    panels = PN.load_member_panels(directory, member=member, arms=arms)
    return {cohort: gate_firings(getattr(panels, cohort)) for cohort in E.COHORTS}


# ---------------------------------------------------------------------------
# The uncertainty file (written beside the panel file by race_day_record.write)
# ---------------------------------------------------------------------------

UNCERTAINTY_SCHEMA_NAME = "talaria-uncertainty-runner-file"
UNCERTAINTY_SCHEMA_VERSION = 1
UNCERTAINTY_SUFFIX = ".uncertainty.json"
WEEK_FIELDS: Tuple[str, ...] = ("scored", "pick_activity", "pick_rpe", "mean_score", "std_score",
                                "realised_adherence", "pick_sessions",
                                "realised_adherence_observed", "pick_sessions_observed")
ROW_FIELDS: Tuple[str, ...] = ("runner_id", "weeks")
_MANIFEST_KEYS = ("schema", "file_schema", "file_schema_version", "arm", "member", "member_index", "world",
                  "central_optimum_au_per_day", "cohort", "training_seed", "replicate_seed", "runner_ids", "runners",
                  "file_sha256")


@dataclass(frozen=True)
class UncertaintyWeek:
    """One runner-week. `scored` False (the gate routed it, or nothing was scored): every other field None or 0.
    Else the pick's (activity, RPE target), its MC-dropout mean and spread as select_plan computed them, and the
    realized adherence over the week's sessions carrying the pick's activity in each view (None where there is no
    such session), with the count of those sessions."""
    scored: bool
    pick_activity: Optional[str]
    pick_rpe: Optional[int]
    mean_score: Optional[float]
    std_score: Optional[float]
    realized_adherence: Optional[float]
    pick_sessions: int
    realized_adherence_observed: Optional[float]
    pick_sessions_observed: int


@dataclass(frozen=True)
class UncertaintyRow:
    runner_id: str
    weeks: Tuple[UncertaintyWeek, ...]


@dataclass(frozen=True)
class UncertaintyFile:
    arm: str
    member: str
    cohort: str
    seed_pair: Tuple[int, int]
    rows: Tuple[UncertaintyRow, ...]


def uncertainty_file_name(arm: str, member: str, cohort: str, seed_pair: Sequence[int]) -> str:
    """The race-day file's name with `.uncertainty.json` for `.json`."""
    return E.runner_file_name(arm, member, cohort, seed_pair)[:-len(".json")] + UNCERTAINTY_SUFFIX


def _finite(v, lo: Optional[float] = None, hi: Optional[float] = None) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    return (lo is None or v >= lo) and (hi is None or v <= hi)


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= DAYS


def _week_ok(wk: UncertaintyWeek) -> List[str]:
    if not isinstance(wk.scored, bool):
        return ["scored"]
    if not wk.scored:
        return [name for name, ok in (
            ("pick_activity", wk.pick_activity is None), ("pick_rpe", wk.pick_rpe is None),
            ("mean_score", wk.mean_score is None), ("std_score", wk.std_score is None),
            ("realised_adherence", wk.realized_adherence is None), ("pick_sessions", wk.pick_sessions == 0),
            ("realised_adherence_observed", wk.realized_adherence_observed is None),
            ("pick_sessions_observed", wk.pick_sessions_observed == 0)) if not ok]
    return [name for name, ok in (
        ("pick_activity", isinstance(wk.pick_activity, str) and bool(wk.pick_activity) and wk.pick_activity != "rest"),
        ("pick_rpe", isinstance(wk.pick_rpe, (int, np.integer)) and not isinstance(wk.pick_rpe, bool)),
        ("mean_score", _finite(wk.mean_score, 0.0, 1.0)),
        ("std_score", _finite(wk.std_score, 0.0)),
        ("pick_sessions", _count(wk.pick_sessions)),
        ("realised_adherence", (wk.realized_adherence is None) == (wk.pick_sessions == 0)
         and (wk.realized_adherence is None or _finite(wk.realized_adherence, 0.0))),
        ("pick_sessions_observed", _count(wk.pick_sessions_observed)
         and wk.pick_sessions_observed <= (wk.pick_sessions if _count(wk.pick_sessions) else -1)),
        ("realised_adherence_observed", (wk.realized_adherence_observed is None) == (wk.pick_sessions_observed == 0)
         and (wk.realized_adherence_observed is None or _finite(wk.realized_adherence_observed, 0.0))),
    ) if not ok]


def _check_file(uf: UncertaintyFile, where: str) -> None:
    E._check_key(uf.arm, uf.member, uf.cohort, uf.seed_pair)
    ids = [r.runner_id for r in uf.rows]
    if not ids:
        raise E.RecordRefused(f"{where}: no runners")
    if len(set(ids)) != len(ids):
        raise E.RecordRefused(f"{where}: duplicate runner_id")
    for r in uf.rows:
        if not isinstance(r.runner_id, str) or not r.runner_id:
            raise E.RecordRefused(f"{where}: runner_id {r.runner_id!r} is not a non-empty str")
        if len(r.weeks) != WEEKS:
            raise E.RecordRefused(f"{where}: {r.runner_id} has {len(r.weeks)} weeks, not {WEEKS}")
        for w, wk in enumerate(r.weeks, start=1):
            bad = _week_ok(wk)
            if bad:
                raise E.RecordRefused(f"{where}: {r.runner_id} week {w}: malformed {bad}")


def _manifest_for(uf: UncertaintyFile, data: bytes) -> Dict[str, object]:
    world, c = E.member_world_and_c(uf.member)
    return {
        "schema": E.MANIFEST_SCHEMA,
        "file_schema": UNCERTAINTY_SCHEMA_NAME,
        "file_schema_version": UNCERTAINTY_SCHEMA_VERSION,
        "arm": uf.arm,
        "member": uf.member,
        "member_index": E.member_index(uf.member),
        "world": world,
        "central_optimum_au_per_day": c,
        "cohort": uf.cohort,
        "training_seed": int(uf.seed_pair[0]),
        "replicate_seed": int(uf.seed_pair[1]),
        "runner_ids": sorted(r.runner_id for r in uf.rows),
        "runners": len(uf.rows),
        "file_sha256": hashlib.sha256(data).hexdigest(),
    }


def _week_list(wk: UncertaintyWeek) -> list:
    def fl(x):
        return None if x is None else float(x)
    return [bool(wk.scored), wk.pick_activity, None if wk.pick_rpe is None else int(wk.pick_rpe), fl(wk.mean_score),
            fl(wk.std_score), fl(wk.realized_adherence), int(wk.pick_sessions), fl(wk.realized_adherence_observed),
            int(wk.pick_sessions_observed)]


def write_uncertainty_file(directory: Union[str, Path], uf: UncertaintyFile,
                           provenance: Optional[Mapping[str, object]] = None) -> Path:
    """Write one uncertainty file under its canonical name and its manifest, as `panels.write_panel_file` writes the
    panel file: refused as the reader refuses; the manifest removed first and written last."""
    _check_file(uf, "write")
    provenance = dict(provenance or {})
    clash = sorted(set(provenance) & set(_MANIFEST_KEYS))
    if clash:
        raise E.RecordRefused(f"provenance may not set the manifest's key fields {clash}")
    path = Path(directory) / uncertainty_file_name(uf.arm, uf.member, uf.cohort, uf.seed_pair)
    doc = {
        "schema": UNCERTAINTY_SCHEMA_NAME,
        "schema_version": UNCERTAINTY_SCHEMA_VERSION,
        "arm": uf.arm,
        "member": uf.member,
        "member_index": E.member_index(uf.member),
        "cohort": uf.cohort,
        "training_seed": int(uf.seed_pair[0]),
        "replicate_seed": int(uf.seed_pair[1]),
        "fields": list(ROW_FIELDS),
        "week_fields": list(WEEK_FIELDS),
        "runners": [[r.runner_id, [_week_list(w) for w in r.weeks]] for r in uf.rows],
    }
    data = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode("utf-8")
    manifest = dict(_manifest_for(uf, data), **provenance)
    mpath = E.manifest_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if mpath.exists():
        mpath.unlink()                       # first: an interrupted write leaves no manifest
    path.write_bytes(data)
    tmp = mpath.with_name(mpath.name + ".tmp")
    tmp.write_bytes((json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    os.replace(tmp, mpath)                   # last: the file is written
    return path


def read_uncertainty_file(path: Union[str, Path], *, member: str, cohort: str, arm: Optional[str] = None,
                          seed_pair: Optional[Sequence[int]] = None) -> UncertaintyFile:
    """Read one uncertainty file; refused as `panels.read_panel_file` refuses a panel file."""
    path = Path(path)
    E.member_index(member)
    try:
        data = path.read_bytes()
        doc = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.RecordRefused(f"{path.name}: unreadable ({exc})") from exc
    if (not isinstance(doc, dict) or doc.get("schema") != UNCERTAINTY_SCHEMA_NAME
            or doc.get("schema_version") != UNCERTAINTY_SCHEMA_VERSION):
        raise E.RecordRefused(f"{path.name}: not a {UNCERTAINTY_SCHEMA_NAME} v{UNCERTAINTY_SCHEMA_VERSION} file")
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
    if path.name != uncertainty_file_name(file_arm, member, cohort, pair):
        raise E.RecordRefused(f"{path.name}: header names {uncertainty_file_name(file_arm, member, cohort, pair)}")
    if arm is not None and file_arm != arm:
        raise E.RecordRefused(f"{path.name}: arm {file_arm!r}, expected {arm!r}")
    if seed_pair is not None and pair != tuple(seed_pair):
        raise E.RecordRefused(f"{path.name}: seed pair {pair!r}, expected {tuple(seed_pair)!r}")
    raw = doc.get("runners")
    if not isinstance(raw, list) or not all(isinstance(r, list) and len(r) == len(ROW_FIELDS)
                                            and isinstance(r[1], list) for r in raw):
        raise E.RecordRefused(f"{path.name}: runners are not rows of {len(ROW_FIELDS)} fields")
    try:
        rows = tuple(UncertaintyRow(runner_id=r[0], weeks=tuple(UncertaintyWeek(*w) for w in r[1])) for r in raw)
    except TypeError as exc:
        raise E.RecordRefused(f"{path.name}: a week is not {len(WEEK_FIELDS)} fields ({exc})") from exc
    uf = UncertaintyFile(arm=file_arm, member=member, cohort=cohort, seed_pair=(pair[0], pair[1]), rows=rows)
    _check_file(uf, path.name)
    mpath = E.manifest_path(path)
    try:
        manifest = json.loads(mpath.read_bytes().decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise E.RecordRefused(f"{path.name}: no readable manifest {mpath.name} ({exc})") from exc
    if not isinstance(manifest, dict):
        raise E.RecordRefused(f"{path.name}: manifest {mpath.name} is not an object")
    for key, value in _manifest_for(uf, data).items():
        if manifest.get(key) != value:
            raise E.RecordRefused(f"{path.name}: its manifest's {key} is {manifest.get(key)!r}, the file's {value!r}")
    return uf


def _mean(xs: Sequence[float]) -> Optional[float]:
    return float(sum(float(x) for x in xs) / len(xs)) if xs else None


def uncertainty_weeks(logs: Iterable, *, runner_id: str,
                      uq_log: Mapping[Tuple[str, int], object]) -> Tuple[UncertaintyWeek, ...]:
    """The runner's 20 weeks of the uncertainty record, from this run's own log entries (exactly one per (week, day),
    140 in all, or refused, as `panels.runner_weeks` refuses) and the plan-maker's `uq_log` (an entry for every week,
    or refused). Each week's pick sessions are its logged entries whose `proposed_activity_type` is the pick's."""
    entries = [e for e in logs]
    if any(e.runner_id != runner_id for e in entries):
        raise E.RecordRefused(f"{runner_id}: the log holds another runner's entries")
    keys = sorted((int(e.week_number), int(e.day_number)) for e in entries)
    if keys != [(w, d) for w in range(1, WEEKS + 1) for d in range(1, DAYS + 1)]:
        raise E.RecordRefused(f"{runner_id}: the log holds {len(keys)} entries, not one per day of the 20 weeks")
    entries.sort(key=lambda e: (e.week_number, e.day_number))
    out = []
    for w in range(1, WEEKS + 1):
        if (runner_id, w) not in uq_log:
            raise E.RecordRefused(f"{runner_id} week {w}: the uncertainty record has no entry for this week")
        entry = uq_log[(runner_id, w)]
        if entry is None:
            out.append(UncertaintyWeek(scored=False, pick_activity=None, pick_rpe=None, mean_score=None,
                                       std_score=None, realized_adherence=None, pick_sessions=0,
                                       realized_adherence_observed=None, pick_sessions_observed=0))
            continue
        days = entries[(w - 1) * DAYS:w * DAYS]
        for e in days:
            if e.proposed_activity_type is None:
                raise E.RecordRefused(f"{runner_id} week {w} day {e.day_number}: no proposed_activity_type")
        picks = [e for e in days if e.proposed_activity_type == entry.activity]
        seen = [e for e in picks if e.adherence_status not in MISSED_STATUSES]
        # As the record holds them, unconverted: a malformed entry is refused by name when the file is checked
        out.append(UncertaintyWeek(
            scored=True, pick_activity=entry.activity, pick_rpe=entry.rpe,
            mean_score=entry.mean_score, std_score=entry.std_score,
            realized_adherence=_mean([e.adherence_score for e in picks]), pick_sessions=len(picks),
            realized_adherence_observed=_mean([e.adherence_score for e in seen]), pick_sessions_observed=len(seen)))
    return tuple(out)


def load_member_uncertainty(directory: Union[str, Path], *, member: str,
                            arms: Iterable[str]) -> Dict[Tuple[str, str, Tuple[int, int]], UncertaintyFile]:
    """Every (cohort, arm, seed pair) uncertainty file of the named arms of one member, by canonical name; a missing
    file is refused (the caller names the Uq arms)."""
    E.member_index(member)
    directory = Path(directory)
    out = {}
    for cohort in E.COHORTS:
        for arm in sorted(set(arms)):
            for pair in E.SEED_PAIRS:
                path = directory / uncertainty_file_name(arm, member, cohort, pair)
                if not path.is_file():
                    raise E.RecordRefused(f"missing {path.name}")
                out[(cohort, arm, pair)] = read_uncertainty_file(path, member=member, cohort=cohort, arm=arm,
                                                                 seed_pair=pair)
    return out


# ---------------------------------------------------------------------------
# The uncertainty analysis: statistics (i) to (iii)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CalibrationBin:
    n: int
    s_lo: float
    s_hi: float
    mean_s: float
    mean_abs_error: float


@dataclass(frozen=True)
class CalibrationFigure:
    """One uncertainty file in one view. `n_weeks`: runner-weeks in the file; `n_unscored`: routed by the gate or
    nothing scored; `n_unmatched`: scored, with no session carrying the pick's activity in this view; `n_paired`: the
    weeks every statistic reads. `spearman` is None under MIN_SPEARMAN_WEEKS paired weeks or where s or |a - m| is
    constant; `coverage` is None with no paired week."""
    arm: str
    member: str
    cohort: str
    seed_pair: Tuple[int, int]
    view: str
    n_weeks: int
    n_unscored: int
    n_unmatched: int
    n_paired: int
    spearman: Optional[float]
    coverage: Optional[float]
    bins: Tuple[CalibrationBin, ...]


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman's rho: Pearson's correlation of the average ranks; None under MIN_SPEARMAN_WEEKS points or where
    either variable is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("x and y differ in length")
    if len(x) < MIN_SPEARMAN_WEEKS or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = rankdata(x, method="average"), rankdata(y, method="average")
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx @ ry) / math.sqrt(float(rx @ rx) * float(ry @ ry)))


def uncertainty_calibration(uf: UncertaintyFile, view: str = "all") -> CalibrationFigure:
    """Statistics (i) to (iii) for one file in one view. Weeks are read in runner_id then week order; the bins split
    that order, stably sorted by s, into N_BINS near-equal groups (`numpy.array_split`), empty groups omitted."""
    if view not in VIEWS:
        raise ValueError(f"view {view!r} is not one of {VIEWS}")
    field = "realized_adherence" if view == "all" else "realized_adherence_observed"   # attribute names
    m, s, a = [], [], []
    n_weeks = n_unscored = n_unmatched = 0
    for row in sorted(uf.rows, key=lambda r: r.runner_id):
        for wk in row.weeks:
            n_weeks += 1
            if not wk.scored:
                n_unscored += 1
                continue
            real = getattr(wk, field)
            if real is None:
                n_unmatched += 1
                continue
            m.append(float(wk.mean_score))
            s.append(float(wk.std_score))
            a.append(float(real))
    m_, s_, a_ = np.array(m), np.array(s), np.array(a)
    err = np.abs(a_ - m_)
    coverage = float(np.mean(err <= Z_95 * s_)) if len(m) else None
    order = np.argsort(s_, kind="stable")
    bins = tuple(CalibrationBin(n=int(len(g)), s_lo=float(s_[g].min()), s_hi=float(s_[g].max()),
                                mean_s=float(s_[g].mean()), mean_abs_error=float(err[g].mean()))
                 for g in np.array_split(order, N_BINS) if len(g))
    return CalibrationFigure(arm=uf.arm, member=uf.member, cohort=uf.cohort, seed_pair=tuple(uf.seed_pair),
                             view=view, n_weeks=n_weeks, n_unscored=n_unscored, n_unmatched=n_unmatched,
                             n_paired=len(m), spearman=spearman(s, err.tolist()), coverage=coverage, bins=bins)


def member_uncertainty_calibration(directory: Union[str, Path], *, member: str,
                                   arms: Iterable[str]) -> Dict[Tuple[str, str, Tuple[int, int], str],
                                                                CalibrationFigure]:
    """The uncertainty analysis for one member: every (cohort, arm, seed pair) file of the named Uq arms, in both views."""
    files = load_member_uncertainty(directory, member=member, arms=arms)
    return {(cohort, arm, pair, view): uncertainty_calibration(uf, view)
            for (cohort, arm, pair), uf in files.items() for view in VIEWS}
