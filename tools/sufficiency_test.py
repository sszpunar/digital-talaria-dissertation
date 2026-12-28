"""
Parity sufficiency test: are the parity features sufficient next to a ceiling block that reads the whole log?

The reserved range is indices 1,000,000 to 1,000,999; the runner split is the first 500 train,
the last 500 held out; the rows are (PRIMARY: day 1 of weeks 2-20; SECONDARY: every day start from day index 1);
the learners are xgboost with fixed hyperparameters and ridge on standardised features with alpha by internal CV,
chosen by 5-fold runner-grouped CV on the training runners, refit, scored once on the held-out runners. P+V and L+V
are diagnostic sets, and there is a 1,000-resample runner-cluster bootstrap.

THE DAILY LOOP:
  a1  run_day receives prescribed_duration_min = the constraint-corrected duration.
  a2  the week's pick is harness_action_space.behavior_pick, applied by stamp_day: only days of the
      pick's own class (running or not) take its activity and RPE target.
  a3  features are read from parity_features.observed(log), the log without its missed sessions.
  a4  the cohort is PhysiologyCohort(world=W, central_optimum_au_per_day=C), one family member per run.
  (a5, the wearable: generated and passed; run_day does not forward it.)

P: the nine parity features, parity_features.features_at on the view.
L: the nine, then the ceiling block with 84-day missed-day lags,
  then 84 daily lags of share of plan done, then 84 daily lags of the adherence_score history TFN's gate reads.
  Every L block is read on the view:
    load_lags       84  observable load per day
    high_lags       84  high-intensity observable load per day
    miles_lags      28  running miles per day
    missed_lags     84  1.0 on a day with no entry in the view
    ewma            22  load and high load, exponentially decayed at 11 time constants
    busso            9  Busso-type quadratic basis
    share_lags      84  actual_duration_min / prescribed_duration_min on a day with a non-rest entry whose
                        prescribed duration is positive, else 0.0
    adherence_lags  84  adherence_score on a day with a non-rest entry, else 0.0. TFN's gate reads the
                        adherence_score of the last ADHERENCE_CRASH_DAYS logged non-rest sessions of the view
                        (src/models/tfn/anomaly_detector.py, adherence_crash_window); this block holds every such
                        score that lies within 84 days of the read day, and the run reports the number of rows where
                        the gate's window reaches further back (gate_window_outside_84).

THE RULE, per member: parity is SUFFICIENT for a primary target iff held-out
R2(P) >= R2(L) - 0.05; the member passes iff it is so for fatigue_term, fitness and fatigue_metabolic; a target with
R2(L) < 0.5 is reported as weakly observable from any log (not a parity failure); a 95% runner-cluster bootstrap
interval on R2(P) - R2(L) is reported; P+V and L+V do not enter the verdict. Across members: the parity set
is sufficient only if every one of the six members passes.

IF ANY MEMBER FAILS: no feature is added to src/ by this tool. Each further step of the declared order is evaluated
here before it lands: --p-steps K adds the first K entries of P_STEPS to P,
cumulatively and in order, each computed on the view exactly as L's block of the same name; L stays P then its
blocks. P_STEPS: (1) adherence_lags days d-84 to d-29 (56); (2) load_lags (84); (3) high_lags (84);
(4) miles_lags (28), (5) missed_lags (84), (6) ewma (22) and (7) busso (9). A step whose columns parity_features
already carries is refused. (share_lags is P = L and is not a step.)

No estimand value is computed: no plan-maker is trained or run, and no outcome or adherence statistic of any arm is
read. True state is read at day starts.

Run from the repository root (one member per process):
    python tools/sufficiency_test.py --world turnover --c 300 --phase primary --out result.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.constraints.constraint_layer import ConstraintLayer, ProposedPlan  # noqa: E402
from src.data_gen import parity_features as pf  # noqa: E402
from src.data_gen import profile_generator as pg  # noqa: E402
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE  # noqa: E402
from src.data_gen.plan_catalog import build_plan_catalog  # noqa: E402
from src.data_gen.wearable_data import WearableSimulator  # noqa: E402
from src.models.tfn.anomaly_detector import ADHERENCE_CRASH_DAYS  # noqa: E402
from src.simulation.adherence_model import run_day  # noqa: E402
from src.simulation.harness_action_space import behavior_pick, require_rest_withheld, stamp_day  # noqa: E402
from src.simulation.runner_physiology import PhysiologyCohort  # noqa: E402

# The constants of the test.
INDEX_OFFSET = 1_000_000
N_RUNNERS = 1000
N_TRAIN = 500
WEEKS = 20
POLICY_SEED = 20261104          # the bootstrap seed
EWMA_TAUS_D = (1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 60)
BUSSO_TAU3_D = (1.3, 2.3, 3.3)
LOAD_LAGS, MILE_LAGS = 84, 28
MARGIN = 0.05
OBSERVABLE_FLOOR = 0.5
N_BOOT = 1000
PRIMARY = ("fatigue_term", "fitness", "fatigue_metabolic")
SECONDARY = ("performance",)

# L's added widths.
MISSED_LAGS = 84
SHARE_LAGS = 84
ADHERENCE_LAGS = 84

# the six family members, world-major.
MEMBERS: Tuple[Tuple[str, float], ...] = tuple((w, c) for w in ("turnover", "monotone") for c in (300.0, 350.0, 400.0))

# L's blocks, in column order after the nine, with their widths.
L_BLOCKS: Tuple[Tuple[str, int], ...] = (
    ("load_lags", LOAD_LAGS),
    ("high_lags", LOAD_LAGS),
    ("miles_lags", MILE_LAGS),
    ("missed_lags", MISSED_LAGS),
    ("ewma", 2 * len(EWMA_TAUS_D)),
    ("busso", 3 * len(BUSSO_TAU3_D)),
    ("share_lags", SHARE_LAGS),
    ("adherence_lags", ADHERENCE_LAGS),
)

# The order of groups added to P if any member fails: the adherence group first, then
# the rest of L in its column order.
FEATURE_GROUP_ORDER: Tuple[str, ...] = ("adherence_lags",) + tuple(
    name for name, _ in L_BLOCKS if name != "adherence_lags")

# The steps after the 28 adherence lags parity_features carries, in order: name, column names (oldest day first,
# the _lags convention).
P_STEPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("adherence_lags_d84_d29", tuple(f"adherence_lag_{k}d" for k in range(ADHERENCE_LAGS, 28, -1))),
    ("load_lags", tuple(f"load_lag_{k}d" for k in range(LOAD_LAGS, 0, -1))),
    ("high_lags", tuple(f"high_lag_{k}d" for k in range(LOAD_LAGS, 0, -1))),
    ("miles_lags", tuple(f"miles_lag_{k}d" for k in range(MILE_LAGS, 0, -1))),
    ("missed_lags", tuple(f"missed_lag_{k}d" for k in range(MISSED_LAGS, 0, -1))),
    ("ewma", tuple(f"ewma_{s}_tau{t}d" for t in EWMA_TAUS_D for s in ("load", "high"))),
    ("busso", tuple(f"busso_tau3_{t3}d_tau{t}d" for t3 in BUSSO_TAU3_D for t in (7, 14, 28))),
)


@dataclass
class Entry:
    """The observable fields of one logged day (PerformanceLog-compatible)."""

    week_number: int
    day_number: int
    prescribed_activity_type: str
    prescribed_rpe_target: int
    actual_distance_mi: float
    actual_duration_min: float
    actual_rpe_reported: int
    adherence_status: str
    adherence_score: float = 1.0
    prescribed_duration_min: float = 0.0


def _profile(index: int) -> pg.RunnerProfile:
    return pg._generate_profile(index=index, age_division=pg.AGE_DIVISIONS[0],
                                gender=pg.GENDERS[0], rng=pg._runner_rng(index),
                                non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)


def simulate_runner(p: pg.RunnerProfile, cohort: PhysiologyCohort,
                    constraint: ConstraintLayer) -> Tuple[List[Entry], Dict[int, dict]]:
    """Play the block; return the full log and the true state at every day start. With a1 and a2."""
    phys = cohort.of(p)
    log: List[Entry] = []
    truth: Dict[int, dict] = {}
    prev_actual = prev_prescribed = p.weekly_mileage_baseline_mi
    prev_adh, injured = 1.0, False
    for week in range(1, WEEKS + 1):
        phase = MARATHON_PHASE_SCHEDULE[week]
        candidates = build_plan_catalog(week, phase, p)
        wearable = WearableSimulator.generate(p, week_number=week, day_number=1)
        require_rest_withheld()
        active = [c for c in candidates if c["prescribed_activity_type"] != "rest"]
        pool = active if active else candidates
        selected = behavior_pick(pool, p.runner_id, week)                                    # a2
        week_vol, last_adh = 0.0, prev_adh
        for c in candidates:
            c["weekly_volume_at_entry_mi"] = round(week_vol, 2)
            plan = stamp_day(c, selected)                                                     # a2
            report = constraint.validate(ProposedPlan(
                runner_id=p.runner_id, week_number=week, day_number=c["day_number"],
                training_phase=phase,
                proposed_activity_type=plan["prescribed_activity_type"],
                proposed_distance_mi=plan["prescribed_distance_mi"],
                proposed_duration_min=plan["prescribed_duration_min"],
                proposed_rpe_target=plan["prescribed_rpe_target"],
                proposed_weekly_volume_mi=plan["prescribed_weekly_volume_mi"],
                previous_week_actual_volume_mi=prev_actual,
                previous_week_prescribed_volume_mi=prev_prescribed,
                adherence_score_last_week=prev_adh, is_injured=injured))
            d = pf.day_index(week, c["day_number"])
            s = phys.state(week, c["day_number"], report.corrected_activity_type)
            truth[d] = dict(fatigue_term=s.fatigue_term, fitness=s.fitness,
                            fatigue_metabolic=s.fatigue_metabolic, performance=s.performance,
                            economy_factor=s.economy_factor)
            dist, dur, rpe, status, score = run_day(
                runner_physiology=phys, profile=p,
                activity_type=report.corrected_activity_type,
                prescribed_distance_mi=report.corrected_distance_mi,
                prescribed_rpe_target=report.corrected_rpe_target,
                week_number=week, day_number=c["day_number"], wearable=wearable,
                prescribed_duration_min=report.corrected_duration_min)                        # a1
            log.append(Entry(week, c["day_number"], report.corrected_activity_type,
                             report.corrected_rpe_target, dist, dur, rpe, status,
                             score, report.corrected_duration_min))
            if report.corrected_activity_type != "rest":
                week_vol += dist
                last_adh = score
            injured = status == "injury"
        prev_actual, prev_prescribed, prev_adh = (
            week_vol, candidates[-1]["prescribed_weekly_volume_mi"], last_adh)
    return log, truth


@dataclass(frozen=True)
class ExtraSeries:
    """Per-day arrays of the view for L's share and adherence blocks."""

    share: np.ndarray
    adherence: np.ndarray
    nonrest_day: np.ndarray   # day indices of the view's non-rest entries, in log order (the gate's sessions)


def extra_series(view: Sequence[Entry], n_days: int) -> ExtraSeries:
    """The share of plan done and the adherence_score, per day of the view."""
    share = np.zeros(n_days)
    adh = np.zeros(n_days)
    days: List[int] = []
    for e in sorted(view, key=lambda x: (x.week_number, x.day_number)):
        i = pf.day_index(e.week_number, e.day_number)
        if not 0 <= i < n_days or e.prescribed_activity_type == "rest":
            continue
        adh[i] = float(e.adherence_score)
        if e.prescribed_duration_min > 0.0:
            share[i] = float(e.actual_duration_min) / float(e.prescribed_duration_min)
        days.append(i)
    return ExtraSeries(share, adh, np.array(days, dtype=int))


def gate_window_outside(extra: ExtraSeries, d: int, lags: int = ADHERENCE_LAGS) -> bool:
    """True when the gate's window at day start d (the last ADHERENCE_CRASH_DAYS non-rest sessions before d) holds a
    session more than `lags` days before d, so the adherence block does not hold the whole of it."""
    before = extra.nonrest_day[extra.nonrest_day < d]
    window = before[-ADHERENCE_CRASH_DAYS:]
    return bool(window.size and window[0] < d - lags)


def _lags(x: np.ndarray, d: int, n: int) -> np.ndarray:
    out = np.zeros(n)
    seg = x[max(0, d - n):d]
    out[n - seg.size:] = seg
    return out


def log_features(series: pf.DailySeries, extra: ExtraSeries, d: int) -> np.ndarray:
    """The ceiling's whole-log representation at the start of day d: the ceiling block (missed lags at 84), then
    the share lags, then the adherence lags, in L_BLOCKS order."""
    i = np.arange(d)
    parts = [_lags(series.load, d, LOAD_LAGS), _lags(series.high_load, d, LOAD_LAGS),
             _lags(series.running_mi, d, MILE_LAGS), _lags(series.missed, d, MISSED_LAGS)]
    load, high = series.load[:d], series.high_load[:d]
    for tau in EWMA_TAUS_D:
        w = np.exp(-(d - i) / tau)
        parts.append(np.array([load @ w, high @ w]))
    for tau3 in BUSSO_TAU3_D:
        r = np.zeros(d)
        acc, decay = 0.0, np.exp(-1.0 / tau3)
        for j in range(d):
            acc = acc * decay + load[j]
            r[j] = acc
        for tau in (7, 14, 28):
            parts.append(np.array([(load * r) @ np.exp(-(d - i) / tau)]))
    parts.append(_lags(extra.share, d, SHARE_LAGS))
    parts.append(_lags(extra.adherence, d, ADHERENCE_LAGS))
    return np.concatenate(parts)


def p_step_columns(name: str, series: pf.DailySeries, extra: ExtraSeries, d: int) -> np.ndarray:
    """One P_STEPS step's columns at the start of day d, read on the view as L's block of the same data."""
    if name == "adherence_lags_d84_d29":
        return _lags(extra.adherence, d, ADHERENCE_LAGS)[:ADHERENCE_LAGS - 28]      # days d-84 .. d-29
    if name == "load_lags":
        return _lags(series.load, d, LOAD_LAGS)                                      # days d-84 .. d-1
    if name == "high_lags":
        return _lags(series.high_load, d, LOAD_LAGS)                                 # days d-84 .. d-1
    if name == "miles_lags":
        return _lags(series.running_mi, d, MILE_LAGS)                                # days d-28 .. d-1
    if name == "missed_lags":
        return _lags(series.missed, d, MISSED_LAGS)                                  # days d-84 .. d-1
    if name in ("ewma", "busso"):
        # log_features' expressions, unchanged, on days before d only.
        i = np.arange(d)
        load, high = series.load[:d], series.high_load[:d]
        parts = []
        if name == "ewma":
            for tau in EWMA_TAUS_D:
                w = np.exp(-(d - i) / tau)
                parts.append(np.array([load @ w, high @ w]))
        else:
            for tau3 in BUSSO_TAU3_D:
                r = np.zeros(d)
                acc, decay = 0.0, np.exp(-1.0 / tau3)
                for j in range(d):
                    acc = acc * decay + load[j]
                    r[j] = acc
                for tau in (7, 14, 28):
                    parts.append(np.array([(load * r) @ np.exp(-(d - i) / tau)]))
        return np.concatenate(parts)
    raise ValueError(f"unknown P step {name!r}")


def p_steps(k: int) -> Tuple[str, ...]:
    """The first k steps of P_STEPS, cumulative; refused if parity_features already carries a column."""
    if not 0 <= k <= len(P_STEPS):
        raise ValueError(f"--p-steps must be 0 to {len(P_STEPS)}; got {k}")
    have = set(pf.FEATURE_NAMES)
    for name, cols in P_STEPS[:k]:
        if have.intersection(cols):
            raise ValueError(f"P step {name!r} is already in parity_features; run with fewer --p-steps")
    return tuple(name for name, _ in P_STEPS[:k])


def l_block_slices() -> Dict[str, slice]:
    """Column slices of each L block within the L matrix (the nine first)."""
    out, start = {}, pf.N_PARITY_FEATURES
    for name, width in L_BLOCKS:
        out[name] = slice(start, start + width)
        start += width
    return out


def build_rows(n: int, world: str, c_value: float, steps: Sequence[str] = ()) -> dict:
    """With a3 (the view) and a4 (the member); P gains `steps` (P_STEPS names) by addition."""
    cohort = PhysiologyCohort(world=world, central_optimum_au_per_day=c_value)                 # a4
    constraint = ConstraintLayer()
    rows = {k: [] for k in ("runner", "d", "is_primary", "P", "L", "V", "truth", "gate_out")}
    for k in range(n):
        p = _profile(INDEX_OFFSET + k)
        log, truth = simulate_runner(p, cohort, constraint)
        view = pf.observed(log)                                                               # a3
        series = pf.daily_series(view, 7 * WEEKS)
        extra = extra_series(view, 7 * WEEKS)
        for d in range(1, 7 * WEEKS):
            parity = pf.features_at(series, d).as_array()
            if steps:
                parity = np.concatenate([parity] + [p_step_columns(s, series, extra, d) for s in steps])
            rows["runner"].append(k)
            rows["d"].append(d)
            rows["is_primary"].append(d % 7 == 0)
            rows["P"].append(parity)
            rows["L"].append(np.concatenate([parity, log_features(series, extra, d)]))
            rows["V"].append(p.vo2_proxy)
            rows["truth"].append(truth[d])
            rows["gate_out"].append(gate_window_outside(extra, d))
        if (k + 1) % 100 == 0:
            print(f"  simulated {k + 1}/{n} runners", flush=True)
    out = {k: np.asarray(v) for k, v in rows.items() if k != "truth"}
    for key in PRIMARY + SECONDARY + ("economy_factor",):
        out["y_" + key] = np.array([t[key] for t in rows["truth"]])
    return out


def _learners() -> dict:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor
    return {
        "xgb": lambda: XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                    subsample=0.8, colsample_bytree=0.8, random_state=0,
                                    n_jobs=8, verbosity=0),
        "ridge": lambda: make_pipeline(StandardScaler(),
                                       RidgeCV(alphas=np.logspace(-3, 4, 15))),
    }


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def fit_and_score(X_tr, y_tr, g_tr, X_te, learners: Optional[dict] = None):
    """Choose a learner by grouped CV on training runners; refit; predict held-out."""
    from sklearn.model_selection import GroupKFold
    learners = _learners() if learners is None else learners
    cv = {}
    for name, make in learners.items():
        pred = np.empty_like(y_tr)
        for tr, va in GroupKFold(n_splits=5).split(X_tr, y_tr, g_tr):
            pred[va] = make().fit(X_tr[tr], y_tr[tr]).predict(X_tr[va])
        cv[name] = _r2(y_tr, pred)
    best = max(cv, key=cv.get)
    return best, learners[best]().fit(X_tr, y_tr).predict(X_te), cv


def cluster_boot_diff(y, a, b, groups, rng) -> Tuple[float, float]:
    """95% runner-cluster bootstrap interval of R2(a) - R2(b)."""
    ids = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ids}
    diffs = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(ids, ids.size)])
        diffs.append(_r2(y[take], a[take]) - _r2(y[take], b[take]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def advance_boot_rng(rng, n_ids: int, n_targets: int) -> None:
    """Draw exactly what the primary evaluation's bootstraps draw, so a secondary-only process continues the
    single generator (the main run runs the secondary after the primary on one rng)."""
    ids = np.arange(n_ids)
    for _ in range(n_targets * N_BOOT):
        rng.choice(ids, ids.size)


def evaluate(rows: dict, mask: np.ndarray, label: str, rng, learners: Optional[dict] = None) -> Dict[str, dict]:
    """The four sets are stacked on the masked rows only (the same values)."""
    train = mask & (rows["runner"] < N_TRAIN)
    test = mask & (rows["runner"] >= N_TRAIN)

    def sets(sel):
        return {"P": rows["P"][sel], "L": rows["L"][sel],
                "P+V": np.column_stack([rows["P"][sel], rows["V"][sel]]),
                "L+V": np.column_stack([rows["L"][sel], rows["V"][sel]])}

    s_tr, s_te = sets(train), sets(test)
    print(f"\n[{label}] train rows {int(train.sum())}, held-out rows {int(test.sum())}", flush=True)
    results: Dict[str, dict] = {}
    for target in PRIMARY + SECONDARY:
        y = rows["y_" + target]
        res, preds = {}, {}
        for name in ("P", "L", "P+V", "L+V"):
            t0 = time.perf_counter()
            learner, pred, cv = fit_and_score(s_tr[name], y[train], rows["runner"][train], s_te[name], learners)
            preds[name] = pred
            res[name] = {"r2": _r2(y[test], pred), "learner": learner, "cv": cv}
            print(f"  {target} {name}: fitted in {time.perf_counter() - t0:.1f} s", flush=True)
        lo, hi = cluster_boot_diff(y[test], preds["P"], preds["L"], rows["runner"][test], rng)
        results[target] = {"res": res, "ci_P_minus_L": [lo, hi], "sd": float(y[test].std())}
    return results


def member_verdict(results: Dict[str, dict]) -> dict:
    """The rule for one member."""
    failing = [t for t in PRIMARY if results[t]["res"]["P"]["r2"] < results[t]["res"]["L"]["r2"] - MARGIN]
    weak = [t for t in PRIMARY if results[t]["res"]["L"]["r2"] < OBSERVABLE_FLOOR]
    return {"passes": not failing, "failing_targets": failing, "weakly_observable": weak}


def family_verdict(member_verdicts: Dict[str, dict]) -> dict:
    """Sufficient only if every one of the six members passes."""
    missing = [f"{w}_C{int(c)}" for w, c in MEMBERS if f"{w}_C{int(c)}" not in member_verdicts]
    if missing:
        raise ValueError(f"family verdict needs all six members; missing {missing}")
    failing = [m for m in (f"{w}_C{int(c)}" for w, c in MEMBERS) if not member_verdicts[m]["passes"]]
    return {"sufficient": not failing, "failing_members": failing,
            "first_group_to_add": FEATURE_GROUP_ORDER[0] if failing else None}


def run_member(world: str, c_value: float, phase: str, n: int = N_RUNNERS, k_steps: int = 0) -> dict:
    t0 = time.perf_counter()
    steps = p_steps(k_steps)
    rows = build_rows(n, world, c_value, steps)
    t_sim = time.perf_counter() - t0
    print(f"simulated and featurised {n} runners in {t_sim:.1f} s", flush=True)
    econ = rows["y_economy_factor"]
    out = {
        "member": f"{world}_C{int(c_value)}", "world": world, "C": c_value, "n_runners": n,
        "width_P": int(rows["P"].shape[1]), "width_L": int(rows["L"].shape[1]),
        "l_blocks": [[name, width] for name, width in L_BLOCKS],
        "feature_group_order": list(FEATURE_GROUP_ORDER),
        "p_steps": list(steps),
        "gate_window_outside_84_primary_rows": int(rows["gate_out"][rows["is_primary"]].sum()),
        "gate_window_outside_84_all_rows": int(rows["gate_out"].sum()),
        "economy_factor": {"mean": float(econ.mean()), "sd": float(econ.std()),
                           "share_not_1": float(np.mean(np.abs(econ - 1.0) > 1e-12))},
    }
    rng = np.random.default_rng(POLICY_SEED)
    n_held = n - N_TRAIN
    if phase in ("primary", "both"):
        primary = evaluate(rows, rows["is_primary"], "PRIMARY: week starts, weeks 2-20", rng)
        out["primary"] = primary
        out["primary_verdict"] = member_verdict(primary)
    else:
        advance_boot_rng(rng, n_held, len(PRIMARY + SECONDARY))
    if phase in ("secondary", "both"):
        secondary = evaluate(rows, np.ones_like(rows["is_primary"]), "SECONDARY: every day start", rng)
        out["secondary"] = secondary
        out["secondary_verdict_not_the_verdict"] = member_verdict(secondary)
    print(f"elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--world", required=True, choices=("turnover", "monotone"))
    ap.add_argument("--c", required=True, type=float, choices=(300.0, 350.0, 400.0))
    ap.add_argument("--phase", default="both", choices=("primary", "secondary", "both"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--p-steps", type=int, default=0, help="add the first K P_STEPS to P, cumulatively")
    args = ap.parse_args(argv)
    out = run_member(args.world, args.c, args.phase, k_steps=args.p_steps)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
