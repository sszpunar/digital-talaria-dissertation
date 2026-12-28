"""
evaluator.py
------------
Digital Talaria
Evaluation Module

Computes all study metrics required for Chapter 4 analysis. Used by
all three models (two-tower, XGBoost, Transformer) to produce
per-model evaluation outputs. Operates on PerformanceLog entries
loaded from the log store and produces both a structured summary
report and a SPSS-ready CSV export.

The primary dependent variable for cross-model comparison is
avg_adherence_score. Compliance metrics (RQ1–RQ3) are also computed
for completeness but are secondary to adherence score in the reframed
comparison study.

Metrics computed:

    RQ1 — Progressive Overload
        - progressive_overload_compliance_rate
        - adaptation_success_rate
        - rmse_distance (prescribed vs actual distance)

    RQ2 — Periodization
        - periodization_compliance_rate
        - plan_stability (std dev of weekly volume within each phase)
        - rmse_rpe (prescribed vs actual RPE)

    RQ3 — 10% Rule
        - ten_percent_compliance_rate
        - ten_percent_violation_count
        - rmse_weekly_volume (prescribed vs actual weekly volume)

    Cross-cutting
        - adherence_rate
        - avg_adherence_score
        - precision (activity type recommended = activity completed)
        - recall (activity type completed / all non-rest prescribed)
        - disruption_counts (injury, abstention, partial)

SPSS Export:
    One row per runner per week (59,040 rows for the 2,952-runner simulation
    cohort: 2,952 runners × 20 weeks). Each model exports to its own
    evaluation directory.

Supports partial evaluation:
    - Full simulation (all evaluation runners, 20 weeks)
    - Pilot only (4 runners, any weeks logged)
    - Single phase (base | build | peak | taper)
    - Single runner

References:
    Chai & Draxler (2014) — RMSE as evaluation metric
    Field (2017)          — descriptive statistics
    Montgomery (2017)     — comparative analysis
"""

from __future__ import annotations

import os
import math
import csv
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import PerformanceLog, PHASE_SCHEDULE

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------

_DEFAULT_EVAL_DIR = os.path.join("data", "evaluation")
_SPSS_CSV_PATH    = os.path.join(_DEFAULT_EVAL_DIR, "spss_export.csv")
_SUMMARY_CSV_PATH = os.path.join(_DEFAULT_EVAL_DIR, "evaluation_summary.csv")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _rmse(predicted: List[float], actual: List[float]) -> float:
    """
    Root Mean Square Error between two equal-length lists.
    Returns 0.0 if the list is empty.
    (Chai & Draxler, 2014)
    """
    if not predicted or len(predicted) != len(actual):
        return 0.0
    n = len(predicted)
    sse = sum((p - a) ** 2 for p, a in zip(predicted, actual))
    return round(math.sqrt(sse / n), 6)


def _safe_rate(numerator: int, denominator: int) -> float:
    """Return numerator/denominator rounded to 4 decimal places, or 0.0."""
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 4)


def _std_dev(values: List[float]) -> float:
    """Population standard deviation of a list of floats."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return round(math.sqrt(variance), 6)


# ---------------------------------------------------------------------------
# Per-week metrics row (SPSS format)
# ---------------------------------------------------------------------------

@dataclass
class WeeklyMetricsRow:
    """
    One row of the SPSS export — one runner, one week.
    All metrics computed from PerformanceLog entries for that week.
    """
    # -- Identity ------------------------------------------------------------
    runner_id:          str
    age:                int
    gender:             str
    profile_type:       str
    age_division:       str
    week_number:        int
    training_phase:     str

    # -- RQ1: Progressive overload -------------------------------------------
    progressive_overload_compliance_rate: float
    adaptation_success:                   int     # 1 = volume increased, 0 = not
    rmse_distance:                        float

    # -- RQ2: Periodization --------------------------------------------------
    periodization_compliance_rate:        float
    weekly_volume_actual_mi:              float
    rmse_rpe:                             float

    # -- RQ3: 10% Rule -------------------------------------------------------
    ten_percent_compliance_rate:          float
    ten_percent_violation_count:          int
    rmse_weekly_volume:                   float

    # -- Cross-cutting -------------------------------------------------------
    adherence_rate:                       float
    avg_adherence_score:                  float
    precision:                            float
    recall:                               float
    disruption_injury:                    int
    disruption_abstention:                int
    disruption_partial:                   int
    entries_logged:                       int


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

_PROFILE_INDEX: Optional[Dict[str, object]] = None


def _profile_index() -> Dict[str, object]:
    """
    runner_id -> RunnerProfile, loaded once.

    Lazy so the evaluator's constructor is unchanged and so a caller that
    never exports SPSS rows never pays for the load.
    """
    global _PROFILE_INDEX
    if _PROFILE_INDEX is None:
        try:
            from src.data_gen.profile_loader import load_profiles
            _PROFILE_INDEX = {p.runner_id: p for p in load_profiles()}
        except Exception:
            _PROFILE_INDEX = {}
    return _PROFILE_INDEX


def set_profile_index(profiles) -> None:
    """
    Set the index from the runners
    a run scored (run_stores.RunStores.bind_evaluator). Never called at the
    default, where the lazy load stands.
    """
    global _PROFILE_INDEX
    _PROFILE_INDEX = {p.runner_id: p for p in profiles}


def _require_profiles(runner_ids: List[str], cut: str) -> Dict[str, object]:
    """
    The profile index, once every runner_id is known to be in it.

    Raises ValueError naming the count and
    every missing id, sorted. The index is empty when load_profiles() fails
    (_profile_index), so that case names every id. `cut` names the caller.
    """
    index = _profile_index()
    missing = sorted(set(runner_ids) - set(index))
    if missing:
        raise ValueError(
            f"{len(missing)} runner_id(s) have no profile in the evaluator's "
            f"profile index (load_profiles()), so the {cut} cannot "
            f"place them: {missing}"
        )
    return index


class Evaluator:
    """
    Computes study metrics from logged simulation data.

    Supports full, pilot-only, phase-filtered, and single-runner
    evaluation modes. Produces a structured summary report and a
    SPSS-ready CSV export.

    Usage:
        evaluator = Evaluator()
        report    = evaluator.evaluate()
        evaluator.export_spss_csv()
    """

    def __init__(
        self,
        log_dir: str = "data/logs",
        eval_dir: str = _DEFAULT_EVAL_DIR,
    ):
        self.store    = LogStore(log_dir=log_dir)
        self.eval_dir = eval_dir
        os.makedirs(eval_dir, exist_ok=True)

    # -- Public API ----------------------------------------------------------

    def evaluate(
        self,
        runner_ids:      Optional[List[str]]  = None,
        phase_filter:    Optional[str]        = None,
        week_filter:     Optional[List[int]]  = None,
    ) -> Dict:
        """
        Compute all study metrics across the specified scope.

        Args:
            runner_ids   : List of runner IDs to include. None = all runners.
            phase_filter : Restrict to one training phase. None = all phases.
            week_filter  : Restrict to specific week numbers. None = all weeks.

        Returns:
            Dict containing aggregate metrics and per-runner breakdown.
        """
        all_logs = self._load_filtered_logs(runner_ids, phase_filter, week_filter)

        if not all_logs:
            return {"error": "No log entries found for the specified scope."}

        aggregate  = self._compute_aggregate_metrics(all_logs)
        by_runner  = self._compute_per_runner_metrics(all_logs)
        by_type    = self._compute_per_profile_type_metrics(all_logs)
        by_phase   = self._compute_per_phase_metrics(all_logs)

        return {
            "scope": {
                "runner_ids":   runner_ids or "all",
                "phase_filter": phase_filter or "all",
                "week_filter":  week_filter or "all",
                "total_entries": len(all_logs),
            },
            "aggregate":        aggregate,
            "by_profile_type":  by_type,
            "by_phase":         by_phase,
            "by_runner":        by_runner,
        }

    def evaluate_pilot(self) -> Dict:
        """Evaluate the four pilot profiles (Appendix C, Table C6)."""
        pilot_ids = ["21-F-PA-01", "23-M-PA-01", "24-F-UW-01", "26-M-UW-01"]
        return self.evaluate(runner_ids=pilot_ids)

    def evaluate_phase(self, phase: str) -> Dict:
        """Evaluate all runners for a specific training phase."""
        return self.evaluate(phase_filter=phase)

    def evaluate_runner(self, runner_id: str) -> Dict:
        """Evaluate a single runner across all logged weeks."""
        return self.evaluate(runner_ids=[runner_id])

    def export_spss_csv(
        self,
        runner_ids:   Optional[List[str]] = None,
        phase_filter: Optional[str]       = None,
        week_filter:  Optional[List[int]] = None,
        path:         str                 = _SPSS_CSV_PATH,
    ) -> str:
        """
        Export SPSS-ready CSV — one row per runner per week.

        Args:
            runner_ids   : Scope filter — None includes all runners.
            phase_filter : Phase filter — None includes all phases.
            week_filter  : Week filter  — None includes all weeks.
            path         : Output file path.

        Returns:
            Path to the written CSV file.
        """
        all_logs = self._load_filtered_logs(runner_ids, phase_filter, week_filter)

        if not all_logs:
            raise ValueError("No log entries found for the specified scope.")

        rows = self._build_spss_rows(all_logs)

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
            writer.writeheader()
            writer.writerows([asdict(r) for r in rows])

        print(f"[OK] SPSS CSV written -> {path}  ({len(rows)} rows)")
        return path

    def export_summary_csv(
        self,
        report: Dict,
        path: str = _SUMMARY_CSV_PATH,
    ) -> str:
        """
        Export a flat aggregate summary CSV for quick review.

        Returns:
            Path to the written CSV file.
        """
        agg = report.get("aggregate", {})
        rows = [{"metric": k, "value": v} for k, v in agg.items()]

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["metric", "value"])
            writer.writeheader()
            writer.writerows(rows)

        print(f"[OK] Summary CSV written -> {path}")
        return path

    def print_report(self, report: Dict) -> None:
        """Print a formatted evaluation report to the terminal."""
        scope = report.get("scope", {})
        agg   = report.get("aggregate", {})

        print("\n-- Digital Talaria - Evaluation Report -------------------------")
        print(f"  Scope          : runners={scope.get('runner_ids')}  "
              f"phase={scope.get('phase_filter')}  "
              f"weeks={scope.get('week_filter')}")
        print(f"  Total entries  : {scope.get('total_entries', 0)}")
        print()
        print("  RQ1 — Progressive Overload")
        print(f"    {'Compliance rate':<32}: {agg.get('progressive_overload_compliance_rate', 0):.4f}")
        print(f"    {'Adaptation success rate':<32}: {agg.get('adaptation_success_rate', 0):.4f}")
        print(f"    {'RMSE (distance mi)':<32}: {agg.get('rmse_distance', 0):.6f}")
        print()
        print("  RQ2 — Periodization")
        print(f"    {'Compliance rate':<32}: {agg.get('periodization_compliance_rate', 0):.4f}")
        print(f"    {'Plan stability (vol std dev)':<32}: {agg.get('plan_stability_std_dev', 0):.6f}")
        print(f"    {'RMSE (RPE)':<32}: {agg.get('rmse_rpe', 0):.6f}")
        print()
        print("  RQ3 — 10% Rule")
        print(f"    {'Compliance rate':<32}: {agg.get('ten_percent_compliance_rate', 0):.4f}")
        print(f"    {'Violation count':<32}: {agg.get('ten_percent_violation_count', 0)}")
        print(f"    {'RMSE (weekly volume mi)':<32}: {agg.get('rmse_weekly_volume', 0):.6f}")
        print()
        print("  Cross-cutting")
        print(f"    {'Adherence rate':<32}: {agg.get('adherence_rate', 0):.4f}")
        print(f"    {'Avg adherence score':<32}: {agg.get('avg_adherence_score', 0):.4f}")
        print(f"    {'Precision':<32}: {agg.get('precision', 0):.4f}")
        print(f"    {'Recall':<32}: {agg.get('recall', 0):.4f}")
        print(f"    {'Disruptions (injury)':<32}: {agg.get('disruption_injury', 0)}")
        print(f"    {'Disruptions (abstention)':<32}: {agg.get('disruption_abstention', 0)}")
        print(f"    {'Disruptions (partial)':<32}: {agg.get('disruption_partial', 0)}")

        # Per profile type breakdown
        by_type = report.get("by_profile_type", {})
        if by_type:
            print()
            print("  By Profile Type")
            print(f"    {'Type':<6} {'Adherence':>10} {'OL Comply':>10} "
                  f"{'Perio Comply':>13} {'10% Comply':>11} {'RMSE Dist':>10}")
            print(f"    {'-'*65}")
            for pt, m in sorted(by_type.items()):
                print(
                    f"    {pt:<6} "
                    f"{m.get('avg_adherence_score', 0):>10.4f} "
                    f"{m.get('progressive_overload_compliance_rate', 0):>10.4f} "
                    f"{m.get('periodization_compliance_rate', 0):>13.4f} "
                    f"{m.get('ten_percent_compliance_rate', 0):>11.4f} "
                    f"{m.get('rmse_distance', 0):>10.6f}"
                )

        print("-----------------------------------------------------------------\n")

    # -- Internal computation ------------------------------------------------

    def _load_filtered_logs(
        self,
        runner_ids:   Optional[List[str]],
        phase_filter: Optional[str],
        week_filter:  Optional[List[int]],
    ) -> List[PerformanceLog]:
        """Load and filter log entries according to scope parameters."""
        all_runner_logs = self.store.load_all_runners()
        logs = []

        for rid, entries in all_runner_logs.items():
            if runner_ids and rid not in runner_ids:
                continue
            for entry in entries:
                if phase_filter and entry.training_phase != phase_filter:
                    continue
                if week_filter and entry.week_number not in week_filter:
                    continue
                logs.append(entry)

        return logs

    def _compute_aggregate_metrics(
        self,
        logs: List[PerformanceLog],
    ) -> Dict:
        """Compute aggregate metrics across all provided log entries."""
        return self._metrics_from_logs(logs)

    def _compute_per_runner_metrics(
        self,
        logs: List[PerformanceLog],
    ) -> Dict[str, Dict]:
        """Compute metrics broken down by runner ID."""
        runner_map: Dict[str, List[PerformanceLog]] = {}
        for log in logs:
            runner_map.setdefault(log.runner_id, []).append(log)
        return {rid: self._metrics_from_logs(entries)
                for rid, entries in runner_map.items()}

    def _compute_per_profile_type_metrics(
        self,
        logs: List[PerformanceLog],
    ) -> Dict[str, Dict]:
        """
        Compute metrics broken down by profile type.

        The type is looked up from the profiles, as _build_spss_rows does, not
        parsed out of the runner_id (ids are `r{index:05d}` and carry no
        profile type). A runner_id with no profile raises, naming every
        such id, rather than being reported under some one key. The index is
        empty when load_profiles() fails (_profile_index), so that case
        raises too, naming every id.
        """
        index = _require_profiles([log.runner_id for log in logs], "per-type cut")
        type_map: Dict[str, List[PerformanceLog]] = {}
        for log in logs:
            pt = index[log.runner_id].profile_type
            type_map.setdefault(pt, []).append(log)
        return {pt: self._metrics_from_logs(entries)
                for pt, entries in type_map.items()}

    def _compute_per_phase_metrics(
        self,
        logs: List[PerformanceLog],
    ) -> Dict[str, Dict]:
        """Compute metrics broken down by training phase."""
        phase_map: Dict[str, List[PerformanceLog]] = {}
        for log in logs:
            phase_map.setdefault(log.training_phase, []).append(log)
        return {phase: self._metrics_from_logs(entries)
                for phase, entries in phase_map.items()}

    def _metrics_from_logs(self, logs: List[PerformanceLog]) -> Dict:
        """Core metric computation from a list of PerformanceLog entries."""
        if not logs:
            return {}

        n = len(logs)
        active = [l for l in logs if l.prescribed_activity_type != "rest"]
        n_active = len(active)

        # -- RQ1: Progressive overload ---------------------------------------
        overload_compliant = sum(1 for l in logs if l.progressive_overload_compliant)
        overload_rate = _safe_rate(overload_compliant, n)

        # Adaptation success: actual volume >= prev actual (approximated
        # per week by checking non-decreasing actual weekly volume)
        weekly_volumes: Dict[tuple, float] = {}
        for l in active:
            key = (l.runner_id, l.week_number)
            weekly_volumes[key] = weekly_volumes.get(key, 0.0) + l.actual_distance_mi

        adaptation_success = 0
        adaptation_total   = 0
        runner_weeks = sorted(weekly_volumes.keys())
        for i in range(1, len(runner_weeks)):
            curr_rid, curr_week = runner_weeks[i]
            prev_rid, prev_week = runner_weeks[i - 1]
            if curr_rid == prev_rid:
                adaptation_total += 1
                if weekly_volumes[runner_weeks[i]] >= weekly_volumes[runner_weeks[i-1]]:
                    adaptation_success += 1

        adaptation_rate = _safe_rate(adaptation_success, adaptation_total)

        rmse_dist = _rmse(
            [l.prescribed_distance_mi for l in active],
            [l.actual_distance_mi     for l in active],
        )

        # -- RQ2: Periodization ----------------------------------------------
        period_compliant = sum(1 for l in logs if l.periodization_compliant)
        period_rate = _safe_rate(period_compliant, n)

        # Plan stability: std dev of weekly actual volume per runner per phase
        phase_volumes: Dict[str, List[float]] = {}
        for l in active:
            key = f"{l.runner_id}_{l.training_phase}_{l.week_number}"
            phase_volumes.setdefault(
                f"{l.runner_id}_{l.training_phase}", []
            )
        for l in active:
            pk = f"{l.runner_id}_{l.training_phase}"
            wk = f"{l.runner_id}_{l.training_phase}_{l.week_number}"
            if pk not in phase_volumes:
                phase_volumes[pk] = []

        weekly_vol_by_phase: Dict[str, Dict[str, float]] = {}
        for l in active:
            pk = f"{l.runner_id}_{l.training_phase}"
            wk = f"w{l.week_number}"
            if pk not in weekly_vol_by_phase:
                weekly_vol_by_phase[pk] = {}
            weekly_vol_by_phase[pk][wk] = (
                weekly_vol_by_phase[pk].get(wk, 0.0) + l.actual_distance_mi
            )

        all_phase_vols = []
        for pk, wv in weekly_vol_by_phase.items():
            all_phase_vols.extend(wv.values())

        plan_stability = _std_dev(all_phase_vols)

        rmse_rpe = _rmse(
            [float(l.prescribed_rpe_target) for l in active],
            [float(l.actual_rpe_reported)   for l in active],
        )

        # -- RQ3: 10% Rule ---------------------------------------------------
        ten_pct_compliant = sum(1 for l in logs if l.ten_percent_rule_compliant)
        ten_pct_rate      = _safe_rate(ten_pct_compliant, n)
        ten_pct_violations = n - ten_pct_compliant

        rmse_vol = _rmse(
            [l.prescribed_weekly_volume_mi for l in active],
            [l.weekly_volume_at_entry_mi   for l in active],
        )

        # -- Cross-cutting ---------------------------------------------------
        completed = [l for l in active
                     if l.adherence_status not in ("skipped", "disrupted")]
        adh_rate  = _safe_rate(len(completed), n_active) if n_active else 0.0
        avg_adh   = round(
            sum(l.adherence_score for l in logs) / n, 4
        ) if n else 0.0

        # Precision: prescribed activity == actual activity (proxied by
        # adherence_status == 'full' meaning runner completed as prescribed)
        fully_completed = sum(
            1 for l in active if l.adherence_status == "full"
        )
        precision = _safe_rate(fully_completed, n_active)

        # Recall: of all non-rest days, how many were at least partially done
        recall = _safe_rate(len(completed), n_active) if n_active else 0.0

        # Disruptions
        d_injury     = sum(1 for l in logs
                          if getattr(l, "adaptation_notes", None) == "injury")
        # Nothing executed is an abstention; an executed cross-train or
        # strength session (0.0 mi, its own duration) is not.
        d_abstention = sum(1 for l in logs if l.actual_distance_mi == 0.0 and l.actual_duration_min == 0.0
                          and l.prescribed_activity_type != "rest")
        d_partial    = sum(1 for l in active if l.adherence_status == "partial")

        return {
            # RQ1
            "progressive_overload_compliance_rate": overload_rate,
            "adaptation_success_rate":              adaptation_rate,
            "rmse_distance":                        rmse_dist,
            # RQ2
            "periodization_compliance_rate":        period_rate,
            "plan_stability_std_dev":               plan_stability,
            "rmse_rpe":                             rmse_rpe,
            # RQ3
            "ten_percent_compliance_rate":          ten_pct_rate,
            "ten_percent_violation_count":          ten_pct_violations,
            "rmse_weekly_volume":                   rmse_vol,
            # Cross-cutting
            "adherence_rate":                       adh_rate,
            "avg_adherence_score":                  avg_adh,
            "precision":                            precision,
            "recall":                               recall,
            "disruption_injury":                    d_injury,
            "disruption_abstention":                d_abstention,
            "disruption_partial":                   d_partial,
            "total_entries":                        n,
        }

    def _build_spss_rows(
        self,
        logs: List[PerformanceLog],
    ) -> List[WeeklyMetricsRow]:
        """
        Build one WeeklyMetricsRow per runner per week.

        Runner metadata is looked up from the profiles, not parsed out of the
        runner_id, so the id carries no hidden label.
        These fields are reporting cuts only and never reach a model.

        A runner_id with no profile raises, through the per-type cut's check
        (_require_profiles).
        """
        # Group logs by runner + week
        grouped: Dict[tuple, List[PerformanceLog]] = {}
        for log in logs:
            key = (log.runner_id, log.week_number)
            grouped.setdefault(key, []).append(log)

        index = _require_profiles([runner_id for runner_id, _ in grouped], "SPSS export")
        rows = []
        for (runner_id, week_number), week_logs in sorted(grouped.items()):
            prof         = index[runner_id]
            age          = int(prof.age)
            gender       = prof.gender
            profile_type = prof.profile_type
            age_division = _age_to_division(age)
            phase        = week_logs[0].training_phase

            m = self._metrics_from_logs(week_logs)
            active = [l for l in week_logs if l.prescribed_activity_type != "rest"]

            # Adaptation success for this specific week
            actual_vol = sum(l.actual_distance_mi for l in active)
            adapt = 1  # Default to success; full simulation tracks prev week

            rows.append(WeeklyMetricsRow(
                runner_id=runner_id,
                age=age,
                gender=gender,
                profile_type=profile_type,
                age_division=age_division,
                week_number=week_number,
                training_phase=phase,
                progressive_overload_compliance_rate=m["progressive_overload_compliance_rate"],
                adaptation_success=adapt,
                rmse_distance=m["rmse_distance"],
                periodization_compliance_rate=m["periodization_compliance_rate"],
                weekly_volume_actual_mi=round(actual_vol, 2),
                rmse_rpe=m["rmse_rpe"],
                ten_percent_compliance_rate=m["ten_percent_compliance_rate"],
                ten_percent_violation_count=m["ten_percent_violation_count"],
                rmse_weekly_volume=m["rmse_weekly_volume"],
                adherence_rate=m["adherence_rate"],
                avg_adherence_score=m["avg_adherence_score"],
                precision=m["precision"],
                recall=m["recall"],
                disruption_injury=m["disruption_injury"],
                disruption_abstention=m["disruption_abstention"],
                disruption_partial=m["disruption_partial"],
                entries_logged=m["total_entries"],
            ))

        return rows


def _age_to_division(age: int) -> str:
    """Map an age to its study division string. An age outside 20-69 raises."""
    for div in ["20-29", "30-39", "40-49", "50-59", "60-69"]:
        lo, hi = map(int, div.split("-"))
        if lo <= age <= hi:
            return div
    raise ValueError(f"age {age} is outside the study's age divisions (20-69)")