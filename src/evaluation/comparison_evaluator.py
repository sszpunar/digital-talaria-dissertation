"""
comparison_evaluator.py
-----------------------
Digital Talaria – Chapter 4 Cross-Model Comparison Evaluator
200-Runner Marathon Cohort Edition — 13-Model Comparison

Loads SPSS exports from all eleven simulation models, aligns them to
the common evaluation cohort, derives fitness tier
stratification, and produces the statistical comparison outputs
required for Chapter 4 of the dissertation.

Models compared (13 total):
    Baselines (5):
        logreg      — Logistic Regression
        xgb         — XGBoost
        sasrec      — SASRec (causal attention)
        transformer — Custom Transformer (bidirectional attention)
        two_tower   — Two-Tower Neural Network

    TFN Ablation Variants (8):
        TFN Ablation Variants (8):
        TFN-B               — Banister encoder only
        TFN-B-G             — + Graph encoder
        TFN-BG-C            — + Cross-attention scorer
        TFN-BGC-Uq          — + MC Dropout uncertainty quantification
        TFN-BGCUq-W         — + Wearable device integration
        TFN-BGCUqW-Mh       — + Multi-head cross-attention
        TFN-BGCUqWMh-Mt     — + Multi-task scoring
        TFN                 — All components (complete architecture)

Study design:
    All 13 models use the same simulation cohort (every runner outside
    the 48 held-out training runners). The XGBoost split log defines
    the canonical cohort — all other models use the same deterministic
    stratified split (8 runners per profile type held out).

Primary dependent variable:
    adherence_score — per-day adherence for each runner-week.

Stratification dimensions:
    1. profile_type   — PA, UW, OW, HS, SD
    2. training_phase — base, build, peak, taper
    3. fitness_tier   — low, mid, high (tertile split on composite score)

Statistical tests:
    Kruskal-Wallis H-test across all 13 models per stratification cell,
    followed by Dunn post-hoc pairwise comparisons with Bonferroni
    correction. Effect size: epsilon-squared (ε²).

Expected SPSS row counts:
    Per model  : one row per evaluation runner per week (evaluation runners × 20)
    Combined   : that, times the number of models loaded

Outputs:
    data/comparison/combined_spss.csv       — the aligned dataset (one row per model, runner and week)
    data/comparison/by_profile_type.csv     — mean adherence by model × type
    data/comparison/by_phase.csv            — mean adherence by model × phase
    data/comparison/by_fitness_tier.csv     — mean adherence by model × tier
    data/comparison/statistical_tests.csv   — Kruskal-Wallis + effect sizes
    data/comparison/pairwise_tests.csv      — Dunn post-hoc comparisons
    data/comparison/comparison_report.txt   — full narrative report

References:
    Kruskal & Wallis (1952)        — non-parametric one-way analysis
    Dunn (1964)                    — post-hoc pairwise comparisons
    Espírito-Santo & Daniel (2015) — epsilon-squared effect size
    Banister et al. (1975)         — TFN Banister encoder
    Kang & McAuley (2018)          — SASRec
    Vaswani et al. (2017)          — Transformer
    Chen & Guestrin (2016)         — XGBoost
    Covington et al. (2016)        — Two-Tower
"""

from __future__ import annotations

import os
import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.data_gen.profile_loader import load_profiles, require_profiles
from src.data_gen.profile_generator import RunnerProfile

# ---------------------------------------------------------------------------
# SPSS export paths — one per model
# ---------------------------------------------------------------------------

_SPSS_PATHS: Dict[str, str] = {
    # Baselines
    "logreg":      os.path.join("data", "logreg",      "evaluation", "spss_export.csv"),
    "xgb":         os.path.join("data", "xgb",         "evaluation", "spss_export.csv"),
    "sasrec":      os.path.join("data", "sasrec",       "evaluation", "spss_export.csv"),
    "transformer": os.path.join("data", "transformer",  "evaluation", "spss_export.csv"),
    "two_tower":   os.path.join("data", "two_tower",    "evaluation", "spss_export.csv"),
    # TFN ablation staircase (8 variants)
    "TFN-B":           os.path.join("data", "tfn", "TFN-B",           "evaluation", "spss_export.csv"),
    "TFN-B-G":         os.path.join("data", "tfn", "TFN-B-G",         "evaluation", "spss_export.csv"),
    "TFN-BG-C":        os.path.join("data", "tfn", "TFN-BG-C",        "evaluation", "spss_export.csv"),
    "TFN-BGC-Uq":      os.path.join("data", "tfn", "TFN-BGC-Uq",      "evaluation", "spss_export.csv"),
    "TFN-BGCUq-W":     os.path.join("data", "tfn", "TFN-BGCUq-W",     "evaluation", "spss_export.csv"),
    "TFN-BGCUqW-Mh":   os.path.join("data", "tfn", "TFN-BGCUqW-Mh",   "evaluation", "spss_export.csv"),
    "TFN-BGCUqWMh-Mt": os.path.join("data", "tfn", "TFN-BGCUqWMh-Mt", "evaluation", "spss_export.csv"),
    "TFN":             os.path.join("data", "tfn", "TFN",             "evaluation", "spss_export.csv"),
}

# Human-readable model labels for reports
MODEL_LABELS: Dict[str, str] = {
    "logreg":           "Logistic Regression",
    "xgb":              "XGBoost",
    "sasrec":           "SASRec",
    "transformer":      "Transformer",
    "two_tower":        "Two-Tower",
    "TFN-B":            "TFN-B",
    "TFN-B-G":          "TFN-B-G",
    "TFN-BG-C":         "TFN-BG-C",
    "TFN-BGC-Uq":       "TFN-BGC-Uq",
    "TFN-BGCUq-W":      "TFN-BGCUq-W",
    "TFN-BGCUqW-Mh":    "TFN-BGCUqW-Mh",
    "TFN-BGCUqWMh-Mt":  "TFN-BGCUqWMh-Mt",
    "TFN":              "TFN (Complete architecture)",
}

# Model ordering for consistent report output
MODEL_ORDER = [
    "logreg", "xgb", "sasrec", "transformer", "two_tower",
    "TFN-B", "TFN-B-G", "TFN-BG-C", "TFN-BGC-Uq",
    "TFN-BGCUq-W", "TFN-BGCUqW-Mh", "TFN-BGCUqWMh-Mt", "TFN",
]

# Split log used to derive the canonical simulation cohort
XGB_SPLIT_LOG = os.path.join("data", "xgb", "evaluation", "training_split.txt")
XGB_SPSS      = _SPSS_PATHS["xgb"]

# Output directory
OUTPUT_DIR    = os.path.join("data", "comparison")
COMBINED_PATH = os.path.join(OUTPUT_DIR, "combined_spss.csv")
BY_TYPE_PATH  = os.path.join(OUTPUT_DIR, "by_profile_type.csv")
BY_PHASE_PATH = os.path.join(OUTPUT_DIR, "by_phase.csv")
BY_TIER_PATH  = os.path.join(OUTPUT_DIR, "by_fitness_tier.csv")
STATS_PATH    = os.path.join(OUTPUT_DIR, "statistical_tests.csv")
PAIRWISE_PATH = os.path.join(OUTPUT_DIR, "pairwise_tests.csv")
REPORT_PATH   = os.path.join(OUTPUT_DIR, "comparison_report.txt")

FITNESS_TIERS = ["low", "mid", "high"]


# ---------------------------------------------------------------------------
# Fitness tier derivation
# ---------------------------------------------------------------------------

def _derive_fitness_tiers(profiles: List[RunnerProfile]) -> Dict[str, str]:
    """
    Derive fitness tier (low, mid, high) for each runner via composite
    score = normalized(vo2_proxy) + normalized(weekly_mileage_baseline_mi)
            + normalized(training_age_years). Tertile split.
    """
    def _minmax(vals: List[float]) -> List[float]:
        lo, hi = min(vals), max(vals)
        span   = hi - lo or 1.0
        return [(v - lo) / span for v in vals]

    norm_vo2   = _minmax([p.vo2_proxy                 for p in profiles])
    norm_miles = _minmax([p.weekly_mileage_baseline_mi for p in profiles])
    norm_ages  = _minmax([p.training_age_years         for p in profiles])

    scores        = [norm_vo2[i] + norm_miles[i] + norm_ages[i]
                     for i in range(len(profiles))]
    sorted_scores = sorted(scores)
    n             = len(sorted_scores)
    t1            = sorted_scores[n // 3]
    t2            = sorted_scores[(2 * n) // 3]

    tiers: Dict[str, str] = {}
    for i, p in enumerate(profiles):
        if scores[i] <= t1:
            tiers[p.runner_id] = "low"
        elif scores[i] <= t2:
            tiers[p.runner_id] = "mid"
        else:
            tiers[p.runner_id] = "high"
    return tiers


# ---------------------------------------------------------------------------
# Simulation cohort loader
# ---------------------------------------------------------------------------

def _load_simulation_runner_ids(split_log_path: str) -> List[str]:
    """
    Parse the XGBoost training split log to derive the
    simulation cohort. Falls back to reading unique runner_ids from
    the XGBoost SPSS export if the split log is not available.
    """
    if not os.path.exists(split_log_path):
        print(f"  [Warning] Split log not found. Deriving cohort from XGB SPSS.")
        seen: set = set()
        with open(XGB_SPSS, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add(row["runner_id"])
        return sorted(seen)

    runner_ids = []
    in_sim = False

    with open(split_log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "Simulation runners" in line:
                in_sim = True
                continue
            if not in_sim:
                continue
            if not line or line.startswith("=") or line.startswith("-"):
                continue
            parts = line.split()
            if parts:
                runner_ids.append(parts[0])

    return runner_ids


# ---------------------------------------------------------------------------
# SPSS loader
# ---------------------------------------------------------------------------

def _load_spss(
    path:       str,
    model_name: str,
    runner_ids: Optional[List[str]] = None,
) -> List[Dict]:
    """
    Load a SPSS export CSV and tag each row with the model name.
    Optionally filter to the simulation cohort.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"SPSS export not found at '{path}'. "
            f"Run the {model_name} simulation first."
        )

    filter_set = set(runner_ids) if runner_ids else None
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if filter_set and row["runner_id"] not in filter_set:
                continue
            row["model"] = model_name
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Statistical helpers (pure Python — no scipy dependency)
# ---------------------------------------------------------------------------

def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu  = _mean(values)
    var = sum((v - mu) ** 2 for v in values) / len(values)
    return math.sqrt(var)


def _rank_all(groups: List[List[float]]) -> List[List[float]]:
    """Assign average ranks across all groups for Kruskal-Wallis."""
    flat = [(v, g) for g, grp in enumerate(groups) for v in grp]
    flat.sort(key=lambda x: x[0])
    n = len(flat)
    ranks_flat = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j < n and flat[j][0] == flat[i][0]:
            j += 1
        avg = (i + j + 1) / 2.0
        for k in range(i, j):
            ranks_flat[k] = avg
        i = j
    group_ranks: List[List[float]] = [[] for _ in groups]
    for idx, (_, g) in enumerate(flat):
        group_ranks[g].append(ranks_flat[idx])
    return group_ranks


def _kruskal_wallis(groups: List[List[float]]) -> Tuple[float, int]:
    """Kruskal-Wallis H statistic."""
    group_ranks = _rank_all(groups)
    N           = sum(len(g) for g in groups)
    k           = len(groups)
    if N == 0:
        return 0.0, k - 1
    H = (12 / (N * (N + 1))) * sum(
        len(r) * (_mean(r) ** 2) for r in group_ranks
    ) - 3 * (N + 1)
    return H, k - 1


def _epsilon_squared(H: float, N: int, k: int) -> float:
    """Epsilon-squared effect size (Espírito-Santo & Daniel, 2015)."""
    denom = (N ** 2 - 1) / (N + 1)
    return (H - k + 1) / denom if denom > 0 else 0.0


def _normal_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def _chi2_p(H: float, df: int) -> float:
    """Approximate chi-squared p-value via Wilson-Hilferty."""
    if H <= 0 or df <= 0:
        return 1.0
    x  = H / df
    z  = (x ** (1/3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return max(0.0, 1.0 - _normal_cdf(z))


def _dunn_pairwise(
    groups:       List[List[float]],
    model_names:  List[str],
    bonferroni_n: int,
) -> List[Dict]:
    """
    Dunn post-hoc pairwise test with Bonferroni correction.
    Returns list of comparison dicts.
    """
    group_ranks = _rank_all(groups)
    N           = sum(len(g) for g in groups)
    results     = []

    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            ni, nj = len(groups[i]), len(groups[j])
            Ri     = _mean(group_ranks[i])
            Rj     = _mean(group_ranks[j])
            se     = math.sqrt(
                (N * (N + 1) / 12) * (1 / ni + 1 / nj)
            ) if ni > 0 and nj > 0 else 1.0
            z      = (Ri - Rj) / se if se > 0 else 0.0
            p_raw  = 2 * (1 - _normal_cdf(abs(z)))
            p_adj  = min(1.0, p_raw * bonferroni_n)
            results.append({
                "model_a":      model_names[i],
                "model_b":      model_names[j],
                "mean_rank_a":  round(Ri, 4),
                "mean_rank_b":  round(Rj, 4),
                "z_statistic":  round(z, 4),
                "p_raw":        round(p_raw, 6),
                "p_bonferroni": round(p_adj, 6),
                "significant":  p_adj < 0.05,
            })
    return results


# ---------------------------------------------------------------------------
# Aggregate helpers
# ---------------------------------------------------------------------------

def _adherence_scores(rows: List[Dict]) -> List[float]:
    # SPSS export is one row per runner per week — read avg_adherence_score.
    # Falls back to adherence_score for any per-day exports.
    scores = []
    for r in rows:
        try:
            val = r.get("avg_adherence_score") or r.get("adherence_score")
            if val is not None:
                scores.append(float(val))
        except (KeyError, ValueError):
            pass
    return scores


def _group_by(rows: List[Dict], key: str) -> Dict[str, List[Dict]]:
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return dict(groups)


def _mean_adherence_by_model(
    all_rows:    List[Dict],
    model_order: List[str],
) -> Dict[str, float]:
    by_model = _group_by(all_rows, "model")
    return {
        m: round(_mean(_adherence_scores(by_model.get(m, []))), 4)
        for m in model_order
    }


# ---------------------------------------------------------------------------
# Comparison evaluator
# ---------------------------------------------------------------------------

_PROFILE_TYPES = ("PA", "UW", "OW", "HS", "SD", "NM")   # Step 6's buckets


def _enrich_rows(
    rows:          List[Dict],
    profile_map:   Dict[str, RunnerProfile],
    fitness_tiers: Dict[str, str],
) -> None:
    """
    Step 4: re-attach fitness tier, age division and gender from the
    profiles, in place. A row whose runner_id has no
    profile raises, and so does a row whose profile_type or fitness tier is
    outside the buckets Steps 6 and 8 read, each naming the count and the
    ids.
    """
    require_profiles((r["runner_id"] for r in rows), profile_map,
                     "load_profiles() (comparison_evaluator)")
    for row in rows:
        rid     = row["runner_id"]
        profile = profile_map[rid]
        row["fitness_tier"]  = fitness_tiers[rid]
        row["age_division"]  = profile.age_division
        row["gender"]        = profile.gender
    for key, labels in (("profile_type", _PROFILE_TYPES), ("fitness_tier", FITNESS_TIERS)):
        bad = sorted({r["runner_id"] for r in rows if r.get(key) not in labels})
        if bad:
            raise ValueError(f"{len(bad)} runner_id(s) have a {key} outside {list(labels)}, so no "
                             f"bucket would read them: {bad}")


class ComparisonEvaluator:
    """
    Cross-model adherence comparison evaluator for Digital Talaria.

    Loads SPSS exports from all 13 models, aligns them to the common
    evaluation cohort, derives fitness tier stratification,
    and produces statistical comparison outputs for Chapter 4.

    Usage:
        evaluator = ComparisonEvaluator()
        report    = evaluator.run()
    """

    def __init__(self) -> None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def run(
        self,
        models: Optional[List[str]] = None,
        skip_missing: bool = True,
    ) -> Dict:
        """
        Execute the full cross-model comparison pipeline.

        Args:
            models:       List of model keys to include. None = all 13.
            skip_missing: If True, skip models whose SPSS export is missing
                          rather than raising an error. Useful during
                          incremental simulation runs.

        Returns:
            Dict with all comparison results and statistical tests.
        """
        models = models or MODEL_ORDER

        print("\n" + "=" * 70)
        print("  Digital Talaria — 13-Model Cross-Model Comparison Evaluator")
        print("=" * 70 + "\n")

        # Step 1 — Profiles and fitness tiers
        profiles      = load_profiles()
        fitness_tiers = _derive_fitness_tiers(profiles)
        profile_map   = {p.runner_id: p for p in profiles}
        print(f"  Profiles loaded    : {len(profiles)}")

        tier_counts: Dict[str, int] = defaultdict(int)
        for t in fitness_tiers.values():
            tier_counts[t] += 1
        for tier in FITNESS_TIERS:
            print(f"  Fitness tier {tier:<4}  : {tier_counts[tier]} runners")

        # Step 2 — Simulation cohort (the evaluation runners)
        simulation_ids = _load_simulation_runner_ids(XGB_SPLIT_LOG)
        print(f"\n  Simulation cohort  : {len(simulation_ids)} runners")

        # Step 3 — Load SPSS exports
        all_rows: List[Dict] = []
        loaded_models:  List[str] = []
        missing_models: List[str] = []

        for model in models:
            path = _SPSS_PATHS.get(model, "")
            if not os.path.exists(path):
                if skip_missing:
                    print(f"  [Skip] {model:<20} — SPSS not found at {path}")
                    missing_models.append(model)
                    continue
                else:
                    raise FileNotFoundError(
                        f"SPSS export not found for '{model}' at '{path}'. "
                        f"Run the simulation first."
                    )
            rows = _load_spss(path, model, simulation_ids)
            all_rows.extend(rows)
            loaded_models.append(model)
            print(f"  [OK]   {model:<20} — {len(rows):>6} rows loaded")

        if missing_models:
            print(f"\n  Missing models     : {missing_models}")
        print(f"\n  Total rows loaded  : {len(all_rows)}")

        if not all_rows:
            print("  No data to compare. Run simulations first.")
            return {"error": "No SPSS exports found."}

        # Step 4 — Enrich rows with profile metadata (raises on a missing profile)
        _enrich_rows(all_rows, profile_map, fitness_tiers)

        # Step 5 — Compute aggregate statistics
        by_model   = _group_by(all_rows, "model")
        by_type    = _group_by(all_rows, "profile_type")
        by_phase   = _group_by(all_rows, "training_phase")
        by_tier    = _group_by(all_rows, "fitness_tier")

        aggregate: Dict[str, float] = {
            m: round(_mean(_adherence_scores(by_model.get(m, []))), 4)
            for m in loaded_models
        }
        print(f"\n  Aggregate adherence by model:")
        for m, score in aggregate.items():
            print(f"    {MODEL_LABELS.get(m, m):<25} : {score:.4f}")

        # Step 6 — By profile type
        type_results: Dict[str, Dict[str, float]] = {}
        for pt in ["PA", "UW", "OW", "HS", "SD", "NM"]:
            type_rows = [r for r in all_rows if r.get("profile_type") == pt]
            type_by_model = _group_by(type_rows, "model")
            type_results[pt] = {
                m: round(_mean(_adherence_scores(type_by_model.get(m, []))), 4)
                for m in loaded_models
            }

        # Step 7 — By phase
        phase_results: Dict[str, Dict[str, float]] = {}
        for phase in ["base", "build", "peak", "taper"]:
            phase_rows = [r for r in all_rows if r.get("training_phase") == phase]
            phase_by_model = _group_by(phase_rows, "model")
            phase_results[phase] = {
                m: round(_mean(_adherence_scores(phase_by_model.get(m, []))), 4)
                for m in loaded_models
            }

        # Step 8 — By fitness tier
        tier_results: Dict[str, Dict[str, float]] = {}
        for tier in FITNESS_TIERS:
            tier_rows = [r for r in all_rows if r.get("fitness_tier") == tier]
            tier_by_model = _group_by(tier_rows, "model")
            tier_results[tier] = {
                m: round(_mean(_adherence_scores(tier_by_model.get(m, []))), 4)
                for m in loaded_models
            }

        # Step 9 — Kruskal-Wallis across all loaded models
        kw_groups  = [_adherence_scores(by_model.get(m, [])) for m in loaded_models]
        N_total    = sum(len(g) for g in kw_groups)
        H, df      = _kruskal_wallis(kw_groups)
        p_val      = _chi2_p(H, df)
        eps2       = _epsilon_squared(H, N_total, len(loaded_models))

        print(f"\n  Kruskal-Wallis     : H={H:.4f}  df={df}  p={p_val:.6f}  ε²={eps2:.4f}")

        # Step 10 — Dunn pairwise
        n_pairs    = len(loaded_models) * (len(loaded_models) - 1) // 2
        pairwise   = _dunn_pairwise(kw_groups, loaded_models, bonferroni_n=n_pairs)
        sig_pairs  = [p for p in pairwise if p["significant"]]
        print(f"  Significant pairs  : {len(sig_pairs)} / {len(pairwise)}")

        # Step 11 — Export outputs
        self._export_combined_spss(all_rows, loaded_models)
        self._export_by_type(type_results, loaded_models)
        self._export_by_phase(phase_results, loaded_models)
        self._export_by_tier(tier_results, loaded_models)
        self._export_stats(H, df, p_val, eps2, loaded_models, N_total)
        self._export_pairwise(pairwise)
        self._write_report(
            loaded_models, missing_models, aggregate,
            type_results, phase_results, tier_results,
            H, df, p_val, eps2, pairwise, len(simulation_ids),
        )

        return {
            "loaded_models":  loaded_models,
            "missing_models": missing_models,
            "aggregate":      aggregate,
            "by_profile_type": type_results,
            "by_phase":       phase_results,
            "by_fitness_tier": tier_results,
            "kruskal_wallis": {
                "H": H, "df": df, "p": p_val, "epsilon_squared": eps2,
            },
            "pairwise":       pairwise,
            "n_rows":         len(all_rows),
        }

    # -- Export helpers ------------------------------------------------------

    def _export_combined_spss(self, rows: List[Dict], models: List[str]) -> None:
        if not rows:
            return
        fieldnames = ["model"] + [k for k in rows[0].keys() if k != "model"]
        with open(COMBINED_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames,
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"  [OK] Combined SPSS  -> {COMBINED_PATH}  ({len(rows)} rows)")

    def _export_by_type(
        self,
        results: Dict[str, Dict[str, float]],
        models:  List[str],
    ) -> None:
        with open(BY_TYPE_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["profile_type"] + models)
            writer.writeheader()
            for pt in ["PA", "UW", "OW", "HS", "SD", "NM"]:
                if pt in results:
                    writer.writerow({"profile_type": pt, **results[pt]})
        print(f"  [OK] By type        -> {BY_TYPE_PATH}")

    def _export_by_phase(
        self,
        results: Dict[str, Dict[str, float]],
        models:  List[str],
    ) -> None:
        with open(BY_PHASE_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["training_phase"] + models)
            writer.writeheader()
            for phase in ["base", "build", "peak", "taper"]:
                if phase in results:
                    writer.writerow({"training_phase": phase, **results[phase]})
        print(f"  [OK] By phase       -> {BY_PHASE_PATH}")

    def _export_by_tier(
        self,
        results: Dict[str, Dict[str, float]],
        models:  List[str],
    ) -> None:
        with open(BY_TIER_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["fitness_tier"] + models)
            writer.writeheader()
            for tier in FITNESS_TIERS:
                if tier in results:
                    writer.writerow({"fitness_tier": tier, **results[tier]})
        print(f"  [OK] By tier        -> {BY_TIER_PATH}")

    def _export_stats(
        self,
        H:       float,
        df:      int,
        p:       float,
        eps2:    float,
        models:  List[str],
        N:       int,
    ) -> None:
        with open(STATS_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["test", "H", "df", "p_value",
                               "epsilon_squared", "n_models", "N_total"]
            )
            writer.writeheader()
            writer.writerow({
                "test":            "Kruskal-Wallis",
                "H":               round(H, 4),
                "df":              df,
                "p_value":         round(p, 6),
                "epsilon_squared": round(eps2, 4),
                "n_models":        len(models),
                "N_total":         N,
            })
        print(f"  [OK] Stats          -> {STATS_PATH}")

    def _export_pairwise(self, pairwise: List[Dict]) -> None:
        if not pairwise:
            return
        fieldnames = list(pairwise[0].keys())
        with open(PAIRWISE_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(pairwise)
        print(f"  [OK] Pairwise       -> {PAIRWISE_PATH}")

    def _write_report(
        self,
        loaded_models:  List[str],
        missing_models: List[str],
        aggregate:      Dict[str, float],
        by_type:        Dict[str, Dict[str, float]],
        by_phase:       Dict[str, Dict[str, float]],
        by_tier:        Dict[str, Dict[str, float]],
        H:              float,
        df:             int,
        p_val:          float,
        eps2:           float,
        pairwise:       List[Dict],
        n_runners:      int,
    ) -> None:
        lines = [
            "=" * 70,
            "  DIGITAL TALARIA — 13-Model Cross-Model Comparison Report",
            "=" * 70,
            "",
            f"  Models evaluated  : {len(loaded_models)}",
            f"  Models missing    : {missing_models or 'None'}",
            f"  Simulation cohort : {n_runners} runners",
            f"  Plan duration     : 20 weeks (marathon)",
            f"  Expected rows/model: {n_runners * 20 * 7:,}",
            "",
            "AGGREGATE ADHERENCE BY MODEL",
            "-" * 40,
        ]

        for m in loaded_models:
            label = MODEL_LABELS.get(m, m)
            lines.append(f"  {label:<25} : {aggregate.get(m, 0):.4f}")

        lines += ["", "BY PROFILE TYPE", "-" * 40]
        header = f"  {'Type':<6}" + "".join(f"  {m[:8]:<10}" for m in loaded_models)
        lines.append(header)
        for pt in ["PA", "UW", "OW", "HS", "SD", "NM"]:
            row = f"  {pt:<6}" + "".join(
                f"  {by_type.get(pt, {}).get(m, 0):.4f}    "
                for m in loaded_models
            )
            lines.append(row)

        lines += ["", "BY TRAINING PHASE", "-" * 40]
        for phase in ["base", "build", "peak", "taper"]:
            lines.append(f"  {phase.upper()}")
            for m in loaded_models:
                label = MODEL_LABELS.get(m, m)
                score = by_phase.get(phase, {}).get(m, 0)
                lines.append(f"    {label:<25} : {score:.4f}")

        lines += ["", "BY FITNESS TIER", "-" * 40]
        for tier in FITNESS_TIERS:
            lines.append(f"  {tier.upper()}")
            for m in loaded_models:
                label = MODEL_LABELS.get(m, m)
                score = by_tier.get(tier, {}).get(m, 0)
                lines.append(f"    {label:<25} : {score:.4f}")

        lines += [
            "",
            "STATISTICAL TESTS",
            "-" * 40,
            f"  Kruskal-Wallis H   : {H:.4f}",
            f"  Degrees of freedom : {df}",
            f"  p-value            : {p_val:.6f}",
            f"  Epsilon-squared    : {eps2:.4f}",
            f"  Significant        : {'Yes' if p_val < 0.05 else 'No'} (α=0.05)",
            "",
            "SIGNIFICANT PAIRWISE COMPARISONS (Dunn / Bonferroni)",
            "-" * 40,
        ]

        sig = [pw for pw in pairwise if pw["significant"]]
        if sig:
            for pw in sig:
                lines.append(
                    f"  {pw['model_a']:<20} vs {pw['model_b']:<20} "
                    f"p={pw['p_bonferroni']:.4f}  z={pw['z_statistic']:.3f}"
                )
        else:
            lines.append("  No significant pairwise differences found.")

        lines += [
            "",
            "OUTPUT FILES",
            "-" * 40,
            f"  Combined SPSS    : {COMBINED_PATH}",
            f"  By profile type  : {BY_TYPE_PATH}",
            f"  By phase         : {BY_PHASE_PATH}",
            f"  By fitness tier  : {BY_TIER_PATH}",
            f"  Statistical tests: {STATS_PATH}",
            f"  Pairwise tests   : {PAIRWISE_PATH}",
            "",
            "=" * 70,
        ]

        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"  [OK] Report         -> {REPORT_PATH}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Digital Talaria — 13-Model Comparison Evaluator"
    )
    parser.add_argument(
        "--models", nargs="+", default=None,
        help="Subset of models to compare (default: all 13)"
    )
    parser.add_argument(
        "--no-skip", action="store_true",
        help="Raise error if any model SPSS is missing (default: skip)"
    )
    args = parser.parse_args()

    evaluator = ComparisonEvaluator()
    evaluator.run(
        models=args.models,
        skip_missing=not args.no_skip,
    )