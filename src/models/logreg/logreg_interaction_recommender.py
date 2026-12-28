"""
logreg_interaction_recommender.py
---------------------------------
Digital Talaria -- the narrow logistic interaction arm.

A fixed-class plan-maker: a logistic model on logreg's binarized session-adherence target, whose inputs
are logreg's 39 runner and plan features (main effects) and five baseline runner traits, each crossed with the 12
session-type indicators (60 interaction terms). It reads no running history, so it is the same policy at every
week of the block.

Inputs, per training row and per candidate (no wearable, no history):
    main effects (39): logreg's _runner_features (23) and _plan_features (16), as logreg encodes them, each
        standardized to mean 0 and SD 1 on the fitting rows (population SD; a zero SD is read as 1, as sklearn's
        StandardScaler does, which is what logreg's pipeline applies).
    interactions (60): each basis member in BASIS, standardized with the same fitting-row statistics (the binary
        member, prefers_low_impact, stays 0/1), times each of the 12 activity indicators (0/1). The products are
        not standardized again. Order: basis member major, activity (ACTIVITY_VOCAB) minor.
    The basis was chosen by reading what the generator's completion model uses: declared
    adverse to the gap. The generator-blind alternative is age, bmi, vo2_proxy, experience_level and
    baseline mileage.

Target: logreg's, the session adherence_score binarized at logreg's ADHERENCE_THRESHOLD (>= 0.85 is 1), on the
non-rest entries of the training runners' independent pre-simulation logs.

Fit: L2-penalized LogisticRegression, liblinear, max_iter 1000, as logreg (LOGREG_PARAMS), with C set by the
tuning below; a constant classifier for single-class labels, as logreg. Whether the iteration limit ended the fit
is recorded (fit_record). Every fit fits its statistics, its input range and its coefficients on its own
fitting rows only; held-out rows are clipped to that range before they are scored (input_range: applied the same
way to training, validation and selection rows).

Tuning: the candidates are the equal-tuning settings, supplied through the hook TUNING_SETTINGS (or the
constructor's candidates). Without them the arm is untuned and trains at logreg's C (UNTUNED_C).
    "loro" (governing): leave-one-runner-out over every training runner; each runner's rows are scored by the fit
        that held that runner out; the score is the mean log-loss over all rows.
    "shared_split" (reported beside it): fitted on the training runners outside the shared held-out set and
        scored on that set's rows (validation_runners).
    Either way the lowest mean log-loss wins, an exact tie goes to the smaller C (the stronger penalty), and the
    chosen C is refitted on every training runner.

Selection: candidates are ranked by the linear score (decision_function), not the probability
(the first maximum wins, as np.argmax gives it). Rest candidates are not scored, as in logreg.

The runner-level near-zero-variance check is run on the training rows the statistics are fitted on, as in
logreg. Every input column is bounded to the fitting rows' range; the arm has no history columns.
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.profile_loader import require_profiles
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.log_store import LogStore
from src.data_gen import near_zero_variance as nzv
from src.data_gen.validation_runners import validation_runners
from src.data_gen.parity_features import observed   # the plan-makers' view
from src.models import input_range as ir
from src.models.logreg import logreg_recommender as lr

ARM = "logreg_interaction"

# ---------------------------------------------------------------------------
# The design
# ---------------------------------------------------------------------------

N_RUNNER_FEATURES = 24   # logreg's _runner_features with training_age_years
N_MAIN            = N_RUNNER_FEATURES + lr.N_PLAN_FEATURES            # 39: logreg's inputs without parity
# The activity one-hot is the plan block's last 12 columns (logreg _plan_features: rpe, volume, week, phase code)
ACTIVITY_COLUMNS  = tuple(range(N_RUNNER_FEATURES + 4, N_MAIN))

# (field, column in logreg's _runner_features, binary), in order
BASIS: Tuple[Tuple[str, int, bool], ...] = (
    ("preferred_max_rpe",          12, False),   # logreg's /10 form
    ("prefers_low_impact",         14, True),    # 0/1, kept 0/1
    ("stress_level_1to5",           6, False),
    ("sleep_quality_1to5",          5, False),   # the profile's: the arm passes no wearable
    ("weekly_mileage_baseline_mi", 10, False),
)
BASIS_COLUMNS  = np.array([c for _, c, _ in BASIS], dtype=np.int64)
BASIS_BINARY   = np.array([b for _, _, b in BASIS], dtype=bool)
N_INTERACTIONS = len(BASIS) * len(ACTIVITY_COLUMNS)                  # 60, inside the declared 48 to 72
N_DESIGN       = N_MAIN + N_INTERACTIONS                             # 99

# Fixed class: nothing from the runner's history reaches the inputs; select_plan accepts log_history
# for the drivers' common call and reads none of it (tests/test_logreg_interaction.py asserts it)
READS_HISTORY = False

# ---------------------------------------------------------------------------
# Tuning: the equal-tuning hook
# ---------------------------------------------------------------------------

# The equal-tuning build supplies the same 8 settings every learned plan-maker gets. Without a range this is
# None and the arm is untuned: it trains at logreg's C. Tuning sets this to its 8 C values; nothing else changes.
TUNING_SETTINGS: Optional[Tuple[float, ...]] = None
UNTUNED_C: float = float(lr.LOGREG_PARAMS["C"])
# The one-setting hook every learned arm exposes.
# src/tuning/tuning_harness.py sets it in a trial's or a study-run cell's own process: {"C": the setting's C}. The arm then
# trains at that C on all 48 with no search of its own (the search is the harness's, one trial process per C).
# None: the arm trains with no harness setting. TUNING_SETTINGS above is not used by the harness and stays None.
TUNING_SETTING: Optional[dict] = None

TUNING_MODES = ("loro", "shared_split")   # governing, then the variant reported beside it

_MODEL_DIR  = os.path.join("data", "logreg_interaction", "model")
_MODEL_PATH = os.path.join(_MODEL_DIR, "logreg_interaction_recommender.pkl")


def _range_path(model_path: str) -> str:
    """The training range, beside the model (as logreg_recommender saves it)."""
    return os.path.splitext(model_path)[0] + ".input_range.json"


def _record_path(model_path: str) -> str:
    """The tuning and fit record, beside the model."""
    return os.path.splitext(model_path)[0] + ".tuning.json"


class InteractionDesign(BaseEstimator, TransformerMixin):
    """
    The 39 main effects, standardized on the rows it is fitted on, then the 60 basis-by-activity products.

    The fitted statistics are plain arrays on this step (mean_, scale_), so a hash over the pipeline's arrays
    (replicate_matrix._arrays_sha256) reaches them.
    """

    def __init__(self, flagged=None):
        # The columns the runner-level rule flagged on the fit rows (a mask over the N_MAIN
        # inputs; None: none). Each gets scale 0: its main effect and every interaction built from it are 0.
        self.flagged = flagged

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != N_MAIN or X.shape[0] == 0:
            raise ValueError(f"InteractionDesign needs rows of {N_MAIN} inputs; got shape {X.shape}")
        sd = X.std(axis=0)
        self.mean_  = X.mean(axis=0)
        self.scale_ = np.where(sd > 0.0, sd, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != N_MAIN:
            raise ValueError(f"InteractionDesign needs rows of {N_MAIN} inputs; got shape {X.shape}")
        main  = (X - self.mean_) / self.scale_
        basis = np.where(BASIS_BINARY, X[:, BASIS_COLUMNS], main[:, BASIS_COLUMNS])
        act   = X[:, list(ACTIVITY_COLUMNS)]
        if getattr(self, "flagged", None) is not None:   # scale 0
            mask  = np.asarray(self.flagged).astype(bool)
            main  = nzv.zero_flagged(main, mask)
            basis = np.where(mask[BASIS_COLUMNS], 0.0, basis)
            act   = np.where(mask[list(ACTIVITY_COLUMNS)], 0.0, act)
        inter = (basis[:, :, None] * act[:, None, :]).reshape(X.shape[0], N_INTERACTIONS)
        return np.hstack([main, inter])


# ---------------------------------------------------------------------------
# Training rows
# ---------------------------------------------------------------------------

def build_training_data(
    profiles: List[RunnerProfile],
    log_dir:  str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    logreg's training rows and target without its 7 history columns: (X, y, groups).

    X: (n, 39) float32, logreg's _combined_features for each non-rest log entry; y: logreg's label,
    int(adherence_score >= lr.ADHERENCE_THRESHOLD); groups: each row's runner id. Rows in logreg's order.
    """
    profile_map = {p.runner_id: p for p in profiles}
    all_logs = LogStore(log_dir=log_dir).load_all_runners()
    require_profiles(all_logs, profile_map, f"the profiles passed to {ARM} build_training_data")   # as logreg
    X_rows: List[np.ndarray] = []
    y_vals: List[int] = []
    groups: List[str] = []
    for runner_id, logs in all_logs.items():
        logs = observed(logs)   # the plan-makers' view, rows and inputs alike
        profile = profile_map[runner_id]
        for log in logs:
            if log.prescribed_activity_type == "rest":
                continue
            X_rows.append(lr._combined_features(profile, {
                "weekly_volume_at_entry_mi":   log.weekly_volume_at_entry_mi,
                "week_number":                 log.week_number,
                "day_number":                  log.day_number,
                "training_phase":              log.training_phase,
                # the plan proposed, not the corrected plan executed
                **proposed_plan(log),
            }))
            y_vals.append(int(log.adherence_score >= lr.ADHERENCE_THRESHOLD))
            groups.append(runner_id)
    if not X_rows:
        raise RuntimeError(f"No valid training entries found in '{log_dir}'. "
                           "Ensure the pre-simulation has been run before training.")
    X = np.stack(X_rows, axis=0).astype(np.float32)
    y = np.array(y_vals, dtype=int)
    g = np.array(groups, dtype=str)
    # As logreg: the statistics are fitted on these rows; the runner-level near-zero-variance rule is implemented
    # in each fit, on that fit's rows (fit_pipeline).
    return X, y, g


# ---------------------------------------------------------------------------
# One fit, and its scores
# ---------------------------------------------------------------------------

def fit_pipeline(X: np.ndarray, y: np.ndarray, C: float, random_state: int,
                 groups: np.ndarray) -> Tuple[Pipeline, dict, dict]:
    """
    One fit on (X, y): (pipeline, input range, fit record). The range, the design statistics and the
    coefficients are all fitted on these rows.
    """
    rng = ir.fit_range(X, range(X.shape[1]))
    Xc = ir.clip(X, rng)
    classes = np.unique(y)
    if len(classes) < 2:
        final = ("constant", DummyClassifier(strategy="constant", constant=int(classes[0])))
    else:
        final = ("logreg", LogisticRegression(**{**lr.LOGREG_PARAMS, "C": float(C), "random_state": random_state}))
    pipe = Pipeline([("design", InteractionDesign(flagged=nzv.flagged_scaled_columns(X, groups))), final])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(Xc, y)
    record: Dict[str, object] = {"C": float(C), "rows": int(len(y)), "constant": final[0] == "constant"}
    if final[0] == "logreg":
        n_iter = int(np.max(pipe.named_steps["logreg"].n_iter_))
        max_iter = int(lr.LOGREG_PARAMS["max_iter"])
        record.update(n_iter=n_iter, max_iter=max_iter,
                      iteration_limit_reached=bool(n_iter >= max_iter),
                      convergence_warning=any(issubclass(w.category, ConvergenceWarning) for w in caught))
    return pipe, rng, record


def positive_proba(pipe: Pipeline, X_clipped: np.ndarray) -> np.ndarray:
    """P(label 1) for already-clipped rows; a constant classifier gives 1.0 or 0.0."""
    classes = list(pipe.classes_)
    if 1 not in classes:
        return np.zeros(len(X_clipped))
    return pipe.predict_proba(X_clipped)[:, classes.index(1)]


def _mean_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, p, labels=[0, 1]))


def _check_candidates(candidates: Sequence[float]) -> Tuple[float, ...]:
    cands = tuple(float(c) for c in candidates)
    if not cands or not all(np.isfinite(c) and c > 0.0 for c in cands):
        raise ValueError(f"tuning candidates must be positive, finite C values; got {candidates!r}")
    return cands


def loro_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, candidates: Sequence[float],
                random_state: int) -> List[dict]:
    """
    The governing search: for each C, every training runner held out once; its rows are scored by the fit on
    the others, and the score is the mean log-loss over all rows.
    """
    groups = np.asarray(groups).astype(str)
    runners = sorted(set(groups))
    out = []
    for C in _check_candidates(candidates):
        p = np.empty(len(y), dtype=np.float64)
        limits = 0
        for r in runners:
            held = groups == r
            pipe, rng, rec = fit_pipeline(X[~held], y[~held], C, random_state, groups[~held])
            p[held] = positive_proba(pipe, ir.clip(X[held], rng))
            limits += int(bool(rec.get("iteration_limit_reached", False)))
        out.append({"C": C, "mean_log_loss": _mean_log_loss(y, p), "fits": len(runners),
                    "fits_ended_by_iteration_limit": limits})
    return out


def shared_split_scores(X: np.ndarray, y: np.ndarray, groups: np.ndarray, candidates: Sequence[float],
                        random_state: int) -> List[dict]:
    """The variant reported beside it: fitted outside the shared held-out runners, scored on their rows."""
    groups = np.asarray(groups).astype(str)
    held_ids = validation_runners(groups)
    held = np.isin(groups, sorted(held_ids))
    out = []
    for C in _check_candidates(candidates):
        pipe, rng, rec = fit_pipeline(X[~held], y[~held], C, random_state, groups[~held])
        p = positive_proba(pipe, ir.clip(X[held], rng))
        out.append({"C": C, "mean_log_loss": _mean_log_loss(y[held], p), "fits": 1,
                    "fits_ended_by_iteration_limit": int(bool(rec.get("iteration_limit_reached", False))),
                    "held_out_runners": sorted(held_ids)})
    return out


def select_setting(scores: Sequence[dict]) -> float:
    """The lowest mean log-loss; an exact tie goes to the smaller C (the stronger penalty)."""
    return float(min(scores, key=lambda s: (s["mean_log_loss"], s["C"]))["C"])


# ---------------------------------------------------------------------------
# The recommender
# ---------------------------------------------------------------------------

class LogRegInteractionRecommender:
    """
    The narrow logistic interaction arm. Same interface as LogRegRecommender.

    Usage:
        recommender = LogRegInteractionRecommender()
        recommender.train(profiles, log_dir="data/logreg_interaction/training_logs")
        best_plan = recommender.select_plan(profile, candidates, log_history)
    """

    def __init__(self, random_state: int = lr.LOGREG_PARAMS["random_state"], tuning: str = "loro",
                 candidates: Optional[Sequence[float]] = None) -> None:
        if tuning not in TUNING_MODES:
            raise ValueError(f"tuning must be one of {TUNING_MODES}, not {tuning!r}")
        self.random_state = int(random_state)
        self.tuning_mode = tuning
        self._candidates = None if candidates is None else _check_candidates(candidates)
        self.pipeline: Optional[Pipeline] = None
        self.input_range: Optional[dict] = None   # the training rows' range, set by train()
        self.record: Optional[dict] = None        # tuning and fit record, set by train()
        self._trained = False

    def tuning_candidates(self) -> Optional[Tuple[float, ...]]:
        """The tuning hook: the constructor's candidates if given, else TUNING_SETTINGS (None until they are set)."""
        if self._candidates is not None:
            return self._candidates
        return None if TUNING_SETTINGS is None else _check_candidates(TUNING_SETTINGS)

    # -- Training ------------------------------------------------------------

    def train(self, profiles: List[RunnerProfile], log_dir: str) -> None:
        print(f"[{ARM}] Building training dataset from logs...")
        X, y, groups = build_training_data(profiles, log_dir)
        cands = self.tuning_candidates()
        if TUNING_SETTING is not None:
            # the harness's setting; no search here (the harness ran it, one process per C)
            if cands is not None:
                raise ValueError(f"{ARM}: TUNING_SETTING and in-process candidates are both set; tuning uses one")
            C, scores, status = float(TUNING_SETTING["C"]), [], "tuned setting (src/tuning/tuning_harness.py)"
        elif cands is None:
            C, scores, status = UNTUNED_C, [], "untuned: no tuned settings; logreg's C"
        else:
            search = loro_scores if self.tuning_mode == "loro" else shared_split_scores
            scores = search(X, y, groups, cands, self.random_state)
            C, status = select_setting(scores), "tuned"
        # The chosen C, refitted on every training runner
        self.pipeline, self.input_range, fit = fit_pipeline(X, y, C, self.random_state, groups)
        self.record = {"arm": ARM, "tuning": self.tuning_mode, "status": status, "candidates": list(cands or ()),
                       "scores": scores, "chosen_C": float(C), "training_runners": len(set(groups.tolist())),
                       "fit": fit}
        self._trained = True
        print(f"[{ARM}] Trained on {X.shape[0]} entries, {N_DESIGN} design columns | C={C} ({status}) | "
              f"positive class: {y.sum()}/{len(y)}")

    # -- Inference -----------------------------------------------------------

    def candidate_rows(self, profile: RunnerProfile, active: List[dict]) -> np.ndarray:
        """The clipped (len(active), 39) inputs select_plan scores: the runner's description and each plan."""
        if self.input_range is None:
            raise RuntimeError(f"{ARM} has no training range: train() sets it, load() restores it")
        runner_feat = lr._runner_features(profile)
        X = np.stack([np.concatenate([runner_feat, lr._plan_features(c)]) for c in active],
                     axis=0).astype(np.float32)
        return ir.clip(X, self.input_range)

    def scores(self, profile: RunnerProfile, active: List[dict]) -> np.ndarray:
        """The linear score of each active candidate; zeros for a constant classifier."""
        X = self.candidate_rows(profile, active)
        if "constant" in self.pipeline.named_steps:
            return np.zeros(len(active))
        return np.asarray(self.pipeline.decision_function(X), dtype=np.float64)

    def select_plan(self, profile: RunnerProfile, candidates: List[dict],
                    log_history: List[PerformanceLog]) -> dict:
        """
        The highest-scoring active candidate by the linear score. log_history is accepted for the drivers'
        common call and not read: the arm is fixed-class (READS_HISTORY).
        """
        if not self._trained or self.pipeline is None:
            raise RuntimeError(f"{ARM} must be trained before calling select_plan(). Call train() first.")
        active = [c for c in candidates if c.get("prescribed_activity_type") != "rest"]
        if not active:
            return candidates[0]
        return active[int(np.argmax(self.scores(profile, active)))]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = _MODEL_PATH) -> None:
        if not self._trained or self.pipeline is None:
            raise RuntimeError("Cannot save an untrained model.")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self.pipeline, path)
        with open(_range_path(path), "w", encoding="utf-8") as f:
            json.dump(ir.to_json(self.input_range), f)
        with open(_record_path(path), "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=1, sort_keys=True)
        print(f"[{ARM}] Model saved -> {path}")

    def load(self, path: str = _MODEL_PATH) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found at '{path}'. Run training first.")
        rpath = _range_path(path)
        if not os.path.exists(rpath):
            raise FileNotFoundError(f"No training range at '{rpath}'; retrain.")
        self.pipeline = joblib.load(path)
        with open(rpath, encoding="utf-8") as f:
            self.input_range = ir.from_json(json.load(f), rpath)
        tpath = _record_path(path)
        self.record = None
        if os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as f:
                self.record = json.load(f)
        self._trained = True
        print(f"[{ARM}] Model loaded <- {path}")

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def constant_class(self) -> Optional[int]:
        """The class a degenerate model always predicts, else None (as LogRegRecommender.constant_class)."""
        if self.pipeline is None or "constant" not in self.pipeline.named_steps:
            return None
        return int(self.pipeline.named_steps["constant"].constant)
