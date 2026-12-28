"""
logreg_recommender.py
---------------------
Digital Talaria -- Logistic Regression Model
Logistic Regression Recommender

Implements a logistic regression plan scorer as the linear baseline model
in the Digital Talaria five-model comparison study. Scores candidate
training plans for a given runner by predicting the probability that the
runner will adhere to each candidate, then selecting the highest-scoring
candidate.

Architecture:
    Input  : flat float32 feature vector of shape (48,): the 39 below, then
             the 9 parity features (src/data_gen/parity_features.py)
               23 runner features (physiological, profile, and race
                  history attributes)
             + 16 plan features (prescription parameters; activity
                  one-hot over 12 types)
    Model  : sklearn LogisticRegression with liblinear solver
             Output layer predicts P(high_adherence | runner, plan) via
             sigmoid activation -- the probability of the positive class
             (adherence_score >= ADHERENCE_THRESHOLD) is used as the
             candidate ranking score.
    Output : highest-probability candidate returned as the selected plan

Formulation as a recommender:
    Logistic Regression is natively a binary classifier. To use it as a
    plan scorer, adherence_score labels from the training logs are
    binarized at ADHERENCE_THRESHOLD (default 0.85): scores >= threshold
    are labeled 1 (high adherence), scores below are labeled 0 (low
    adherence). At inference time, predict_proba()[:, 1] returns the
    probability of the positive class for each candidate, which is used
    to rank candidates and select the best match.

    This formulation mirrors the XGBoost recommender's select_plan()
    pattern -- score each candidate, return the argmax -- while remaining
    faithful to the linear nature of logistic regression. The binarized
    label approach is consistent with the plan-scoring literature (Rendle
    et al., 2009; He et al., 2017).

Feature vector (39 features -- expanded for marathon cohort):
    Runner features (23):
        age, bmi, resting_hr_bpm, vo2_proxy, sleep_hours_avg,
        sleep_quality_1to5, stress_level_1to5, biomech_strength_1to5,
        flexibility_1to5, joint_mobility_1to5, weekly_mileage_baseline_mi,
        gender (encoded),
        preferred_max_rpe/10, available_days/7, prefers_low_impact,
        n_excluded/12, experience_level (encoded),
        prior_5k_time_min (0.0 if None), prior_10k_time_min (0.0 if None),
        prior_half_marathon_time_min (0.0 if None),
        prior_marathon_time_min (0.0 if None), goal_marathon_time_min,
        prior_injury_12mo
    Plan features (16):
        prescribed_rpe_target, prescribed_weekly_volume_mi, week_number,
        training_phase (encoded), prescribed_activity_type (one-hot, 12)

Training:
    Supervised binary classification on (feature_vector, binary_label)
    pairs derived from independent pre-simulation logs. Solver: liblinear
    (efficient for small-to-medium datasets; supports L1 and L2
    regularization). Regularization: L2 (C=1.0 default). Max iterations:
    1000 (sufficient for convergence on the 5,600-entry training corpus).

Persistence:
    Model serialized to disk via joblib, consistent with sklearn
    conventions. Save path: data/logreg/model/logreg_recommender.pkl.

References:
    Cox (1958)                 -- logistic regression
    Rendle et al. (2009)       -- BPR: Bayesian personalized ranking
    He et al. (2017)           -- neural collaborative filtering
    Pedregosa et al. (2011)    -- scikit-learn
    Chen & Guestrin (2016)     -- XGBoost (peer model reference)
    Daniels (2022)             -- periodization phase structure (ch. 16)
    Kraemer & Ratamess (2004)  -- progressive overload principles
    Nielsen et al. (2012)      -- 10% Rule for injury prevention
"""

from __future__ import annotations

import json
import os
import numpy as np
import joblib
from typing import List, Optional

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.wearable_data import WearableData
from src.data_gen.performance_log import PerformanceLog, VALID_ACTIVITY_TYPES, proposed_plan
from src.data_gen.log_store import LogStore
from src.data_gen import near_zero_variance as nzv
from src.models import input_range as ir

# ---------------------------------------------------------------------------
# Vocabulary constants -- identical to XGBoost for cross-model consistency
# ---------------------------------------------------------------------------

GENDER_VOCAB         = ["F", "M"]
PROFILE_TYPE_VOCAB   = ["HS", "NM", "OW", "PA", "SD", "UW"]  # sorted for stability
PHASE_VOCAB          = ["base", "build", "peak", "taper"]
ACTIVITY_VOCAB       = sorted(VALID_ACTIVITY_TYPES)      # 12 values, sorted
EXPERIENCE_VOCAB     = ["novice", "intermediate", "advanced"]
TOTAL_ACTIVITY_COUNT = 12  # for exclusion ratio normalization
N_PLAN_FEATURES      = 4 + len(ACTIVITY_VOCAB)  # rpe, volume, week, phase code + activity one-hot

# ---------------------------------------------------------------------------
# Logistic Regression hyperparameters
# ---------------------------------------------------------------------------

# Binarization threshold -- adherence_score >= threshold is labeled 1
# Set at the generator's own full/partial cut, FULL_COMPLETION_THRESHOLD.
ADHERENCE_THRESHOLD = 0.85

LOGREG_PARAMS = {
    "solver":       "liblinear",  # efficient for small-to-medium datasets
    "C":            1.0,          # inverse regularization strength (L2)
    "max_iter":     1000,         # sufficient for convergence on 5,600-entry corpus
    "random_state": 42,
}
# The one-setting hook every learned arm exposes.
# src/tuning/tuning_harness.py sets it in a trial's or a study cell's own process, before the recommender is built:
# {"C": the setting's C} (and, in a trial only, "n_jobs": 1). None: the parameters are LOGREG_PARAMS's.
TUNING_SETTING: Optional[dict] = None
TUNING_KEYS = ("C",)


def tuning_params(base: dict) -> dict:
    """base with TUNING_SETTING's values over it; base itself when the hook is unset."""
    if TUNING_SETTING is None:
        return base
    bad = sorted(set(TUNING_SETTING) - set(TUNING_KEYS))
    if bad:
        raise ValueError(f"logreg's tuning setting names {bad}; it may name only {list(TUNING_KEYS)}")
    return {**base, **{k: float(v) for k, v in TUNING_SETTING.items()}}

# Model persistence paths
_MODEL_DIR  = os.path.join("data", "logreg", "model")
_MODEL_PATH = os.path.join(_MODEL_DIR, "logreg_recommender.pkl")


def _range_path(model_path: str) -> str:
    """Where the training range is saved: beside the model."""
    return os.path.splitext(model_path)[0] + ".input_range.json"


# ---------------------------------------------------------------------------
# Feature extraction helpers -- identical to XGBoost
# ---------------------------------------------------------------------------

def _encode(value: str, vocab: List[str]) -> int:
    """Encode a categorical string value to its vocabulary index."""
    try:
        return vocab.index(value)
    except ValueError:
        return 0


def _one_hot(value: str, vocab: List[str]) -> np.ndarray:
    """1.0 at value's position in vocab and 0.0 elsewhere; all 0.0 for a value not in vocab."""
    encoded = np.zeros(len(vocab), dtype=np.float32)
    if value in vocab:
        encoded[vocab.index(value)] = 1.0
    return encoded


def _runner_features(
    profile:  RunnerProfile,
    wearable: Optional[WearableData] = None,
) -> np.ndarray:
    """
    Extract a flat float32 runner feature vector from a RunnerProfile.

    Matches the XGBoost _runner_features() implementation exactly so
    that all models operate on the same runner representation.

    Nullable prior race time fields use a 0.0 sentinel when None,
    consistent with all other model feature extractors.
    goal_marathon_time_min is always set and requires no sentinel.

    Feature layout (23 features):
        idx  0 -- age
        idx  1 -- bmi
        idx  2 -- resting_hr_bpm              (wearable override if available)
        idx  3 -- vo2_proxy
        idx  4 -- sleep_hours_avg             (wearable override if available)
        idx  5 -- sleep_quality_1to5          (wearable override if available)
        idx  6 -- stress_level_1to5
        idx  7 -- biomech_strength_1to5
        idx  8 -- flexibility_1to5
        idx  9 -- joint_mobility_1to5
        idx 10 -- weekly_mileage_baseline_mi
        idx 11 -- gender encoded
        idx 12 -- preferred_max_rpe / 10.0
        idx 13 -- available_days_per_week / 7.0
        idx 14 -- prefers_low_impact (0 or 1)
        idx 15 -- n_excluded_activities / 12.0
        idx 16 -- experience_level encoded
        idx 17 -- prior_5k_time_min           (0.0 if None)
        idx 18 -- prior_10k_time_min          (0.0 if None)
        idx 19 -- prior_half_marathon_time_min (0.0 if None)
        idx 20 -- prior_marathon_time_min     (0.0 if None)
        idx 21 -- goal_marathon_time_min      (always set)
        idx 22 -- prior_injury_12mo           (0 or 1)
        idx 23 -- training_age_years

    Returns:
        float32 numpy array of shape (24,).
    """
    prefs    = profile.preferences
    excluded = set(prefs.excluded_activity_types)
    if prefs.prefers_low_impact:
        excluded |= {"interval", "speed_workout", "incline_repeat"}
    w = wearable.to_feature_vector_supplement() if wearable else {}

    return np.array([
        # Physiological (0–10)
        float(profile.age),
        float(profile.bmi),
        float(w.get("resting_hr_bpm")      or profile.resting_hr_bpm),
        float(profile.vo2_proxy),
        float(w.get("sleep_hours_dynamic")  or profile.sleep_hours_avg),
        float(w.get("sleep_quality_dynamic") or profile.sleep_quality_1to5),
        float(profile.stress_level_1to5),
        float(profile.biomech_strength_1to5),
        float(profile.flexibility_1to5),
        float(profile.joint_mobility_1to5),
        float(profile.weekly_mileage_baseline_mi),
        # Categorical encoded (11)
        float(_encode(profile.gender, GENDER_VOCAB)),
        # Preference (12–16)
        float(prefs.preferred_max_rpe)       / 10.0,
        float(prefs.available_days_per_week) / 7.0,
        float(prefs.prefers_low_impact),
        float(len(excluded))                 / float(TOTAL_ACTIVITY_COUNT),
        float(_encode(prefs.experience_level, EXPERIENCE_VOCAB)),
        # Prior race times -- 0.0 sentinel when no race history (18–21)
        float(profile.prior_5k_time_min)            if profile.prior_5k_time_min            is not None else 0.0,
        float(profile.prior_10k_time_min)           if profile.prior_10k_time_min           is not None else 0.0,
        float(profile.prior_half_marathon_time_min) if profile.prior_half_marathon_time_min is not None else 0.0,
        float(profile.prior_marathon_time_min)      if profile.prior_marathon_time_min      is not None else 0.0,
        # Goal time -- always set, no sentinel needed (22)
        float(profile.goal_marathon_time_min),
        # Previous running injury, last 12 months (binary).
        #
        # Appended last so every existing index is unchanged. Added to all
        # five extractors together: these share a runner-representation
        # contract.
        float(profile.prior_injury_12mo),
        # Training age in years, as TFN's graph encoder reads it
        # (graph_encoder._extract_node_features: the raw float; this model scales it as
        # it scales its other columns). Appended last, so every existing index is unchanged.
        # The generator uses this field in each runner's dose response.
        float(profile.training_age_years),
    ], dtype=np.float32)


def _plan_features(plan: dict) -> np.ndarray:
    """
    Extract a flat float32 plan feature vector from a candidate plan dict.

    Only what the week executes is read: the pick applies its activity
    and RPE target to every active day of its own class (running or
    non-running), each day keeping its own day
    number, distance, duration and entry volume, so those four are not
    plan features.

    Returns array of shape (N_PLAN_FEATURES,) = (16,): RPE target, weekly
    volume, week number and phase code, then activity one-hot over
    ACTIVITY_VOCAB (12). Feature order is fixed and must remain
    consistent across training, inference, and evaluation.

    Activity is one-hot, as TFN encodes it (cross_attention_scorer.py): an
    alphabetical index, a single numeric input to a linear model, would force
    the model's activity preference to be monotone in alphabetical order.
    """
    return np.concatenate([
        np.array([
            float(plan.get("prescribed_rpe_target",        5)),
            float(plan.get("prescribed_weekly_volume_mi",  0.0)),
            float(plan.get("week_number",                  1)),
            float(_encode(plan.get("training_phase", "base"), PHASE_VOCAB)),
        ], dtype=np.float32),
        _one_hot(plan.get("prescribed_activity_type", "easy_run"), ACTIVITY_VOCAB),
    ])


def _combined_features(profile: RunnerProfile, plan: dict) -> np.ndarray:
    """
    Concatenate runner and plan features into a single float32 vector.

    Returns array of shape (39,): 23 runner + N_PLAN_FEATURES (16) plan features.
    """
    return np.concatenate([_runner_features(profile), _plan_features(plan)])


# ---------------------------------------------------------------------------
# Training data builder
# ---------------------------------------------------------------------------

def build_training_data(
    profiles: List[RunnerProfile],
    log_dir:  str,
    return_runners: bool = False,
) -> tuple:
    """
    Build a feature matrix X and binary label vector y from pre-simulation
    performance logs.

    Labels are binarized at ADHERENCE_THRESHOLD: adherence_score >=
    threshold is labeled 1 (high adherence), below is labeled 0.

    Args:
        profiles: All runner profiles (needed for feature extraction by
                  runner_id lookup).
        log_dir:  Directory containing independent pre-simulation logs.

    Returns:
        X: Feature matrix of shape (n_entries, 48), dtype float32: the 39
           runner and plan features, then the parity features at the
           read day of the entry's week, (week, 1), from the entries
           before it.
        y: Binary label vector of shape (n_entries,), dtype int.
        With return_runners, also each row's runner id, in row order: (X, y, row_runners).

    Raises:
        RuntimeError: If the log directory contains no valid log entries.
    """
    profile_map = {p.runner_id: p for p in profiles}
    store       = LogStore(log_dir=log_dir)

    X_rows: List[np.ndarray] = []
    y_vals: List[int]        = []
    row_runners: List[str]   = []   # each row's runner, for the runner-level check

    all_logs = store.load_all_runners()
    # A log runner with no profile raises: skipping it silently would drop
    # it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to logreg build_training_data")
    for runner_id, logs in all_logs.items():
        logs = pf.observed(logs)   # the plan-makers' view, rows and inputs alike
        profile = profile_map[runner_id]   # required above: every log runner has a profile

        for log in logs:
            if log.prescribed_activity_type == "rest":
                continue
            # The missed-session filter is the view on the entry list, so a missed session is neither a row
            # nor in any row's inputs.

            features = _combined_features(profile, {
                "weekly_volume_at_entry_mi":   log.weekly_volume_at_entry_mi,
                "week_number":                 log.week_number,
                "day_number":                  log.day_number,
                "training_phase":              log.training_phase,
                # the plan proposed, not the corrected plan executed
                **proposed_plan(log),
            })
            binary_label = int(log.adherence_score >= ADHERENCE_THRESHOLD)

            # the parity set; parity_vector reads only the entries dated before
            # its read day. Read at the week's read day, (week, 1), as select_plan reads it
            X_rows.append(np.concatenate([
                features, pf.parity_vector(logs, log.week_number, 1)]))
            y_vals.append(binary_label)
            row_runners.append(runner_id)

    if not X_rows:
        raise RuntimeError(
            f"No valid training entries found in '{log_dir}'. "
            "Ensure the pre-simulation has been run before training."
        )

    X = np.stack(X_rows, axis=0).astype(np.float32)
    y = np.array(y_vals, dtype=int)
    # logreg's scaler is fitted on exactly these rows. The runner-level near-zero-variance rule is
    # implemented where the scaler is fitted (LogRegRecommender.train, FlaggedZeroScaler), on these rows.

    if return_runners:
        return X, y, np.array(row_runners)
    return X, y


# ---------------------------------------------------------------------------
# Logistic Regression recommender
# ---------------------------------------------------------------------------

class FlaggedZeroScaler(StandardScaler):
    """
    StandardScaler, then every column the runner-level rule flagged on the rows the scaler is fitted on (flagged,
    near_zero_variance.flagged_scaled_columns' mask) set to 0: scale 0, in training and at selection, as TFN's scorer
    gives a flagged column. flagged None is StandardScaler.
    """

    def __init__(self, flagged=None, *, copy=True, with_mean=True, with_std=True):
        super().__init__(copy=copy, with_mean=with_mean, with_std=with_std)
        self.flagged = flagged

    def transform(self, X, copy=None):
        Z = super().transform(X, copy=copy)
        return Z if self.flagged is None else nzv.zero_flagged(Z, self.flagged)


class LogRegRecommender:
    """
    Logistic regression plan scorer for Digital Talaria.

    Scores candidate training plans for a given runner profile and returns
    the highest-scoring candidate. Serves as the linear baseline model
    (Tier 1) in the five-model architectural comparison study.

    The model is implemented as a sklearn Pipeline combining StandardScaler
    (mean-zero, unit-variance normalization) and LogisticRegression.
    Scaling is essential for logistic regression convergence and coefficient
    interpretability -- unscaled physiological features (e.g. resting_hr_bpm
    in the range 50-90) would dominate normalized features (e.g. gender
    encoded as 0/1) without it.

    Integrates with the shared constraint layer, adherence simulator, log
    store, and evaluator without modification -- identical interface to
    XGBRecommender.

    Usage:
        recommender = LogRegRecommender()
        recommender.train(profiles, log_dir="data/logreg/training_logs")
        best_plan = recommender.select_plan(profile, candidates, log_history)
    """

    def __init__(self, random_state: int = LOGREG_PARAMS["random_state"]) -> None:
        self.pipeline: Optional[Pipeline] = None
        self._trained: bool = False
        self.input_range: Optional[dict] = None   # the training rows' range, set by train()
        # LOGREG_PARAMS with this model's seed, for liblinear's data shuffling
        self._params = tuning_params({**LOGREG_PARAMS, "random_state": random_state})   # the tuning hook

    # -- Training ------------------------------------------------------------

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir:  str,
    ) -> None:
        """
        Train the logistic regression pipeline on pre-simulation log data.

        Args:
            profiles: All runner profiles (for feature extraction).
            log_dir:  Directory containing independent pre-simulation logs.
        """
        print("[LogReg] Building training dataset from logs...")
        # the rows' runners too, for the near-zero-variance rule
        X, y, row_runners = build_training_data(profiles, log_dir, return_runners=True)
        flagged = nzv.flagged_scaled_columns(X, row_runners)   # on the rows the scaler fits, as TFN
        # the runner and plan columns (all but the parity set, which is built from the runner's own
        # history) are bounded to these rows' range at selection. On the rows it is fitted on the clip changes
        # nothing; it is applied here so that the rule is one rule in every learned arm. It changes no pick
        # except at ties of predict_proba
        self.input_range = ir.fit_range(X, range(X.shape[1] - pf.N_PARITY_FEATURES))
        X = ir.clip(X, self.input_range)
        print(f"[LogReg] Training on {X.shape[0]} entries, "
              f"{X.shape[1]} features | "
              f"positive class: {y.sum()}/{len(y)} "
              f"({100 * y.mean():.1f}%)")

        # Guard: no LogisticRegression solver can fit single-class labels (all
        # raise ValueError). Fit a constant classifier instead: it predicts the
        # one observed class, so every candidate scores the same and
        # select_plan() returns the first active candidate. The pipeline's
        # final step is then named "constant", and constant_class reports it.
        classes = np.unique(y)
        if len(classes) < 2:
            final_step = ("constant", DummyClassifier(
                strategy="constant", constant=int(classes[0])
            ))
            print(f"[LogReg] Single-class labels (all {int(classes[0])}) -- "
                  f"fitting a constant classifier, not a logistic regression.")
        else:
            final_step = ("logreg", LogisticRegression(**self._params))

        self.pipeline = Pipeline([
            ("scaler", FlaggedZeroScaler(flagged=flagged)),
            final_step,
        ])
        self.pipeline.fit(X, y)
        self._trained = True
        print("[LogReg] Training complete.")

    # -- Inference -----------------------------------------------------------

    def select_plan(
        self,
        profile:     RunnerProfile,
        candidates:  List[dict],
        log_history: List[PerformanceLog],
    ) -> dict:
        """
        Score each candidate plan and return the highest-scoring one.

        Uses predict_proba()[:, 1] -- the probability of high adherence
        (class 1) -- as the candidate ranking score.

        Args:
            profile:    Runner profile for feature extraction.
            candidates: List of candidate plan dicts.
            log_history: The runner's log so far. The parity features are
                         read from it at the pool's read day.

        Returns:
            The candidate dict with the highest predicted adherence
            probability.

        Raises:
            RuntimeError: If called before train() or load().
        """
        if not self._trained or self.pipeline is None:
            raise RuntimeError(
                "LogRegRecommender must be trained before calling "
                "select_plan(). Call recommender.train() first."
            )

        runner_feat = _runner_features(profile)

        # Score only active (non-rest) candidates -- rest days always score
        # 1.0 in training (full adherence by definition) so including them
        # causes LogReg to always select rest. The simulation passes one
        # candidate at a time; if it is a rest day return it directly.
        active = [c for c in candidates
                  if c.get("prescribed_activity_type") != "rest"]
        if not active:
            return candidates[0]

        parity = pf.parity_vector(log_history, *pf.pool_read_day(candidates))
        X = np.stack([
            np.concatenate([runner_feat, _plan_features(c), parity])
            for c in active
        ], axis=0).astype(np.float32)
        if self.input_range is None:
            raise RuntimeError("LogRegRecommender has no training range: train() sets it, load() restores it")
        X = ir.clip(X, self.input_range)   # within the training rows' range

        # P(class 1); a constant classifier has a single probability column
        proba    = self.pipeline.predict_proba(X)
        classes  = list(self.pipeline.classes_)
        scores   = proba[:, classes.index(1)] if 1 in classes else np.zeros(len(active))
        best_idx = int(np.argmax(scores))
        return active[best_idx]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = _MODEL_PATH) -> None:
        """Serialize the trained pipeline to disk via joblib."""
        if not self._trained or self.pipeline is None:
            raise RuntimeError("Cannot save an untrained model.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.pipeline, path)
        with open(_range_path(path), "w", encoding="utf-8") as f:
            json.dump(ir.to_json(self.input_range), f)
        print(f"[LogReg] Model saved -> {path}")

    def load(self, path: str = _MODEL_PATH) -> None:
        """Deserialize a previously saved pipeline from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No saved model found at '{path}'. "
                "Run training first."
            )
        self.pipeline = joblib.load(path)
        # the training range, saved beside the model; a model saved without it is refused
        rpath = _range_path(path)
        if not os.path.exists(rpath):
            raise FileNotFoundError(f"No training range at '{rpath}': saved without one; retrain.")
        with open(rpath, encoding="utf-8") as f:
            self.input_range = ir.from_json(json.load(f), rpath)
        self._trained = True
        print(f"[LogReg] Model loaded <- {path}")

    @property
    def is_trained(self) -> bool:
        """Return True if the model has been trained or loaded."""
        return self._trained

    @property
    def constant_class(self) -> Optional[int]:
        """
        Return the class a degenerate model always predicts, else None.

        Set when the training labels held a single class and train() fitted
        a constant classifier instead of a logistic regression. Read from
        the pipeline, so it survives save() and load().
        """
        if self.pipeline is None or "constant" not in self.pipeline.named_steps:
            return None
        return int(self.pipeline.named_steps["constant"].constant)