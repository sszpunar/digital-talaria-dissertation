"""
xgb_fixed_recommender.py
------------------------
Digital Talaria - xgb-fixed, the history-free boosted-tree twin of xgb.

What it is: xgb's learner, rows and target, reading only xgb's first 28 input columns, the 23 runner and the
5 plan features, in xgb's order and encoding. It reads no history: the 9 parity features xgb builds from the
runner's own log (src/data_gen/parity_features.py) are not inputs, so the arm is fixed-class (baseline-
personalized). select_plan keeps xgb's signature and does not read log_history.

Shared with xgb by import, so the two cannot drift: the feature extractors (_runner_features, _plan_features,
_combined_features), the hyperparameters (XGB_PARAMS) and the training-range helpers. The training rows are
built here, from the same logs and in the same order as xgb's build_training_data, without the parity block
(tests/test_xgb_fixed.py asserts they equal xgb's first 28 columns and xgb's target).

Input range: the clip, fitted on the rows the arm fits and applied at selection, covers all 28 columns. A tree's
splits lie inside the training range, so on xgb the clip changes no prediction.

Near-zero variance: no rule, as for xgb. The rule acts where an arm scales a column (TFN's scorer, logreg,
logreg-interaction, two_tower, sasrec and transformer give a flagged column scale 0). A tree scales no column.

The arm stops nothing early, so the shared held-out runners (validation_runners) are read only by the tuning
hook below, which scores its settings on them.

Tuning hook: until the equal-tuning search supplies its eight settings, TUNING_SETTINGS is None and the arm trains
at xgb's current settings, XGB_PARAMS with the arm's seed, on all 48 training runners. When settings are given,
each is fitted on the training runners outside the shared held-out set, scored on mean squared error over the
held-out runners' rows, and the best is refitted on all the training runners ("select on 39/9, refit on 48").

Out of domain: out_of_domain_cutoff and out_of_domain_runners compute this arm's out-of-domain cut-off and set:
xgb's pseudo-z over the runner-side (context) inputs. This arm has no history-built inputs, so its context inputs
are the 23 runner columns.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import xgboost as xgb

from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.profile_generator import RunnerProfile
from src.data_gen.profile_loader import require_profiles
from src.data_gen.validation_runners import validation_runners
from src.data_gen.parity_features import observed
from src.models import input_range as ir
from src.models.xgb import xgb_recommender as xr

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

N_RUNNER_FEATURES = 24     # xgb's _runner_features (training_age_years is the last)
N_PLAN_FEATURES   = 5      # xgb's _plan_features
N_FIXED_FEATURES  = N_RUNNER_FEATURES + N_PLAN_FEATURES   # xgb's first 28 columns; no parity block

# Dormancy flag: the arm reads no history at selection. It gates nothing; it declares the state,
# and tests/test_xgb_fixed.py asserts that two different histories give the same selection input.
READS_HISTORY_AT_SELECTION: bool = False

# ---------------------------------------------------------------------------
# Tuning hook
# ---------------------------------------------------------------------------

# The hyperparameters the tuning search draws over: depth, learning rate, number of trees, minimum child weight.
# A setting naming any other key is refused.
TUNING_TUNABLE: Tuple[str, ...] = ("max_depth", "learning_rate", "n_estimators", "min_child_weight")
# the same 8 configurations as xgb
TUNING_N_SETTINGS = 8
# The eight tuning settings, each a mapping over TUNING_TUNABLE. None until the equal-tuning search supplies them: the
# arm then trains at xgb's current settings (XGB_PARAMS).
TUNING_SETTINGS: Optional[Sequence[Mapping[str, Any]]] = None
# The one-setting hook every learned arm exposes. src/tuning/tuning_harness.py sets it in a trial's or a study-run
# cell's own process, before the recommender is built: the setting over TUNING_TUNABLE (n_jobs = 1 is XGB_PARAMS's,
# in a trial and a cell alike). The harness runs each setting in its own process, so TUNING_SETTINGS's in-process
# search above is not used by it and stays None. None: the parameters are XGB_PARAMS, unchanged.
TUNING_SETTING: Optional[Dict[str, Any]] = None

_MODEL_DIR  = os.path.join("data", "xgb_fixed", "model")
_MODEL_PATH = os.path.join(_MODEL_DIR, "xgb_fixed_recommender.json")


def _range_path(model_path: str) -> str:
    """Where the training range is saved: beside the model, as xgb saves it."""
    return xr._range_path(model_path)


def _tuning_path(model_path: str) -> str:
    """Where the tuning hook's record is saved: beside the model."""
    return os.path.splitext(model_path)[0] + ".tuning.json"


# ---------------------------------------------------------------------------
# Training rows
# ---------------------------------------------------------------------------

def training_rows(
    profiles: List[RunnerProfile],
    log_dir:  str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The training rows, their target and each row's runner id.

    The same rows as xgb's build_training_data, in the same order: every non-rest entry of every runner the
    log store holds, in load_all_runners order. X is xgb's first 28 columns (23 runner + 5 plan,
    xgb_recommender._runner_features and _plan_features); y is the continuous adherence_score.

    Returns:
        X: float32 array of shape (n_entries, 28)
        y: float32 array of shape (n_entries,)
        runner_ids: array of shape (n_entries,), the runner each row belongs to
    """
    store       = LogStore(log_dir=log_dir)
    profile_map = {p.runner_id: p for p in profiles}

    X_rows: List[np.ndarray] = []
    y_vals: List[float]      = []
    ids:    List[str]        = []

    all_logs = store.load_all_runners()
    require_profiles(all_logs, profile_map, "the profiles passed to xgb-fixed training_rows")
    for runner_id, entries in all_logs.items():
        entries = observed(entries)   # the plan-makers' view, rows and inputs alike
        runner_feat = xr._runner_features(profile_map[runner_id])
        for entry in entries:
            if entry.prescribed_activity_type == "rest":
                continue   # not a training row, as in xgb (xgb_recommender.build_training_data)
            plan_feat = xr._plan_features({
                "week_number":                 entry.week_number,
                "training_phase":              entry.training_phase,
                # the plan proposed, not the corrected plan executed
                **proposed_plan(entry),
            })
            X_rows.append(np.concatenate([runner_feat, plan_feat]))
            y_vals.append(float(entry.adherence_score))
            ids.append(runner_id)

    if not X_rows:
        raise ValueError(
            f"No log entries found in '{log_dir}'. "
            "Ensure pre-simulation training logs have been generated."
        )

    X = np.stack(X_rows, axis=0).astype(np.float32)
    y = np.array(y_vals, dtype=np.float32)
    return X, y, np.array(ids)


def build_training_data(
    profiles: List[RunnerProfile],
    log_dir:  str,
) -> Tuple[np.ndarray, np.ndarray]:
    """(X, y) as training_rows gives them: X of shape (n_entries, 28), y the adherence_score."""
    X, y, _ = training_rows(profiles, log_dir)
    return X, y


def _selection_rows(profile: RunnerProfile, candidates: List[dict]) -> np.ndarray:
    """The 28 inputs per candidate: the runner's 23 and the candidate's 5, in xgb's order."""
    return np.stack([xr._combined_features(profile, c) for c in candidates], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Tuning hook: select on the shared held-out runners, refit on all
# ---------------------------------------------------------------------------

def check_settings(settings: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The tuning settings, checked: exactly TUNING_N_SETTINGS of them, each over TUNING_TUNABLE only."""
    out = [dict(s) for s in settings]
    if len(out) != TUNING_N_SETTINGS:
        raise ValueError(f"the tuning search supplies {TUNING_N_SETTINGS} settings; got {len(out)}")
    for i, s in enumerate(out):
        bad = sorted(set(s) - set(TUNING_TUNABLE))
        if bad or not s:
            raise ValueError(f"tuning setting {i}: keys {sorted(s)}; each names only {list(TUNING_TUNABLE)}")
    return out


def select_setting(
    X:            np.ndarray,
    y:            np.ndarray,
    runner_ids:   np.ndarray,
    settings:     Sequence[Mapping[str, Any]],
    base_params:  Mapping[str, Any],
) -> Tuple[int, List[float], List[str]]:
    """
    Score each setting on the shared held-out runners and return the best one's index.

    Each setting is fitted on the rows of the training runners outside validation_runners(runner_ids) (the shared
    set: 9 of 48), with the input range fitted on those rows and applied to the held-out rows, and scored on the
    mean squared error over the held-out runners' rows. The lowest error wins; on an exact tie, the first in the
    settings' order (np.argmin).

    Returns:
        (index of the best setting, the mean squared error of each, the held-out runner ids, sorted)
    """
    settings = check_settings(settings)
    held     = validation_runners(runner_ids.tolist())
    is_held  = np.isin(runner_ids, sorted(held))
    X_fit, y_fit = X[~is_held], y[~is_held]
    rng      = ir.fit_range(X_fit, range(N_FIXED_FEATURES))
    X_fit    = ir.clip(X_fit, rng)
    X_val    = ir.clip(X[is_held], rng)
    y_val    = y[is_held]
    mse: List[float] = []
    for s in settings:
        model = xgb.XGBRegressor(**{**base_params, **s})
        model.fit(X_fit, y_fit)
        err = model.predict(X_val).astype(np.float64) - y_val.astype(np.float64)
        mse.append(float(np.mean(err ** 2)))
    return int(np.argmin(mse)), mse, sorted(held)


# ---------------------------------------------------------------------------
# The out-of-domain cut-off, xgb's pseudo-z
# ---------------------------------------------------------------------------

def out_of_domain_cutoff(X_train: np.ndarray) -> Dict[str, np.ndarray]:
    """
    The out-of-domain cut-off for this arm: pseudo-z with the arm's own training rows' mean and population SD, over
    its runner-side (context) inputs, the 23 runner columns (it has no history-built input); a column with SD 0 is
    not live. The cut-off is the training rows' maximum pseudo-|z| over the live columns; mean and SD are taken over
    the rows, in the rows' dtype.
    """
    R = np.asarray(X_train)[:, :N_RUNNER_FEATURES]
    mean, sd = R.mean(0), R.std(0)
    scale = np.where(sd > 0, 1 / np.where(sd > 0, sd, 1), 0.0)
    live  = scale != 0
    z     = ((R - mean) * scale)[:, live]
    return {"mean": mean, "scale": scale, "live": live, "cutoff": np.abs(z).max()}


def out_of_domain_runners(
    profiles: Iterable[RunnerProfile],
    cutoff:   Mapping[str, np.ndarray],
) -> List[str]:
    """The runners whose largest pseudo-|z| over the live runner columns exceeds the cut-off (strictly), sorted."""
    profiles = list(profiles)
    if not profiles:
        return []
    E = np.stack([xr._runner_features(p) for p in profiles], axis=0).astype(np.float32)
    z = np.abs((E - cutoff["mean"]) * cutoff["scale"])[:, cutoff["live"]]
    return sorted(p.runner_id for p, m in zip(profiles, z.max(1)) if m > cutoff["cutoff"])


# ---------------------------------------------------------------------------
# The recommender
# ---------------------------------------------------------------------------

class XGBFixedRecommender:
    """
    xgb-fixed: xgb's gradient-boosted regressor on xgb's 23 runner and 5 plan features, with no history.

    Usage:
        recommender = XGBFixedRecommender()
        recommender.train(profiles, log_dir="data/xgb_fixed/training_logs")
        best_plan = recommender.select_plan(profile, candidates, log_history)   # log_history is not read
    """

    def __init__(self, random_state: int = xr.XGB_PARAMS["random_state"]) -> None:
        self.model:       Optional[xgb.XGBRegressor] = None
        self._trained:    bool = False
        self.input_range: Optional[dict] = None   # the training rows' range, set by train()
        self.tuning:      Optional[dict] = None   # the tuning hook's record; None when trained at XGB_PARAMS
        # XGB_PARAMS with this model's seed, as xgb sets it
        self._params = xr.tuning_params({**xr.XGB_PARAMS, "random_state": random_state},
                                     {} if TUNING_SETTING is None else TUNING_SETTING)   # its own hook only

    # -- Training ------------------------------------------------------------

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir:  str,
        settings: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> None:
        """
        Train on the training logs in log_dir.

        Args:
            profiles: Runner profiles (for feature extraction).
            log_dir:  The independent pre-simulation training logs.
            settings: the eight tuning settings; None reads TUNING_SETTINGS, and if that is None too the model is
                      trained at XGB_PARAMS (xgb's current settings) with no selection.
        """
        if settings is None:
            settings = TUNING_SETTINGS
        print("[XGB-fixed] Building training dataset from logs...")
        X, y, runner_ids = training_rows(profiles, log_dir)
        params = dict(self._params)
        self.tuning = None
        if settings is not None:
            best, mse, held = select_setting(X, y, runner_ids, settings, self._params)
            chosen = check_settings(settings)[best]
            params.update(chosen)
            self.tuning = {"settings": check_settings(settings), "mse": mse, "chosen": best,
                           "held_out_runners": held, "refit_runners": len(set(runner_ids.tolist()))}
            print(f"[XGB-fixed] tuning setting {best} chosen on {len(held)} held-out runners; refitting on all.")
        # all 28 columns are bounded to these rows' range at selection; on these rows the clip changes nothing
        self.input_range = ir.fit_range(X, range(N_FIXED_FEATURES))
        X = ir.clip(X, self.input_range)
        print(f"[XGB-fixed] Training on {X.shape[0]} entries, {X.shape[1]} features...")
        self.model = xgb.XGBRegressor(**params)
        self.model.fit(X, y)
        self._trained = True
        print("[XGB-fixed] Training complete.")

    # -- Inference -----------------------------------------------------------

    def selection_inputs(self, profile: RunnerProfile, candidates: List[dict]) -> np.ndarray:
        """The rows select_plan scores: the 28 inputs per candidate, clipped to the training range."""
        if self.input_range is None:
            raise RuntimeError("XGBFixedRecommender has no training range: train() sets it, load() restores it")
        return ir.clip(_selection_rows(profile, candidates), self.input_range)

    def select_plan(
        self,
        profile:     RunnerProfile,
        candidates:  List[dict],
        log_history: Optional[List[PerformanceLog]] = None,
    ) -> dict:
        """
        Score each candidate and return the highest-scoring one.

        log_history is accepted for the drivers' shared call and not read (READS_HISTORY_AT_SELECTION).
        """
        if not self._trained or self.model is None:
            raise RuntimeError(
                "XGBFixedRecommender must be trained before calling select_plan(). "
                "Call recommender.train() first."
            )
        scores   = self.model.predict(self.selection_inputs(profile, candidates))
        best_idx = int(np.argmax(scores))
        return candidates[best_idx]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = _MODEL_PATH) -> None:
        """Save the model, with its training range and the tuning hook's record beside it."""
        if not self._trained or self.model is None:
            raise RuntimeError("Cannot save an untrained model.")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save_model(path)
        with open(_range_path(path), "w", encoding="utf-8") as f:
            json.dump(ir.to_json(self.input_range), f)
        with open(_tuning_path(path), "w", encoding="utf-8") as f:
            json.dump(self.tuning, f)
        print(f"[XGB-fixed] Model saved -> {path}")

    def load(self, path: str = _MODEL_PATH) -> None:
        """Load the model; a model saved without its training range is refused."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found at '{path}'. Run training first.")
        self.model = xgb.XGBRegressor(**self._params)
        self.model.load_model(path)
        rpath = _range_path(path)
        if not os.path.exists(rpath):
            raise FileNotFoundError(f"No training range at '{rpath}'; retrain.")
        with open(rpath, encoding="utf-8") as f:
            self.input_range = ir.from_json(json.load(f), rpath)
        tpath = _tuning_path(path)
        self.tuning = None
        if os.path.exists(tpath):
            with open(tpath, encoding="utf-8") as f:
                self.tuning = json.load(f)
        self._trained = True
        print(f"[XGB-fixed] Model loaded <- {path}")

    @property
    def is_trained(self) -> bool:
        """Return True if the model has been trained or loaded."""
        return self._trained
