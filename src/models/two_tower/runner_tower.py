"""
runner_tower.py
---------------
Digital Talaria – Runner Tower Encoder

Implements the runner tower of the constraint-aware hybrid two-tower
collaborative filtering architecture described in Chapter 3, Novel
Algorithmic Design. The runner tower encodes each synthetic runner's
physiological, anthropometric, and lifestyle attributes into a dense
32-dimensional embedding vector for use in contrastive loss alignment
with the plan tower.

Architecture:
    Input layer   : continuous + ordinal features (normalized)
                    + categorical embedding (gender)
    Hidden layer 1: Dense(64, activation='relu') + BatchNormalization + Dropout
    Hidden layer 2: Dense(32, activation='relu') + BatchNormalization + Dropout
    Output layer  : Dense(32, activation=None) -- L2-normalized embedding

References:
    Covington et al. (2016) -- two-tower architecture for recommendation
    He et al. (2017)        -- neural collaborative filtering
    Zhang et al. (2019)     -- deep learning based recommender systems
"""

import os
# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow loads.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from typing import List, Optional, Tuple

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.wearable_data import WearableData
from src.models import input_range as ir
from src.data_gen import near_zero_variance as nzv

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

EMBEDDING_DIM  = 32   # Output embedding dimension (both towers)
HIDDEN_LAYER_1 = 64   # First hidden layer size
HIDDEN_LAYER_2 = 32   # Second hidden layer size
DROPOUT_RATE   = 0.2  # Dropout for regularization
# Set by src/tuning/tuning_harness.py when it applies a setting in a trial's or a study-run cell's own process: it sets
# HIDDEN_LAYER_1, HIDDEN_LAYER_2 (both towers' hidden widths: build_plan_tower reads them from this module) and
# DROPOUT_RATE, which the builders read at call time. EMBEDDING_DIM is shared between the towers and is not scaled.
# None by default.
TUNING_SETTING = None

# Categorical vocabulary definitions: gender only; terrain_preference and device_use, which no other baseline reads,
# are not read
GENDER_VOCAB       = ["F", "M"]

# Embedding dimensions for each categorical feature
# Rule of thumb: min(50, (vocab_size + 1) // 2) -- kept small given vocab sizes
GENDER_EMBED_DIM       = 2

# Continuous feature count (11 numeric + 5 ordinal + 5 preference + prior injury = 22 total)
# Numeric breakdown: age, bmi, resting_hr_bpm, vo2_proxy, weekly_mileage_baseline_mi,
# prior_5k_time_min, prior_10k_time_min, prior_half_marathon_time_min,
# prior_marathon_time_min, goal_marathon_time_min, sleep_hours_avg
# The baseline runner contract (logreg's 23 fields)
N_CONTINUOUS_FEATURES = 23   # training_age_years is the last (idx 22)

# The runner tower's continuous input: those profile features, then the 7
# parity features at the row's read day
N_RUNNER_CONTINUOUS = N_CONTINUOUS_FEATURES + pf.N_PARITY_FEATURES

EXPERIENCE_VOCAB     = ["novice", "intermediate", "advanced"]
TOTAL_ACTIVITY_COUNT = 12


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_continuous_features(
    profile:  RunnerProfile,
    wearable: Optional['WearableData'] = None,
) -> np.ndarray:
    """
    Extract and return the N_CONTINUOUS_FEATURES (22) continuous and ordinal
    feature values from a RunnerProfile as a float32 numpy array.

    Feature order is fixed and must remain consistent across training,
    inference, and evaluation. Total: 11 numeric + 5 ordinal + 5 preference + 1 = 22.
    The fields logreg's _runner_features reads, and no others.

    Nullable prior race time fields use a 0.0 sentinel when None. The array
    is z-score normalized across the population before entering the tower, so
    0.0 sits below the population mean and the model learns to treat it as
    "no race history at this distance" rather than a fast or slow time.

    Continuous (11):
        idx  0 -- age
        idx  1 -- bmi
        idx  2 -- resting_hr_bpm              (wearable override if available)
        idx  3 -- vo2_proxy                   (wearable override if available)
        idx  4 -- weekly_mileage_baseline_mi
        idx  5 -- prior_5k_time_min           (0.0 if None)
        idx  6 -- prior_10k_time_min          (0.0 if None)
        idx  7 -- prior_half_marathon_time_min (0.0 if None)
        idx  8 -- prior_marathon_time_min     (0.0 if None)
        idx  9 -- goal_marathon_time_min      (always set)
        idx 10 -- sleep_hours_avg             (wearable override if available)

    Ordinal (5):
        idx 11 -- sleep_quality_1to5          (wearable override if available)
        idx 12 -- stress_level_1to5
        idx 13 -- biomech_strength_1to5
        idx 14 -- flexibility_1to5
        idx 15 -- joint_mobility_1to5

    Preference (5):
        idx 16 -- preferred_max_rpe / 10.0
        idx 17 -- available_days_per_week / 7.0
        idx 18 -- prefers_low_impact (0 or 1)
        idx 19 -- n_excluded_activities / 12.0
        idx 20 -- experience_level encoded (novice=0, intermediate=1, advanced=2)

    Prior injury (1):
        idx 21 -- prior_injury_12mo (0 or 1)

    Training age (1):
        idx 22 -- training_age_years

    Args:
        profile:  RunnerProfile instance.
        wearable: Optional WearableData for dynamic metric overrides.

    Returns:
        float32 numpy array of shape (N_CONTINUOUS_FEATURES,).
    """
    prefs    = profile.preferences
    excluded = set(prefs.excluded_activity_types)
    if prefs.prefers_low_impact:
        excluded |= {"interval", "speed_workout", "incline_repeat"}

    w       = wearable.to_feature_vector_supplement() if wearable else {}
    exp_idx = (
        EXPERIENCE_VOCAB.index(prefs.experience_level)
        if prefs.experience_level in EXPERIENCE_VOCAB
        else 0
    )

    return np.array([
        # Continuous features (0–10)
        float(profile.age),
        float(profile.bmi),
        float(w.get("resting_hr_bpm")   or profile.resting_hr_bpm),
        float(w.get("vo2_max_estimate") or profile.vo2_proxy),
        float(profile.weekly_mileage_baseline_mi),
        # Prior race times — 0.0 sentinel when no race history at this distance
        float(profile.prior_5k_time_min)            if profile.prior_5k_time_min            is not None else 0.0,
        float(profile.prior_10k_time_min)           if profile.prior_10k_time_min           is not None else 0.0,
        float(profile.prior_half_marathon_time_min) if profile.prior_half_marathon_time_min is not None else 0.0,
        float(profile.prior_marathon_time_min)      if profile.prior_marathon_time_min      is not None else 0.0,
        # Goal time — always set, no sentinel needed
        float(profile.goal_marathon_time_min),
        float(w.get("sleep_hours_dynamic") or profile.sleep_hours_avg),
        # Ordinal features (11–15)
        float(w.get("sleep_quality_dynamic") or profile.sleep_quality_1to5),
        float(profile.stress_level_1to5),
        float(profile.biomech_strength_1to5),
        float(profile.flexibility_1to5),
        float(profile.joint_mobility_1to5),
        # Preference features (16–20)
        float(prefs.preferred_max_rpe)       / 10.0,
        float(prefs.available_days_per_week) / 7.0,
        float(prefs.prefers_low_impact),
        float(len(excluded))                 / float(TOTAL_ACTIVITY_COUNT),
        float(exp_idx),
        # Previous running injury, last 12 months (binary).
        #
        # Appended last so every existing index is unchanged. Added to all
        # five extractors together: these share a runner-representation
        # contract, so no architecture reads a signal the others lack.
        float(profile.prior_injury_12mo),
        # Training age in years, as TFN's graph encoder reads it (graph_encoder._extract_node_features: the raw
        # float; this model scales it as it scales its other columns). The generator uses this field in each
        # runner's dose response.
        float(profile.training_age_years),
    ], dtype=np.float32)


def extract_categorical_indices(profile: RunnerProfile) -> Tuple[int]:
    """
    Extract categorical feature indices for embedding lookup.

    Gender only.

    Returns:
        Tuple of (gender_idx,)
    """
    gender_idx       = GENDER_VOCAB.index(profile.gender)
    return (gender_idx,)


def profiles_to_tensors(
    profiles: List[RunnerProfile],
    parity:   np.ndarray,
    stats:    Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Convert a list of RunnerProfile objects into model-ready tensors.

    stats, when given, is the (mean, SD) of each continuous feature over
    the pretraining rows (two_tower_pretrain), and the features are
    normalized with it exactly as the pretraining normalized them.
    Without it they are z-scored over profiles itself, which is
    meaningful only for several profiles: one profile normalizes to zero.

    stats is (mean, SD, lo, hi). The profile's continuous features are bounded to [lo, hi], the pretraining
    rows' range, before they are normalized; the parity features are not bounded.

    parity is each profile's parity vector (parity_features.parity_vector)
    at its row's read day, shape (n, N_PARITY_FEATURES). It is appended to
    the continuous features and normalized with them. It is
    required: a default would be a history-blind input that looks wired.

    Returns:
        continuous_tensor   : shape (n, N_RUNNER_CONTINUOUS) -- normalized
                              continuous features, the parity features last
        gender_tensor       : shape (n,)    -- gender indices
    """
    profile_block = np.stack(
        [extract_continuous_features(p) for p in profiles], axis=0
    )
    parity = np.asarray(parity)
    if parity.shape != (len(profiles), pf.N_PARITY_FEATURES):
        raise ValueError(f"parity must have shape ({len(profiles)}, {pf.N_PARITY_FEATURES}); got {parity.shape}")
    if stats is not None:   # within the pretraining rows' range
        # A fifth element, the pretraining's mask of flagged columns, is read when given.
        if len(stats) not in (4, 5):
            raise ValueError("stats is (mean, SD, lo, hi): the training range is required with the statistics")
        profile_block = ir.clip(profile_block, {"columns": np.arange(profile_block.shape[1]),
                                                "lo": stats[2], "hi": stats[3]})
    continuous = np.concatenate([profile_block, parity.astype(profile_block.dtype)], axis=1)

    # Normalize continuous features to zero mean, unit variance: with the
    # pretraining rows' statistics when given, else over profiles itself.
    # 0.0 sentinels for null race times will normalize to a negative value,
    # which the model learns to interpret as absence of race history.
    if stats is None:
        mean = continuous.mean(axis=0)
        std  = continuous.std(axis=0) + 1e-8  # epsilon prevents division by zero
    else:
        continuous = continuous.astype(np.float32)   # as the pretraining stacks its rows
        mean, std  = stats[0], stats[1] + 1e-8
    continuous_norm = (continuous - mean) / std
    if stats is not None and len(stats) == 5:   # as TFN: a flagged column gets scale 0
        continuous_norm = nzv.zero_flagged(continuous_norm, stats[4])

    cats             = [extract_categorical_indices(p) for p in profiles]
    gender_idx       = np.array([c[0] for c in cats], dtype=np.int32)

    return (
        tf.constant(continuous_norm,  dtype=tf.float32),
        tf.constant(gender_idx,       dtype=tf.int32),
    )


# ---------------------------------------------------------------------------
# Runner tower model
# ---------------------------------------------------------------------------

class RunnerTower(keras.Model):
    """
    Runner tower encoder for the Digital Talaria two-tower architecture.

    Encodes a runner's physiological, anthropometric, and lifestyle
    attributes into a 32-dimensional L2-normalized embedding vector.

    Input:
        continuous_input   : (batch, N_RUNNER_CONTINUOUS) normalized continuous + ordinal features
        gender_input       : (batch,)    gender index

    Output:
        embedding: (batch, 32) L2-normalized runner embedding
    """

    def __init__(
        self,
        embedding_dim: int   = EMBEDDING_DIM,
        hidden_1:      int   = HIDDEN_LAYER_1,
        hidden_2:      int   = HIDDEN_LAYER_2,
        dropout_rate:  float = DROPOUT_RATE,
        name:          str   = "runner_tower",
    ):
        super().__init__(name=name)

        self.embedding_dim = embedding_dim

        # -- Categorical embedding layers ------------------------------------
        self.gender_embedding = layers.Embedding(
            input_dim=len(GENDER_VOCAB),
            output_dim=GENDER_EMBED_DIM,
            name="gender_embedding",
        )

        # -- Concatenation ---------------------------------------------------
        self.concat = layers.Concatenate(name="feature_concat")

        # -- Hidden layer 1 --------------------------------------------------
        self.dense_1   = layers.Dense(hidden_1, activation="relu", name="dense_1")
        self.bn_1      = layers.BatchNormalization(name="bn_1")
        self.dropout_1 = layers.Dropout(dropout_rate, name="dropout_1")

        # -- Hidden layer 2 --------------------------------------------------
        self.dense_2   = layers.Dense(hidden_2, activation="relu", name="dense_2")
        self.bn_2      = layers.BatchNormalization(name="bn_2")
        self.dropout_2 = layers.Dropout(dropout_rate, name="dropout_2")

        # -- Output projection -----------------------------------------------
        self.output_projection = layers.Dense(
            embedding_dim,
            activation=None,
            name="runner_embedding_projection",
        )

    def call(
        self,
        inputs:   Tuple[tf.Tensor, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        """
        Forward pass through the runner tower.

        Args:
            inputs  : tuple of (continuous, gender)
            training: whether in training mode (affects dropout and batch norm)

        Returns:
            L2-normalized embedding tensor of shape (batch, 32)
        """
        continuous, gender = inputs

        # Embed categorical features
        gender_emb       = self.gender_embedding(gender)

        # Concatenate all features
        x = self.concat([
            continuous,
            gender_emb,
        ])

        # Hidden layer 1
        x = self.dense_1(x)
        x = self.bn_1(x, training=training)
        x = self.dropout_1(x, training=training)

        # Hidden layer 2
        x = self.dense_2(x)
        x = self.bn_2(x, training=training)
        x = self.dropout_2(x, training=training)

        # Project to embedding space
        x = self.output_projection(x)

        # L2 normalize -- places all embeddings on unit hypersphere,
        # enabling cosine similarity comparison with plan tower embeddings
        embedding = tf.nn.l2_normalize(x, axis=-1)
        return embedding

    def get_config(self) -> dict:
        return {
            "embedding_dim": self.embedding_dim,
            "hidden_1":      HIDDEN_LAYER_1,
            "hidden_2":      HIDDEN_LAYER_2,
            "dropout_rate":  DROPOUT_RATE,
        }


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------

def build_runner_tower(
    embedding_dim: int = EMBEDDING_DIM,
) -> RunnerTower:
    """
    Instantiate and return a RunnerTower with default architecture.

    Args:
        embedding_dim: Output embedding dimension. Default 32.

    Returns:
        Uncompiled RunnerTower model instance.
    """
    # The hidden widths and dropout are read here, at call time, so a tuning setting reaches them (the
    # constructor's defaults are bound at its definition).
    return RunnerTower(embedding_dim=embedding_dim, hidden_1=HIDDEN_LAYER_1, hidden_2=HIDDEN_LAYER_2,
                       dropout_rate=DROPOUT_RATE)