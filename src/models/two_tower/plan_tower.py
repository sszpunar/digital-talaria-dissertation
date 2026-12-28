"""
plan_tower.py
-------------
Digital Talaria – Week 4 Deliverable
Plan Tower Encoder

Implements the plan tower of the constraint-aware hybrid two-tower
collaborative filtering architecture described in Chapter 3, Novel
Algorithmic Design. The plan tower encodes training plan attributes
into a dense 32-dimensional L2-normalized embedding vector aligned
with the runner tower embedding space via contrastive loss.

Architecture:
    Input layer   : continuous features (RPE, weekly volume, week number)
                    + categorical embeddings (activity_type, training_phase)
    Hidden layer 1: Dense(64, activation='relu') + BatchNormalization + Dropout
    Hidden layer 2: Dense(32, activation='relu') + BatchNormalization + Dropout
    Output layer  : Dense(32, activation=None) — L2-normalized embedding

References:
    Covington et al. (2016) — two-tower architecture for recommendation
    He et al. (2017)        — neural collaborative filtering
    Zhang et al. (2019)     — deep learning based recommender systems
    Daniels (2022)             — periodization phase structure (ch. 16)
"""

import os
# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow
# loads.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from typing import List, Optional, Tuple, Dict

from src.data_gen.performance_log import (
    PerformanceLog,
    PHASE_SCHEDULE,
    VALID_ACTIVITY_TYPES,
)
from src.models.two_tower.runner_tower import EMBEDDING_DIM, HIDDEN_LAYER_1, HIDDEN_LAYER_2, DROPOUT_RATE
from src.models.two_tower import runner_tower as _runner_tower   # the hook's constants, read at call time
from src.models import input_range as ir
from src.data_gen import near_zero_variance as nzv

# ---------------------------------------------------------------------------
# Architecture constants
# ---------------------------------------------------------------------------

# Categorical vocabulary definitions
ACTIVITY_TYPE_VOCAB = sorted(VALID_ACTIVITY_TYPES)   # 12 values, sorted for stability
TRAINING_PHASE_VOCAB = ["base", "build", "peak", "taper"]

# Embedding dimensions
ACTIVITY_TYPE_EMBED_DIM  = 4    # 12 activity types
TRAINING_PHASE_EMBED_DIM = 2    # 4 phases

# Continuous feature count
# prescribed_rpe_target, prescribed_weekly_volume_mi, week_number
# Only what the week executes: the pick applies its activity and RPE target
# to every active day of its own class (running or non-running),
# each day keeping its own day number, distance,
# duration and entry volume, so those four are not plan features.
N_PLAN_CONTINUOUS_FEATURES = 3


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def plan_dict_to_tensors(
    plans: List[Dict],
    stats: Optional[Tuple[np.ndarray, ...]] = None,
) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
    """
    Convert a list of plan attribute dicts into model-ready tensors.
    Useful for inference when generating new recommendations without
    a full PerformanceLog object.

    Each dict must contain:
        prescribed_rpe_target, prescribed_weekly_volume_mi, week_number,
        prescribed_activity_type, training_phase
    Other keys are ignored.

    stats, when given, is the (mean, SD) of each continuous feature over
    the pretraining rows (two_tower_pretrain), and the features are
    normalized with it exactly as the pretraining normalized them.
    Without it they are z-scored over plans itself, which is meaningful
    only for several plans: a one-element list normalizes to zero.

    stats is (mean, SD, lo, hi). The continuous features are bounded
    to [lo, hi], the pretraining rows' range, before they are normalized.

    Returns:
        Same tuple structure as logs_to_tensors.
    """
    continuous = np.array([
        [
            float(p["prescribed_rpe_target"]),
            p["prescribed_weekly_volume_mi"],
            float(p["week_number"]),
        ]
        for p in plans
    ], dtype=np.float32)

    if stats is None:
        mean = continuous.mean(axis=0)
        std  = continuous.std(axis=0) + 1e-8
    else:
        # A fifth element, the pretraining's mask of flagged columns, is read when given.
        if len(stats) not in (4, 5):   # within the pretraining rows' range
            raise ValueError("stats is (mean, SD, lo, hi): the training range is required with the statistics")
        continuous = ir.clip(continuous, {"columns": np.arange(continuous.shape[1]),
                                          "lo": stats[2], "hi": stats[3]})
        mean, std = stats[0], stats[1] + 1e-8
    continuous_norm = (continuous - mean) / std
    if stats is not None and len(stats) == 5:   # as TFN: a flagged column gets scale 0
        continuous_norm = nzv.zero_flagged(continuous_norm, stats[4])

    activity_idx = np.array(
        [ACTIVITY_TYPE_VOCAB.index(p["prescribed_activity_type"]) for p in plans],
        dtype=np.int32,
    )
    phase_idx = np.array(
        [TRAINING_PHASE_VOCAB.index(p["training_phase"]) for p in plans],
        dtype=np.int32,
    )

    return (
        tf.constant(continuous_norm, dtype=tf.float32),
        tf.constant(activity_idx,   dtype=tf.int32),
        tf.constant(phase_idx,      dtype=tf.int32),
    )


# ---------------------------------------------------------------------------
# Plan tower model
# ---------------------------------------------------------------------------

class PlanTower(keras.Model):
    """
    Plan tower encoder for the Digital Talaria two-tower architecture.

    Encodes training plan attributes into a 32-dimensional L2-normalized
    embedding vector aligned with the runner tower embedding space.

    Input:
        continuous_input    : (batch, 3)  normalized continuous plan features
        activity_type_input : (batch,)    activity type index
        training_phase_input: (batch,)    training phase index

    Output:
        embedding: (batch, 32) L2-normalized plan embedding
    """

    def __init__(
        self,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_1: int = HIDDEN_LAYER_1,
        hidden_2: int = HIDDEN_LAYER_2,
        dropout_rate: float = DROPOUT_RATE,
        name: str = "plan_tower",
    ):
        super().__init__(name=name)

        self.embedding_dim = embedding_dim

        # -- Categorical embedding layers ------------------------------------
        self.activity_type_embedding = layers.Embedding(
            input_dim=len(ACTIVITY_TYPE_VOCAB),
            output_dim=ACTIVITY_TYPE_EMBED_DIM,
            name="activity_type_embedding",
        )
        self.training_phase_embedding = layers.Embedding(
            input_dim=len(TRAINING_PHASE_VOCAB),
            output_dim=TRAINING_PHASE_EMBED_DIM,
            name="training_phase_embedding",
        )

        # -- Concatenation ---------------------------------------------------
        self.concat = layers.Concatenate(name="plan_feature_concat")

        # -- Hidden layer 1 --------------------------------------------------
        self.dense_1   = layers.Dense(hidden_1, activation="relu", name="plan_dense_1")
        self.bn_1      = layers.BatchNormalization(name="plan_bn_1")
        self.dropout_1 = layers.Dropout(dropout_rate, name="plan_dropout_1")

        # -- Hidden layer 2 --------------------------------------------------
        self.dense_2   = layers.Dense(hidden_2, activation="relu", name="plan_dense_2")
        self.bn_2      = layers.BatchNormalization(name="plan_bn_2")
        self.dropout_2 = layers.Dropout(dropout_rate, name="plan_dropout_2")

        # -- Output projection -----------------------------------------------
        self.output_projection = layers.Dense(
            embedding_dim,
            activation=None,
            name="plan_embedding_projection",
        )

    def call(
        self,
        inputs: Tuple[tf.Tensor, tf.Tensor, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        """
        Forward pass through the plan tower.

        Args:
            inputs  : tuple of (continuous, activity_type, training_phase)
            training: whether in training mode (affects dropout and batch norm)

        Returns:
            L2-normalized embedding tensor of shape (batch, 32)
        """
        continuous, activity_type, training_phase = inputs

        # Embed categorical features
        activity_emb = self.activity_type_embedding(activity_type)
        phase_emb    = self.training_phase_embedding(training_phase)

        # Concatenate all features
        x = self.concat([continuous, activity_emb, phase_emb])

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

        # L2 normalize — aligns with runner tower embedding space
        # enabling cosine similarity for runner-plan matching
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

def build_plan_tower(
    embedding_dim: int = EMBEDDING_DIM,
) -> PlanTower:
    """
    Instantiate and return a PlanTower with default architecture.

    Args:
        embedding_dim: Output embedding dimension. Default 32.
                       Must match the runner tower embedding dimension.

    Returns:
        Uncompiled PlanTower model instance.
    """
    # the hidden widths and dropout read from runner_tower at call time, where the tuning hook sets them
    # (this module's own names were copied at import).
    return PlanTower(embedding_dim=embedding_dim, hidden_1=_runner_tower.HIDDEN_LAYER_1,
                     hidden_2=_runner_tower.HIDDEN_LAYER_2, dropout_rate=_runner_tower.DROPOUT_RATE)