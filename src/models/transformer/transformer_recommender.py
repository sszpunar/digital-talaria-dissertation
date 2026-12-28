"""
transformer_recommender.py
--------------------------
Digital Talaria – Transformer Model
Transformer Recommender

Implements a shallow Transformer encoder as the third recommendation
model in the Digital Talaria comparison study. Scores candidate training
plans for a given runner by attending over that runner's prior log history
and predicting the adherence score for each candidate.

Architecture:
    Input          : padded token sequence of shape (MAX_SEQ_LEN, TOKEN_DIM)
                     produced by sequence_encoder.encode_history()
    Projection     : Dense(D_MODEL) — projects TOKEN_DIM → D_MODEL
    Attention block: 2 × TransformerEncoderLayer
                        MultiHeadAttention(num_heads=4, key_dim=D_MODEL // 4)
                        + residual connection + LayerNorm
                        + FeedForward(D_FF) + residual + LayerNorm
    Pooling        : masked mean pooling over real (non-padding) positions
    Output head    : Dense(32, relu) → Dense(1, sigmoid)
                     Predicts adherence score ∈ [0.0, 1.0] for each candidate

Architecture decisions:
    2 layers, 4 heads — deep enough to capture multi-week temporal
    patterns across the 20-week program; shallow enough to train on
    5600 entries (40 runners × 20 weeks × 7 days) without overfitting.

    D_MODEL = 64 — gives each attention head a 16-dimensional key/query
    space, appropriate for the 25-dimensional input token. Larger values
    risk overfitting on the small training corpus.

    Masked mean pooling — averages only over real (non-padding) token
    positions, preventing padding zeros from diluting the sequence
    representation. Preferred over CLS-token pooling given the small
    training set size.

    Sigmoid output — constrains predictions to [0, 1], matching the
    adherence_score target range and enabling direct comparison with
    XGBoost and two-tower adherence outputs.

Training:
    Supervised regression on (sequence, adherence_score) pairs from
    independent pre-simulation logs. Loss: mean squared error.
    Optimizer: Adam, lr=0.001.
    Early stopping on validation MSE with patience=5.
    Validation: the shared held-out runners' rows
    (src/data_gen/validation_runners.py).

Inference:
    For each candidate plan, the runner's full log history is encoded as
    the context sequence. The candidate is appended to the sequence as
    the final token (at position MAX_SEQ_LEN - 1 if history is full).
    The model's predicted adherence score for that final token is used
    as the candidate ranking score. The highest-scoring candidate is
    selected.

References:
    Vaswani et al. (2017)      — Attention Is All You Need
    Kang & McAuley (2018)      — Self-Attentive Sequential Recommendation
    Kingma & Ba (2014)         — Adam optimizer
    Chen & Guestrin (2016)     — XGBoost (peer model reference)
    Daniels (2022)             — periodization phase structure (ch. 16)
"""

from __future__ import annotations

import os
# The declared start-up, in one place (src/models/keras_startup.py), before TensorFlow
# loads.
from src.models import keras_startup  # noqa: E402
keras_startup.configure()
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import numpy as np
import tensorflow as tf
import keras
from keras import layers
from typing import List, Optional, Tuple


from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.performance_log import PerformanceLog, proposed_plan
from src.data_gen.log_store import LogStore
from src.data_gen.validation_runners import validation_runners
from src.models.keras_inference import graph_inference
from src.models.stop_cause import format_stop_record, keras_stop_record
from src.models.transformer.sequence_encoder import (
    TOKEN_DIM,
    MAX_SEQ_LEN,
    encode_history,
    encode_candidate,
    place_candidate,
    normalize_sequence,
    normalize_token,
    corpus_statistics,
    normalization_path,
    save_normalization,
    load_normalization,
)

# ---------------------------------------------------------------------------
# Architecture hyperparameters
# ---------------------------------------------------------------------------

D_MODEL      = 64     # Projection dimension and attention model dimension
D_FF         = 128    # Feed-forward inner dimension (2 × D_MODEL)
NUM_HEADS    = 4      # Attention heads
NUM_LAYERS   = 2      # Transformer encoder layers
DROPOUT_RATE = 0.1    # Dropout in attention and feed-forward sub-layers
# The output head's hidden width, named so the tuning width multiplier can reach it.
HEAD_HIDDEN  = 32
# The tuning hook: src/tuning/tuning_harness.py records the setting here when it applies it in a trial's or a
# cell's own process (it sets D_MODEL, D_FF, HEAD_HIDDEN and DROPOUT_RATE, read at call time below). None:
# nothing is changed.
TUNING_SETTING = None

# Training hyperparameters
LEARNING_RATE    = 0.001
BATCH_SIZE       = 32
MAX_EPOCHS       = 100
EARLY_STOP_PAT   = 5     # Patience for early stopping on val MSE
# Validation is the shared held-out runners' rows (src/data_gen/validation_runners.py), not
# Keras's last fraction of the rows

# Default model save path
DEFAULT_MODEL_PATH = os.path.join("data", "transformer", "model",
                                  "transformer_recommender.weights.h5")


# ---------------------------------------------------------------------------
# Transformer encoder layer
# ---------------------------------------------------------------------------

class TransformerEncoderLayer(keras.layers.Layer):
    """
    Single Transformer encoder layer: multi-head self-attention followed
    by a position-wise feed-forward network, each with a residual
    connection and layer normalization (Pre-LN variant).

    Pre-LN (layer norm before sub-layer) is used instead of the original
    Post-LN because it provides more stable gradient flow on small datasets
    (Xiong et al., 2020).

    Args:
        d_model:      Model dimension (input and output).
        num_heads:    Number of attention heads. d_model must be divisible
                      by num_heads.
        d_ff:         Inner dimension of the feed-forward network.
        dropout_rate: Dropout probability applied in both sub-layers.
    """

    def __init__(
        self,
        d_model:      int,
        num_heads:    int,
        d_ff:         int,
        dropout_rate: float,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_ff         = d_ff
        self.dropout_rate = dropout_rate

        # Pre-LN attention sub-layer
        self.ln_1       = layers.LayerNormalization(epsilon=1e-6)
        self.attention  = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate,
        )
        self.drop_attn  = layers.Dropout(dropout_rate)

        # Pre-LN feed-forward sub-layer
        self.ln_2   = layers.LayerNormalization(epsilon=1e-6)
        self.ff_1   = layers.Dense(d_ff,   activation="relu")
        self.ff_2   = layers.Dense(d_model, activation=None)
        self.drop_ff = layers.Dropout(dropout_rate)

    def call(
        self,
        x:              tf.Tensor,
        padding_mask:   Optional[tf.Tensor] = None,
        training:       bool = False,
    ) -> tf.Tensor:
        """
        Forward pass for one Transformer encoder layer.

        Args:
            x:            Input tensor of shape (batch, seq_len, d_model).
            padding_mask: Boolean tensor of shape (batch, seq_len).
                          True = real token, False = padding.
                          Passed to attention as a boolean keep-mask.
            training:     Whether in training mode (affects dropout).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        # Pass the padding mask as the boolean KEEP-mask Keras expects
        # (True = attend). Keras casts attention_mask to bool
        # (multi_head_attention.py:674), so an additive bias (0 real, -1e9
        # padding) would become "attend to padding only".
        attn_mask = None
        if padding_mask is not None:
            # Shape: (batch, 1, 1, seq_len) — broadcast over heads and queries.
            attn_mask = tf.cast(padding_mask, tf.bool)[:, tf.newaxis, tf.newaxis, :]

        # Pre-LN attention sub-layer with residual
        x_norm = self.ln_1(x)
        attn_out = self.attention(
            query=x_norm,
            value=x_norm,
            key=x_norm,
            attention_mask=attn_mask,
            training=training,
        )
        x = x + self.drop_attn(attn_out, training=training)

        # Pre-LN feed-forward sub-layer with residual
        x_norm = self.ln_2(x)
        ff_out = self.ff_2(self.ff_1(x_norm))
        x = x + self.drop_ff(ff_out, training=training)

        return x

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model":      self.d_model,
            "num_heads":    self.num_heads,
            "d_ff":         self.d_ff,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ---------------------------------------------------------------------------
# Transformer recommender model
# ---------------------------------------------------------------------------

class TransformerRecommenderModel(keras.Model):
    """
    Full Transformer encoder recommender as a Keras model.

    Accepts a padded token sequence and optional padding mask and
    predicts an adherence score for the final (most recent) token
    position — which at inference time holds the candidate plan token.

    This model is not called directly; use TransformerRecommender
    which wraps it with train(), select_plan(), save(), and load().
    """

    def __init__(
        self,
        d_model:      int   = D_MODEL,
        num_heads:    int   = NUM_HEADS,
        d_ff:         int   = D_FF,
        num_layers:   int   = NUM_LAYERS,
        dropout_rate: float = DROPOUT_RATE,
        head_hidden:  int   = HEAD_HIDDEN,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.d_model      = d_model
        self.num_heads    = num_heads
        self.d_ff         = d_ff
        self.num_layers   = num_layers
        self.dropout_rate = dropout_rate

        # Project TOKEN_DIM → D_MODEL
        self.input_projection = layers.Dense(d_model, activation=None,
                                             name="input_projection")

        # Stack of Transformer encoder layers
        self.encoder_layers = [
            TransformerEncoderLayer(d_model, num_heads, d_ff,
                                    dropout_rate, name=f"encoder_{i}")
            for i in range(num_layers)
        ]

        # Final layer norm (applied after all encoder layers — Pre-LN style)
        self.final_ln = layers.LayerNormalization(epsilon=1e-6)

        # Output head: predict adherence score for the last sequence position
        self.head_dense  = layers.Dense(head_hidden, activation="relu", name="head_dense")
        self.head_output = layers.Dense(1, activation="sigmoid", name="output")
        self.head_dropout = layers.Dropout(dropout_rate)

    def call(
        self,
        inputs,
        training: bool = False,
    ) -> tf.Tensor:
        """
        Forward pass.

        Accepts inputs as either:
          - A tuple (sequences, padding_mask) when called from model.fit()
            or model.predict(), where Keras unpacks x=[seq, mask] into
            positional arguments.
          - A single sequence tensor when padding_mask is passed separately
            at inference time via direct model() calls.

        Args:
            inputs:   Either a tuple (sequences, padding_mask) where
                      sequences is float32 (batch, MAX_SEQ_LEN, TOKEN_DIM)
                      and padding_mask is bool (batch, MAX_SEQ_LEN), or a
                      single float32 sequence tensor when called directly.
            training: Whether in training mode.

        Returns:
            float32 Tensor of shape (batch, 1) — predicted adherence score
            for the last sequence position (the candidate token).
        """
        # Unpack tuple input produced by model.fit(x=[sequences, masks])
        if isinstance(inputs, (list, tuple)):
            sequences, padding_mask = inputs[0], inputs[1]
        else:
            sequences, padding_mask = inputs, None

        # Project input tokens to model dimension
        x = self.input_projection(sequences)   # (batch, seq_len, d_model)

        # Pass through stacked encoder layers
        for enc_layer in self.encoder_layers:
            x = enc_layer(x, padding_mask=padding_mask, training=training)

        x = self.final_ln(x)   # (batch, seq_len, d_model)

        # Extract the last sequence position — this is the candidate token
        # at inference time, or the most recent log entry during training.
        last_token = x[:, -1, :]   # (batch, d_model)

        # Output head
        out = self.head_dropout(last_token, training=training)
        out = self.head_dense(out)
        out = self.head_output(out)   # (batch, 1)

        return out

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "d_model":      self.d_model,
            "num_heads":    self.num_heads,
            "d_ff":         self.d_ff,
            "num_layers":   self.num_layers,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ---------------------------------------------------------------------------
# Training data builder
# ---------------------------------------------------------------------------

def build_training_data(
    profiles:  List[RunnerProfile],
    log_dir:   str,
    stats:     dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build (sequences, masks, targets, runner_ids) training arrays from PerformanceLog
    entries in the given log directory.

    For each log entry, the sequence context is all prior entries for that
    runner up to but not including the current entry. The current entry's
    candidate token is appended as the final sequence position. The target
    is the current entry's adherence_score.

    This framing teaches the model: "given this runner's history up to
    day N-1, predict how well they will adhere to day N's plan."

    Args:
        profiles: All runner profiles (for feature extraction lookup).
        log_dir:  Directory containing per-runner JSON log files.

    Returns:
        sequences: float32 array of shape (n_entries, MAX_SEQ_LEN, TOKEN_DIM)
        masks:     bool array of shape (n_entries, MAX_SEQ_LEN)
                   True = real token, False = padding
        targets:   float32 array of shape (n_entries,)
        runner_ids: str array of shape (n_entries,), each row's runner
    """
    store       = LogStore(log_dir=log_dir)
    profile_map = {p.runner_id: p for p in profiles}

    all_sequences: List[np.ndarray] = []
    all_masks:     List[np.ndarray] = []
    all_targets:   List[float]      = []
    all_runner_ids: List[str]       = []

    all_logs = store.load_all_runners()

    # A log runner with no profile raises: skipping it silently would drop
    # it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to transformer build_training_data")
    for runner_id, entries in all_logs.items():
        profile = profile_map[runner_id]   # required above: every log runner has a profile

        # Sort entries chronologically
        entries_sorted = pf.observed(sorted(entries, key=lambda e: (e.week_number, e.day_number)))   # the plan-makers' view, rows and inputs alike

        last_adherence  = 1.0
        last_actual_dist = 0.0
        # Each row is read at its week's read day, as select_plan reads it: the
        # history before the week, the parity set at (week, 1), and the rolling carry-over as it stood
        # at the week's first entry: the last non-rest entry before the week, which is what the selector
        # receives. (week, index of the week's first entry, carry-over then)
        week_start = (None, 0, last_adherence, last_actual_dist)

        for i, entry in enumerate(entries_sorted):
            if entry.week_number != week_start[0]:
                week_start = (entry.week_number, i, last_adherence, last_actual_dist)
            # Context: all entries before this one's week
            history = entries_sorted[:week_start[1]]

            if entry.prescribed_activity_type == "rest":
                # Rest is in no arm's selection pool and scores 1.0 by construction
                # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion. The entry stays in
                # later rows' history. The carry-over does not advance past it: the selector's last_adh and
                # last_dist move only on a non-rest day (the simulations' _run_week), so a rest day's 1.0 and
                # zero distance do not stand in for the last session.
                continue

            # The view on entries_sorted drops missed sessions, so a missed
            # session is no row, no history and no carry-over: the carry advances only on an observed non-rest
            # entry, as the selector's does.

            # Encode history as padded sequence
            # The parity set, in every token; at the week's read day
            parity = pf.parity_vector(entries_sorted, entry.week_number, 1)
            seq_tensor, mask_tensor = encode_history(profile, history, parity)
            seq_norm = normalize_sequence(seq_tensor, mask_tensor, stats)

            # Build the candidate token for this entry and place it at
            # the last sequence position
            candidate_dict = {
                "week_number":                 entry.week_number,
                "day_number":                  entry.day_number,
                "weekly_volume_at_entry_mi":   entry.weekly_volume_at_entry_mi,
                "training_phase":              entry.training_phase,
                # The plan proposed, not the corrected plan executed
                **proposed_plan(entry),
            }
            candidate_token = normalize_token(encode_candidate(
                profile, candidate_dict, week_start[2], week_start[3], parity
            ), stats)

            # Append the candidate after the history and mark it real.
            seq_np, mask_np = place_candidate(
                seq_norm.numpy(), mask_tensor.numpy(), candidate_token.numpy()
            )

            all_sequences.append(seq_np)
            all_masks.append(mask_np)
            all_targets.append(float(entry.adherence_score))
            all_runner_ids.append(runner_id)

            # Update rolling state for next iteration
            last_adherence   = entry.adherence_score
            last_actual_dist = entry.actual_distance_mi

    if not all_sequences:
        raise ValueError(
            f"No log entries found in '{log_dir}'. "
            "Ensure the pre-simulation has been run before training."
        )

    sequences = np.stack(all_sequences, axis=0).astype(np.float32)
    masks     = np.stack(all_masks,     axis=0)
    targets   = np.array(all_targets,   dtype=np.float32)

    return sequences, masks, targets, np.array(all_runner_ids)


# ---------------------------------------------------------------------------
# TransformerRecommender — public API
# ---------------------------------------------------------------------------

class TransformerRecommender:
    """
    Transformer-based recommender for Digital Talaria.

    Scores candidate training plans by attending over a runner's prior
    log history and predicting the adherence score for each candidate.
    Returns the highest-scoring candidate. One of three architecturally
    distinct models evaluated as peers in the Digital Talaria comparison
    study.

    Exposes the same train() / select_plan() / save() / load() interface
    as XGBRecommender, enabling symmetric simulation runners.

    Usage:
        recommender = TransformerRecommender()
        recommender.train(profiles, log_dir="data/transformer/training_logs")
        best_plan = recommender.select_plan(
            profile, candidates, log_history, last_adherence, last_distance
        )
    """

    def __init__(self) -> None:
        self.model:    Optional[TransformerRecommenderModel] = None
        self._trained: bool = False
        self.normalization: Optional[dict] = None   # training-corpus statistics
        self._forward = None   # graph-mode forward pass, built after train() / load()

    @property
    def is_trained(self) -> bool:
        """True if the model has been successfully trained."""
        return self._trained

    # -- Training ------------------------------------------------------------

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir:  str,
    ) -> None:
        """
        Build training data from independent pre-simulation logs and train
        the Transformer recommender via supervised regression.

        The held-out runners' rows validate, as in every
        early-stopping arm.
        Early stopping monitors validation MSE with patience=EARLY_STOP_PAT.

        Args:
            profiles: All runner profiles (needed for feature extraction).
            log_dir:  Directory containing independent pre-simulation logs
                      (data/transformer/training_logs).
        """
        # The shared held-out runners of the runners whose logs train this arm. The
        # training-corpus statistics, computed once and frozen, are over the other runners'
        # log entries, rest kept; they normalize every row, the held-out runners' too, and selection
        held_out = validation_runners(LogStore(log_dir=log_dir).load_all_runners())
        self.normalization = corpus_statistics(profiles, log_dir, held_out=held_out)
        print("[Transformer] Building training dataset from logs...")
        sequences, masks, targets, runner_ids = build_training_data(profiles, log_dir, self.normalization)
        is_val = np.isin(runner_ids, sorted(held_out))
        if not is_val.any() or is_val.all():
            raise ValueError(f"the held-out runners leave {int((~is_val).sum())} training and "
                             f"{int(is_val.sum())} validation rows of {len(is_val)}")
        print(
            f"[Transformer] Training on {int((~is_val).sum())} entries, validating on {int(is_val.sum())} "
            f"({len(held_out)} held-out runners)  "
            f"seq_len={sequences.shape[1]}  token_dim={sequences.shape[2]}"
        )

        self.model = TransformerRecommenderModel(
            d_model=D_MODEL,
            num_heads=NUM_HEADS,
            d_ff=D_FF,
            num_layers=NUM_LAYERS,
            dropout_rate=DROPOUT_RATE,
            head_hidden=HEAD_HIDDEN,
        )

        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss="mse",
            metrics=["mae"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOP_PAT,
                restore_best_weights=True,
                verbose=0,
            )
        ]

        # Build model by calling it once before fit()
        # Build model before fit() so save_weights() works correctly
        dummy_seq  = tf.zeros((1, MAX_SEQ_LEN, TOKEN_DIM), dtype=tf.float32)
        dummy_mask = tf.ones((1, MAX_SEQ_LEN), dtype=tf.bool)
        _ = self.model((dummy_seq, dummy_mask), training=False)

        self.model.fit(
            x=[sequences[~is_val], masks[~is_val]],
            y=targets[~is_val],
            batch_size=BATCH_SIZE,
            epochs=MAX_EPOCHS,
            validation_data=([sequences[is_val], masks[is_val]], targets[is_val]),
            callbacks=callbacks,
            verbose="auto",
        )

        self._trained = True
        self._forward = graph_inference(self.model, (dummy_seq, dummy_mask))
        epochs_run = len(self.model.history.history["loss"])
        print(f"[Transformer] Training complete. Epochs run: {epochs_run}")
        # What ended training, read from the EarlyStopping callback after fit
        self.stop_record = keras_stop_record(callbacks[0], epochs_run, MAX_EPOCHS)
        print(f"[Transformer] {format_stop_record(self.stop_record)}")

    # -- Inference -----------------------------------------------------------

    def select_plan(
        self,
        profile:             RunnerProfile,
        candidates:          List[dict],
        log_history:         List[PerformanceLog],
        last_adherence:      float,
        last_actual_distance: float,
    ) -> dict:
        """
        Score each candidate plan and return the highest-scoring one.

        For each candidate, the runner's log history is used as the
        context sequence. The candidate is placed at the last sequence
        position and scored independently. The candidate with the highest
        predicted adherence score is returned.

        Args:
            profile:              Runner profile for feature extraction.
            candidates:           List of candidate plan dicts (7 per week).
            log_history:          All prior PerformanceLog entries for this
                                  runner in chronological order.
            last_adherence:       Most recent adherence score (used to seed
                                  the candidate token's adherence features).
            last_actual_distance: Most recent actual distance completed.

        Returns:
            The candidate dict with the highest predicted adherence score.

        Raises:
            RuntimeError: If called before train().
        """
        if not self._trained or self.model is None:
            raise RuntimeError(
                "TransformerRecommender must be trained before calling "
                "select_plan(). Call recommender.train() first."
            )

        if not candidates:
            raise ValueError("candidates list must not be empty.")
        if self.normalization is None:
            raise RuntimeError(
                "No training-corpus normalization statistics: they are computed "
                "by train() and restored by load(), never from the sequence scored."
            )

        # Encode the runner's history as the shared context sequence
        # The parity set at the pool's read day, in every token
        parity = pf.parity_vector(log_history, *pf.pool_read_day(candidates))
        seq_tensor, mask_tensor = encode_history(profile, log_history, parity)
        seq_norm = normalize_sequence(seq_tensor, mask_tensor, self.normalization)

        seq_np  = seq_norm.numpy()
        mask_np = mask_tensor.numpy()

        scores: List[float] = []

        for candidate in candidates:
            candidate_token = normalize_token(encode_candidate(
                profile, candidate, last_adherence, last_actual_distance, parity
            ), self.normalization)

            # Append the candidate after the history
            seq_with_candidate, mask_with_candidate = place_candidate(
                seq_np, mask_np, candidate_token.numpy()
            )

            # Score this candidate — batch size 1
            seq_batch  = tf.constant(seq_with_candidate[np.newaxis],   dtype=tf.float32)
            mask_batch = tf.constant(mask_with_candidate[np.newaxis],  dtype=tf.bool)

            score = self._forward(seq_batch, mask_batch).numpy()[0, 0]

            scores.append(float(score))

        best_idx = int(np.argmax(scores))
        return candidates[best_idx]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """
        Save the trained Transformer model to disk in Keras native format.

        Args:
            path: File path ending in .weights.h5. Parent directories
                  are created if they do not exist.

        Raises:
            RuntimeError: If called before train().
        """
        if not self._trained or self.model is None:
            raise RuntimeError(
                "Cannot save an untrained model. Call train() first."
            )
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_weights(path)
        # Training-corpus statistics, frozen at train(), beside the weights
        save_normalization(self.normalization, normalization_path(path))
        print(f"[Transformer] Model saved -> {path}")

    def load(self, path: str = DEFAULT_MODEL_PATH) -> None:
        """
        Load a previously saved Transformer model from disk.

        Args:
            path: File path to a .weights.h5 file saved by save().

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No saved model found at '{path}'. "
                "Run the Transformer simulation first to generate a model."
            )
        # Reconstruct the model architecture and load saved weights.
        # Avoids keras.models.load_model() which requires custom_objects
        # registration that varies across Keras versions.
        self.model = TransformerRecommenderModel(
            d_model=D_MODEL,
            num_heads=NUM_HEADS,
            d_ff=D_FF,
            num_layers=NUM_LAYERS,
            dropout_rate=DROPOUT_RATE,
            head_hidden=HEAD_HIDDEN,
        )
        # Build the model by calling it once before loading weights
        dummy_seq  = tf.zeros((1, MAX_SEQ_LEN, TOKEN_DIM), dtype=tf.float32)
        dummy_mask = tf.ones((1, MAX_SEQ_LEN), dtype=tf.bool)
        _ = self.model((dummy_seq, dummy_mask), training=False)
        self.model.load_weights(path)
        norm_path = normalization_path(path)
        if not os.path.exists(norm_path):
            raise FileNotFoundError(
                f"No normalization statistics at '{norm_path}' beside the Transformer weights."
            )
        self.normalization = load_normalization(norm_path)
        self._trained = True
        self._forward = graph_inference(self.model, (dummy_seq, dummy_mask))
        print(f"[Transformer] Model loaded <- {path}")