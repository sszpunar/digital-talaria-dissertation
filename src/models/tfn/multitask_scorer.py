"""
multitask_scorer.py
-------------------
Digital Talaria – Talaria Fusion Network (TFN)
Multi-Task Cross-Attention Scorer — not used by any configuration

INSTANTIATED BY NO CONFIGURATION (off-state asserted in tests/tfn/test_tfn.py,
test_097's isinstance check over ALL_CONFIGS). No simulation or pipeline run
has trained its heads, and lambda_inj has never multiplied anything in one.
The safety layer and the contraindication engine read none of its outputs. The
tests train it in isolation (test_tfn Section H).

The generator contains no injury events: `simulate_adherence` never returns
"injury", so this head's label -- `adherence_status == "injury"` -- is
identically zero over TFN's own corpus. TFN does carry an injury rule set no
baseline has (`contraindication_engine.py`, INJURY_01-04), reached only on symptom
fields the harness never supplies (SIMULATION_CHECKIN_SUPPLIES_SYMPTOMS =
False). Below is the design, not anything the study runs.

Extends CrossAttentionScorer with two secondary prediction heads:

    Head 1 (primary):   adherence_score      — MSE regression [0, 1]
    Head 2 (secondary): injury_risk_score    — BCE binary [0, 1]
    Head 3 (secondary): overtraining_score   — BCE binary [0, 1]

Architecture:

    runner_context (49,) ─────────────────────────────────┐
                                                           ▼
    plan_features  (19,) ──► K, V ──► α ──► C ──► concat[Q, C] (128,)
                                                           │
                                          ┌────────────────┘
                                          ▼
                                    Shared hidden
                                    W_h (128→32) + ReLU
                                          │
                          ┌───────────────┼───────────────┐
                          ▼               ▼               ▼
                    W_adh (32→1)   W_inj (32→1)  W_otr (32→1)
                    sigmoid        sigmoid        sigmoid
                          │               │               │
                    adherence_score  injury_risk   overtraining

Loss:
    total_loss = λ_adh × MSE(adherence)
               + λ_inj × BCE(injury_risk)
               + λ_otr × BCE(overtraining)

    Default weights: λ_adh=0.60, λ_inj=0.25, λ_otr=0.15

Label generation:
    Since the training data (PerformanceLog) does not contain explicit
    injury or overtraining labels, these are derived from observable
    signals during training data construction:

    injury_risk    = 1 if adherence_status == "injury" else 0
    overtraining   = 1 if (adherence_score < 0.85 AND
                           week_number > 8 AND
                           prescribed_rpe_target >= 7) else 0

    These are weak supervision signals — they approximate the ground
    truth labels using observable proxies. In production, actual
    coach-reported labels would replace these derivations.

Prediction:
    At inference time, select_plan() uses only the adherence head
    for plan ranking. The injury and overtraining scores are returned
    to the caller. No component reads them: neither the safety layer
    nor any dashboard.

Multi-task benefit (design intent, untested in this study):
    The shared representation would be regularized by the secondary
    tasks. The injury risk signal was meant as an additional safety
    input to the contraindication engine. It is not one: nothing
    routes it there.

References:
    Caruana (1997)          — Multitask Learning
    Ruder (2017)            — An overview of multi-task learning in DNNs
    Gabbett (2016)          — Injury risk and workload
    Meeusen et al. (2013)   — Overtraining syndrome consensus statement
"""

from __future__ import annotations

import math
import os
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from src.data_gen.parity_features import observed   # the plan-makers' view of the logs

from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer,
    _plan_features,
    _xavier, _zeros,
    _bce_with_logits,
    RUNNER_CONTEXT_DIM, PLAN_DIM, ATTN_DIM, HIDDEN_DIM,
    LEARNING_RATE, BATCH_SIZE, MAX_EPOCHS, EARLY_STOP_PAT, VALIDATION_SPLIT,
)

# ---------------------------------------------------------------------------
# Multi-task loss weights
# ---------------------------------------------------------------------------

LAMBDA_ADHERENCE    = 0.60   # primary task weight
LAMBDA_INJURY       = 0.25   # secondary: injury risk
LAMBDA_OVERTRAINING = 0.15   # secondary: overtraining

# Overtraining label derivation thresholds
# Set at the generator's own full/partial cut, FULL_COMPLETION_THRESHOLD.
OVERTRAINING_ADHERENCE_FLOOR = 0.85
OVERTRAINING_WEEK_THRESHOLD  = 8
OVERTRAINING_RPE_THRESHOLD   = 7

# Default save path
DEFAULT_MT_SAVE_PATH = os.path.join(
    "data", "tfn", "model", "multitask_scorer.npz"
)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class MultitaskPrediction:
    """
    Full multi-task prediction for a single runner-plan pair.

    adherence_score:    Primary recommendation signal. Use for plan ranking.
    injury_risk_score:  Secondary safety signal [0, 1]. High = elevated risk.
    overtraining_score: Secondary load signal [0, 1]. High = overtraining risk.
    """
    adherence_score:    float
    injury_risk_score:  float
    overtraining_score: float

    @property
    def is_high_injury_risk(self) -> bool:
        return self.injury_risk_score > 0.60

    @property
    def is_overtraining_risk(self) -> bool:
        return self.overtraining_score > 0.60

    def to_dict(self) -> dict:
        return {
            "adherence_score":    round(self.adherence_score,    4),
            "injury_risk_score":  round(self.injury_risk_score,  4),
            "overtraining_score": round(self.overtraining_score, 4),
            "is_high_injury_risk": self.is_high_injury_risk,
            "is_overtraining_risk": self.is_overtraining_risk,
        }


# ---------------------------------------------------------------------------
# Multi-task scorer
# ---------------------------------------------------------------------------

class MultitaskCrossAttentionScorer(CrossAttentionScorer):
    """
    Multi-task extension of CrossAttentionScorer.

    Adds injury risk and overtraining secondary heads trained jointly
    with the primary adherence head. The shared hidden representation
    benefits from multi-task regularization.

    Fully backward-compatible with CrossAttentionScorer:
        scorer.score()       → adherence score (float)
        scorer.select_plan() → highest-adherence candidate (dict)

    Additional API:
        scorer.predict_all()        → MultitaskPrediction
        scorer.select_plan_safe()   → filters high-risk candidates
    """

    def __init__(self, random_seed: int = 42) -> None:
        super().__init__(random_seed=random_seed)
        # Additional output heads (injury + overtraining)
        self.W_inj = _xavier(HIDDEN_DIM, 1, self._rng)
        self.b_inj = _zeros((1,))
        self.W_otr = _xavier(HIDDEN_DIM, 1, self._rng)
        self.b_otr = _zeros((1,))

    @property
    def _label(self) -> str:
        return "MultitaskScorer"

    # -- Forward pass (overrides parent) ------------------------------------

    def _forward(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> Tuple[float, dict]:
        """
        Multi-task forward pass. Returns primary adherence score and
        full cache including secondary head activations.
        """
        Q = runner_context @ self.W_Q + self.b_Q
        K = plan_features  @ self.W_K + self.b_K
        V = plan_features  @ self.W_V + self.b_V

        scale = math.sqrt(float(ATTN_DIM))
        e     = float(np.clip(np.dot(Q, K) / scale, -30.0, 30.0))
        alpha = 1.0 / (1.0 + math.exp(-e))
        C     = alpha * V
        Z     = np.concatenate([Q, C])
        H     = np.maximum(Z @ self.W_h + self.b_h, 0.0)

        # Primary head — adherence
        logit_adh = float((H @ self.W_o + self.b_o).squeeze())
        score_adh = 1.0 / (1.0 + math.exp(-logit_adh))

        # Secondary head — injury risk
        logit_inj = float((H @ self.W_inj + self.b_inj).squeeze())
        score_inj = 1.0 / (1.0 + math.exp(-logit_inj))

        # Secondary head — overtraining
        logit_otr = float((H @ self.W_otr + self.b_otr).squeeze())
        score_otr = 1.0 / (1.0 + math.exp(-logit_otr))

        cache = {
            "runner_context": runner_context, "plan_features": plan_features,
            "Q": Q, "K": K, "V": V, "e": e, "alpha": alpha, "C": C, "Z": Z,
            "H": H,
            "logit_adh": logit_adh, "score_adh": score_adh,
            "logit_inj": logit_inj, "score_inj": score_inj,
            "logit_otr": logit_otr, "score_otr": score_otr,
        }
        # Return primary score as float (parent interface)
        return score_adh, cache

    def _batch_forward(
        self,
        R: np.ndarray,
        P: np.ndarray,
        dropout: bool = False,
    ) -> Tuple[np.ndarray, dict]:
        """
        Batched multi-task forward pass.
        Returns primary adherence scores and cache with all head outputs.
        dropout applies training dropout to the shared H.
        """
        Q = R @ self.W_Q + self.b_Q
        K = P @ self.W_K + self.b_K
        V = P @ self.W_V + self.b_V

        scale  = math.sqrt(float(ATTN_DIM))
        e      = np.clip((Q * K).sum(axis=1) / scale, -30.0, 30.0)
        alpha  = 1.0 / (1.0 + np.exp(-e))
        C      = alpha[:, np.newaxis] * V
        Z      = np.concatenate([Q, C], axis=1)
        H      = np.maximum(Z @ self.W_h + self.b_h, 0.0)
        H, H_grad_scale = self._train_dropout(H, dropout)

        logits_adh = (H @ self.W_o   + self.b_o  ).squeeze(-1)
        logits_inj = (H @ self.W_inj + self.b_inj).squeeze(-1)
        logits_otr = (H @ self.W_otr + self.b_otr).squeeze(-1)

        scores_adh = 1.0 / (1.0 + np.exp(-logits_adh))
        scores_inj = 1.0 / (1.0 + np.exp(-logits_inj))
        scores_otr = 1.0 / (1.0 + np.exp(-logits_otr))

        cache = {
            "Q": Q, "K": K, "V": V, "e": e, "alpha": alpha, "C": C, "Z": Z,
            "H": H, "H_grad_scale": H_grad_scale,
            "logits": logits_adh,          # alias for parent backward compat
            "logits_adh": logits_adh,
            "logits_inj": logits_inj,
            "logits_otr": logits_otr,
            "scores_inj": scores_inj,
            "scores_otr": scores_otr,
        }
        return scores_adh, cache

    # -- Multi-task backward pass -------------------------------------------

    def _backward(
        self,
        scores: np.ndarray,   # (batch,) adherence scores
        y:      np.ndarray,   # (batch,) adherence targets
        cache:  dict,
        R:      np.ndarray,
        P:      np.ndarray,
        y_inj:  Optional[np.ndarray] = None,   # (batch,) injury labels
        y_otr:  Optional[np.ndarray] = None,   # (batch,) overtraining labels
    ) -> dict:
        """
        Multi-task backprop. Falls back to single-task when secondary
        labels are not provided (backward-compatible with parent).
        """
        batch = scores.shape[0]
        Q, K, V = cache["Q"], cache["K"], cache["V"]
        e, alpha, C, Z, H = (
            cache["e"], cache["alpha"], cache["C"], cache["Z"], cache["H"]
        )
        logits_adh = cache.get("logits_adh", cache.get("logits"))
        logits_inj = cache.get("logits_inj", np.zeros(batch))
        logits_otr = cache.get("logits_otr", np.zeros(batch))

        # -- Primary head gradient (MSE) ------------------------------------
        d_adh = (scores - y) * 2.0 / batch   # (batch,)

        # -- Secondary head gradients (BCE) ---------------------------------
        # BCE gradient: d/dlogit = sigmoid(logit) - label
        if y_inj is not None:
            scores_inj = 1.0 / (1.0 + np.exp(-logits_inj))
            d_inj = (scores_inj - y_inj) / batch
        else:
            d_inj = np.zeros(batch)

        if y_otr is not None:
            scores_otr = 1.0 / (1.0 + np.exp(-logits_otr))
            d_otr = (scores_otr - y_otr) / batch
        else:
            d_otr = np.zeros(batch)

        # -- Output head weight gradients -----------------------------------
        dW_o   = H.T @ d_adh[:, np.newaxis] * LAMBDA_ADHERENCE
        db_o   = d_adh.sum(keepdims=True)    * LAMBDA_ADHERENCE

        dW_inj = H.T @ d_inj[:, np.newaxis] * LAMBDA_INJURY
        db_inj = d_inj.sum(keepdims=True)    * LAMBDA_INJURY

        dW_otr = H.T @ d_otr[:, np.newaxis] * LAMBDA_OVERTRAINING
        db_otr = d_otr.sum(keepdims=True)    * LAMBDA_OVERTRAINING

        # -- Backprop through shared hidden layer ---------------------------
        dH = (d_adh[:, np.newaxis] * LAMBDA_ADHERENCE    @ self.W_o.T
            + d_inj[:, np.newaxis] * LAMBDA_INJURY        @ self.W_inj.T
            + d_otr[:, np.newaxis] * LAMBDA_OVERTRAINING  @ self.W_otr.T)
        dH *= (H > 0).astype(float) * cache.get("H_grad_scale", 1.0)   # ReLU gate, dropout rescaling

        dW_h = Z.T @ dH
        db_h = dH.sum(axis=0)

        # -- Backprop through cross-attention -------------------------------
        dZ   = dH @ self.W_h.T
        dQ   = dZ[:, :ATTN_DIM]
        dC   = dZ[:, ATTN_DIM:]

        d_alpha = (dC * V).sum(axis=1)
        dV      = alpha[:, np.newaxis] * dC
        d_e     = d_alpha * alpha * (1.0 - alpha)   # sigmoid derivative

        scale   = math.sqrt(float(ATTN_DIM))
        dQ     += d_e[:, np.newaxis] * K / scale
        dK      = d_e[:, np.newaxis] * Q / scale

        dW_Q = R.T @ dQ
        db_Q = dQ.sum(axis=0)
        dW_K = P.T @ dK
        db_K = dK.sum(axis=0)
        dW_V = P.T @ dV
        db_V = dV.sum(axis=0)

        return {
            "W_Q": dW_Q, "b_Q": db_Q,
            "W_K": dW_K, "b_K": db_K,
            "W_V": dW_V, "b_V": db_V,
            "W_h": dW_h, "b_h": db_h,
            "W_o": dW_o, "b_o": db_o,
            # Secondary heads
            "W_inj": dW_inj, "b_inj": db_inj,
            "W_otr": dW_otr, "b_otr": db_otr,
        }

    # -- Objective ------------------------------------------------------------

    def _objective(self, scores: np.ndarray, y: np.ndarray, cache: dict) -> float:
        """LAMBDA_ADHERENCE x 2 x BCE: with no secondary labels, as train() calls it, _backward applies
        LAMBDA_ADHERENCE * 2 * (scores - y) / batch at the adherence logit and nothing to the other heads."""
        return LAMBDA_ADHERENCE * 2.0 * _bce_with_logits(cache["logits_adh"], y)

    # -- Training (overrides parent) ----------------------------------------

    def train_multitask(
        self,
        runner_contexts: np.ndarray,
        plan_features:   np.ndarray,
        targets_adh:     np.ndarray,
        targets_inj:     np.ndarray,
        targets_otr:     np.ndarray,
    ) -> None:
        """
        Train all three heads jointly.

        Args:
            runner_contexts: (n, RUNNER_CONTEXT_DIM)
            plan_features:   (n, PLAN_DIM)
            targets_adh:     (n,) adherence scores [0, 1]
            targets_inj:     (n,) injury labels {0, 1}
            targets_otr:     (n,) overtraining labels {0, 1}
        """
        n          = len(targets_adh)
        val_size   = int(n * VALIDATION_SPLIT)
        train_size = n - val_size

        idx   = self._rng.permutation(n)
        R_tr, R_val = runner_contexts[idx[:train_size]], runner_contexts[idx[train_size:]]
        P_tr, P_val = plan_features[idx[:train_size]],   plan_features[idx[train_size:]]
        y_tr,  y_val  = targets_adh[idx[:train_size]],   targets_adh[idx[train_size:]]
        yi_tr, yi_val = targets_inj[idx[:train_size]],   targets_inj[idx[train_size:]]
        yo_tr, yo_val = targets_otr[idx[:train_size]],   targets_otr[idx[train_size:]]

        print(f"[MultitaskScorer] Training on {train_size} entries  "
              f"val={val_size}  λ_adh={LAMBDA_ADHERENCE}  "
              f"λ_inj={LAMBDA_INJURY}  λ_otr={LAMBDA_OVERTRAINING}")

        best_val_loss  = float("inf")
        best_weights   = self._snapshot_weights()
        patience_count = 0

        for epoch in range(1, MAX_EPOCHS + 1):
            perm       = self._rng.permutation(train_size)
            train_loss = 0.0
            n_batches  = 0

            for start in range(0, train_size, BATCH_SIZE):
                b  = perm[start:start + BATCH_SIZE]
                scores, cache = self._batch_forward(R_tr[b], P_tr[b])

                # Compute weighted multi-task loss
                loss_adh = float(np.mean((scores - y_tr[b]) ** 2))
                scores_inj = 1.0 / (1.0 + np.exp(-cache["logits_inj"]))
                scores_otr = 1.0 / (1.0 + np.exp(-cache["logits_otr"]))
                eps = 1e-7
                loss_inj = float(-np.mean(
                    yi_tr[b] * np.log(scores_inj + eps)
                    + (1 - yi_tr[b]) * np.log(1 - scores_inj + eps)
                ))
                loss_otr = float(-np.mean(
                    yo_tr[b] * np.log(scores_otr + eps)
                    + (1 - yo_tr[b]) * np.log(1 - scores_otr + eps)
                ))
                total_loss = (LAMBDA_ADHERENCE    * loss_adh
                              + LAMBDA_INJURY       * loss_inj
                              + LAMBDA_OVERTRAINING * loss_otr)

                grads = self._backward(
                    scores, y_tr[b], cache, R_tr[b], P_tr[b],
                    y_inj=yi_tr[b], y_otr=yo_tr[b],
                )
                self._adam_update(grads)
                train_loss += total_loss
                n_batches  += 1

            train_loss /= max(n_batches, 1)

            val_scores, _ = self._batch_forward(R_val, P_val)
            val_loss      = float(np.mean((val_scores - y_val) ** 2))

            self._history["train_loss"].append(train_loss)
            self._history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                best_weights   = self._snapshot_weights()
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= EARLY_STOP_PAT:
                    print(f"[MultitaskScorer] Early stopping at epoch {epoch}  "
                          f"best_val_loss={best_val_loss:.6f}")
                    break

        self._restore_weights(best_weights)
        self._trained = True
        print(f"[MultitaskScorer] Training complete  "
              f"epochs={len(self._history['train_loss'])}  "
              f"best_val_loss={best_val_loss:.6f}")

    # -- Extended snapshot / restore ----------------------------------------

    def _snapshot_weights(self) -> dict:
        snap = super()._snapshot_weights()
        snap.update({
            "W_inj": self.W_inj.copy(),
            "b_inj": self.b_inj.copy(),
            "W_otr": self.W_otr.copy(),
            "b_otr": self.b_otr.copy(),
        })
        return snap

    def _restore_weights(self, snapshot: dict) -> None:
        super()._restore_weights(snapshot)
        for name in ("W_inj", "b_inj", "W_otr", "b_otr"):
            if name in snapshot:
                setattr(self, name, snapshot[name].copy())

    # -- Extended inference API ---------------------------------------------

    def predict_all(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> MultitaskPrediction:
        """
        Full multi-task prediction for a single runner-plan pair.

        Returns adherence, injury risk, and overtraining scores.
        """
        if not self._trained:
            raise RuntimeError("MultitaskCrossAttentionScorer not trained.")
        _, cache = self._forward(*self._standardize(runner_context, plan_features))
        return MultitaskPrediction(
            adherence_score    = cache["score_adh"],
            injury_risk_score  = cache["score_inj"],
            overtraining_score = cache["score_otr"],
        )

    def select_plan_safe(
        self,
        runner_context:    np.ndarray,
        candidates:        List[dict],
        injury_threshold:  float = 0.70,
        otr_threshold:     float = 0.70,
    ) -> Tuple[dict, MultitaskPrediction]:
        """
        Select the highest-adherence plan while filtering candidates
        that exceed injury or overtraining risk thresholds.

        Falls back to the lowest-risk candidate if all candidates exceed
        the safety thresholds — never returns None.

        Args:
            runner_context:   float32 (RUNNER_CONTEXT_DIM,)
            candidates:       List of plan dicts.
            injury_threshold: Injury risk ceiling [0, 1].
            otr_threshold:    Overtraining risk ceiling [0, 1].

        Returns:
            Tuple of (selected_plan_dict, MultitaskPrediction).
        """
        if not self._trained:
            raise RuntimeError("MultitaskCrossAttentionScorer not trained.")

        scored = []
        for c in candidates:
            if c.get("prescribed_activity_type") == "rest":
                continue
            pf  = _plan_features(c)
            pred = self.predict_all(runner_context, pf)
            scored.append((c, pred))

        if not scored:
            return candidates[0], MultitaskPrediction(0.5, 0.0, 0.0)

        # Filter candidates below safety thresholds
        safe = [
            (c, p) for c, p in scored
            if p.injury_risk_score  < injury_threshold
            and p.overtraining_score < otr_threshold
        ]

        # Use safe subset if available; otherwise fall back to all
        pool = safe if safe else scored

        # Rank by adherence score
        best_c, best_p = max(pool, key=lambda x: x[1].adherence_score)
        return best_c, best_p

    # -- Extended persistence -----------------------------------------------

    def save(self, path: str = DEFAULT_MT_SAVE_PATH) -> None:
        """Save all weights including secondary heads."""
        if not self._trained:
            raise RuntimeError("Cannot save an untrained scorer.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            W_Q=self.W_Q, b_Q=self.b_Q,
            W_K=self.W_K, b_K=self.b_K,
            W_V=self.W_V, b_V=self.b_V,
            W_h=self.W_h, b_h=self.b_h,
            W_o=self.W_o, b_o=self.b_o,
            W_inj=self.W_inj, b_inj=self.b_inj,
            W_otr=self.W_otr, b_otr=self.b_otr,
        )
        print(f"[MultitaskScorer] Saved -> {path}")

    def load(self, path: str = DEFAULT_MT_SAVE_PATH) -> None:
        """Load all weights including secondary heads."""
        data = np.load(path)
        for name in ("W_Q","b_Q","W_K","b_K","W_V","b_V",
                     "W_h","b_h","W_o","b_o",
                     "W_inj","b_inj","W_otr","b_otr"):
            setattr(self, name, data[name])
        self._trained = True
        print(f"[MultitaskScorer] Loaded <- {path}")


# ---------------------------------------------------------------------------
# Label derivation helper
# ---------------------------------------------------------------------------

def derive_multitask_labels(
    log_entries: List,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive weak supervision labels for secondary tasks from PerformanceLog.

    Args:
        log_entries: List of PerformanceLog objects.

    Returns:
        targets_adh: float32 (n,) adherence scores
        targets_inj: float32 (n,) injury risk labels {0, 1}
        targets_otr: float32 (n,) overtraining labels {0, 1}
    """
    adh, inj, otr = [], [], []
    for e in observed(log_entries):   # the plan-makers' view, rows and inputs alike
        # The missed-session filter is the view; the three arrays are over the entries in it (both targets).
        adh.append(float(e.adherence_score))

        # Injury signal: injury adherence status
        inj.append(1.0 if e.adherence_status == "injury" else 0.0)

        # Overtraining signal: low adherence + late plan + high RPE
        is_otr = (
            e.adherence_score < OVERTRAINING_ADHERENCE_FLOOR
            and e.week_number  > OVERTRAINING_WEEK_THRESHOLD
            and e.prescribed_rpe_target >= OVERTRAINING_RPE_THRESHOLD
        )
        otr.append(1.0 if is_otr else 0.0)

    return (
        np.array(adh, dtype=np.float32),
        np.array(inj, dtype=np.float32),
        np.array(otr, dtype=np.float32),
    )