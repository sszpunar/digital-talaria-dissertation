"""
uncertainty.py
--------------
Digital Talaria – Talaria Fusion Network (TFN)
Component 4: Monte Carlo Dropout Uncertainty Quantification

Wraps the CrossAttentionScorer with Monte Carlo dropout to produce
calibrated uncertainty estimates alongside adherence score predictions.
Rather than a single point estimate, TFN Component 4 outputs a mean
predicted adherence score and a standard deviation that quantifies
the model's confidence in that prediction.

Motivation from five-model results:
    All five baseline models produce point estimates with no indication
    of prediction confidence. A coach following a model recommendation
    that results in injury has no way to know whether the model was
    certain or uncertain about that recommendation. The five baselines
    offer no mechanism for a runner or coach to distinguish high-confidence
    recommendations from low-confidence ones.

    MC Dropout directly addresses this gap. When TFN is uncertain — most
    commonly for HS and low-fitness runners with irregular histories where
    all five baselines underperformed — it quantifies and communicates
    that uncertainty rather than presenting a false precision.

Monte Carlo Dropout (Gal & Ghahramani, 2016):
    Standard dropout randomly zeros activations during training to prevent
    co-adaptation. MC Dropout extends this: by keeping dropout active at
    inference time and running N stochastic forward passes, the distribution
    of predictions approximates Bayesian posterior inference over the model
    weights. The variance of this distribution is a principled uncertainty
    estimate without requiring a fully Bayesian model.

    Prediction: μ = (1/N) Σ f_dropout(x)        mean of N passes
    Uncertainty: σ = std({f_dropout(x)}_N)       std of N passes
    95% CI:      [μ - 1.96σ,  μ + 1.96σ]

Implementation:
    Dropout is applied to the output head hidden layer (H) of the
    CrossAttentionScorer at inference time. The attention mechanism
    (Q, K, V projections) does not have dropout applied — dropout
    over attention weights has been shown to destabilize training
    (Zehui et al., 2019). Applying dropout only to the final hidden
    layer is consistent with standard MC Dropout practice.

    The MCDropoutWrapper wraps a trained CrossAttentionScorer and adds
    inference-time dropout without modifying the scorer's weights or
    training procedure. Dropout rate is configurable (default: 0.1).

UncertaintyResult:
    mean_score:   float    — mean predicted adherence score (μ)
    std_score:    float    — standard deviation across N passes (σ)
    ci_lower:     float    — 95% confidence interval lower bound
    ci_upper:     float    — 95% confidence interval upper bound
    n_passes:     int      — number of stochastic forward passes
    is_uncertain: bool     — True if σ > UNCERTAINTY_THRESHOLD

    All values are available as a dict via UncertaintyResult.to_dict()
    for logging, SPSS export, and dissertation figure annotation.

Uncertainty threshold:
    UNCERTAINTY_THRESHOLD = 0.05 (σ > 0.05 flags the prediction as
    uncertain). This threshold is calibrated to the adherence score
    range [0.0, 1.0] — a standard deviation of 5% of the full range
    indicates meaningful disagreement across forward passes. Values
    above this threshold indicate the model would benefit from coach
    review before implementing the recommendation.

Integration with TFN:
    MCDropoutWrapper.predict_with_uncertainty() replaces
    CrossAttentionScorer.score() in the TFN inference pipeline.
    The mean_score alone is used for plan selection. std_score, the CI
    bounds and is_uncertain are computed and returned in the
    UncertaintyResult, but no consumer reads or logs them: nothing else
    in src/ refers to them (only tests do), and no export carries them.
    The wrapper runs whenever use_uncertainty
    is set, which is every configuration with a scorer except TFN-noUq.
    There is no "TFN-BGC-UQ" configuration.

References:
    Gal & Ghahramani (2016)    — Dropout as a Bayesian Approximation
    Srivastava et al. (2014)   — Dropout: A Simple Way to Prevent
                                 Neural Networks from Overfitting
    Zehui et al. (2019)        — DropAttention
    Lakshminarayanan et al. (2017) — Simple and Scalable Predictive
                                     Uncertainty Estimation
    Kendall & Gal (2017)       — What Uncertainties Do We Need in
                                 Bayesian Deep Learning?
"""

from __future__ import annotations

import math
import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from src.models.tfn.cross_attention_scorer import (
    CrossAttentionScorer,
    _plan_features,
    RUNNER_CONTEXT_DIM,
    PLAN_DIM,
    ATTN_DIM,
    HIDDEN_DIM,
    DROPOUT_RATE,              # Dropout probability applied to hidden layer H: the rate the scorer trains with
)

# ---------------------------------------------------------------------------
# MC Dropout constants
# ---------------------------------------------------------------------------

N_PASSES             = 50      # Number of stochastic forward passes
UNCERTAINTY_THRESHOLD = 0.05   # σ threshold for is_uncertain flag
Z_95                 = 1.96    # z-score for 95% confidence interval


# ---------------------------------------------------------------------------
# Uncertainty result dataclass
# ---------------------------------------------------------------------------

@dataclass
class UncertaintyResult:
    """
    Uncertainty-quantified adherence score prediction from TFN Component 4.

    Attributes:
        mean_score:   Mean predicted adherence score across N forward passes.
                      Used as the primary prediction for plan selection.
        std_score:    Standard deviation across N forward passes.
                      Quantifies prediction uncertainty.
        ci_lower:     95% confidence interval lower bound (mean - 1.96 × std).
        ci_upper:     95% confidence interval upper bound (mean + 1.96 × std).
        n_passes:     Number of stochastic forward passes used.
        is_uncertain: True if std_score > UNCERTAINTY_THRESHOLD.
    """
    mean_score:   float
    std_score:    float
    ci_lower:     float
    ci_upper:     float
    n_passes:     int
    is_uncertain: bool

    def to_dict(self) -> Dict[str, float]:
        """Return all fields as a flat dict for logging and SPSS export."""
        return {
            "mean_score":   round(self.mean_score,   6),
            "std_score":    round(self.std_score,    6),
            "ci_lower":     round(self.ci_lower,     6),
            "ci_upper":     round(self.ci_upper,     6),
            "n_passes":     float(self.n_passes),
            "is_uncertain": float(self.is_uncertain),
        }

    def describe(self) -> str:
        """Return a human-readable summary of the uncertainty result."""
        flag = "UNCERTAIN" if self.is_uncertain else "confident"
        return (
            f"score={self.mean_score:.4f} ± {self.std_score:.4f}  "
            f"95% CI=[{self.ci_lower:.4f}, {self.ci_upper:.4f}]  "
            f"status={flag}"
        )


# ---------------------------------------------------------------------------
# MC Dropout wrapper
# ---------------------------------------------------------------------------

class MCDropoutWrapper:
    """
    Monte Carlo Dropout uncertainty quantifier for TFN Component 4.

    Wraps a trained CrossAttentionScorer and adds inference-time dropout
    to produce uncertainty estimates. Does not modify the scorer's weights
    or training procedure — purely an inference-time wrapper. The scorer
    trains with dropout on H at the same DROPOUT_RATE (CrossAttentionScorer.
    train), so the masks here sample the dropout it was trained under.

    Dropout is applied to the hidden layer H of the output head before
    the final linear projection. Each of the N stochastic forward passes
    uses a different random dropout mask, producing a distribution of
    predictions whose variance quantifies uncertainty.

    Usage:
        scorer  = CrossAttentionScorer()
        scorer.train(...)

        wrapper = MCDropoutWrapper(scorer, n_passes=50, dropout_rate=0.1)
        result  = wrapper.predict_with_uncertainty(runner_context, plan_feat)
        print(result.describe())

        best    = wrapper.select_plan_with_uncertainty(runner_context, candidates)
        plan, result = best
    """

    def __init__(
        self,
        scorer:       CrossAttentionScorer,
        n_passes:     int   = N_PASSES,
        dropout_rate: float = DROPOUT_RATE,
        random_seed:  int   = 42,
    ) -> None:
        if not scorer.is_trained:
            raise RuntimeError(
                "MCDropoutWrapper requires a trained CrossAttentionScorer. "
                "Call scorer.train() before wrapping."
            )
        self.scorer       = scorer
        self.n_passes     = n_passes
        self.dropout_rate = dropout_rate
        self._rng         = np.random.default_rng(random_seed)

    def reseed(self, random_seed: int) -> None:
        """Restart the dropout-mask generator from random_seed, as a new wrapper starts it."""
        self._rng = np.random.default_rng(random_seed)

    # -- MC Dropout forward pass ---------------------------------------------

    def _dropout_forward(
        self,
        runner_context: np.ndarray,   # (RUNNER_CONTEXT_DIM,)
        plan_features:  np.ndarray,   # (PLAN_DIM,)
    ) -> float:
        """
        Single stochastic forward pass with dropout applied to hidden layer H.

        Reproduces the CrossAttentionScorer forward pass with one addition:
        after computing H = ReLU(Z @ W_h + b_h), a random dropout mask
        is applied before the final linear projection.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            plan_features:  float32 (PLAN_DIM,)

        Returns:
            Predicted adherence score from this stochastic pass ∈ [0, 1].
        """
        s = self.scorer

        # Use the scorer's own _forward() so this works for all scorer
        # types — CrossAttentionScorer, MultiheadMultitaskScorer, etc. —
        # on the inputs standardized as score() standardizes them.
        # Extract H from the cache then apply the dropout mask before
        # the final linear projection.
        _, cache = s._forward(*s._standardize(runner_context, plan_features))
        H = cache["H"]                               # (HIDDEN_DIM,) post-ReLU

        # Apply MC Dropout to H
        mask      = (self._rng.random(H.shape) > self.dropout_rate).astype(np.float32)
        H_dropped = H * mask / (1.0 - self.dropout_rate + 1e-8)

        # W_o and b_o are present on all scorer types
        logit = float((H_dropped @ s.W_o + s.b_o).squeeze())
        score = 1.0 / (1.0 + math.exp(-logit))
        return score

    # -- Uncertainty prediction ----------------------------------------------

    def predict_with_uncertainty(
        self,
        runner_context: np.ndarray,
        plan_features:  np.ndarray,
    ) -> UncertaintyResult:
        """
        Run N stochastic forward passes and return uncertainty-quantified
        adherence score prediction.

        The N passes are N calls of _dropout_forward(), batched, with the
        same result to the last bit. The scorer's forward pass is
        deterministic, so it runs once; the passes differ only in their
        dropout masks. The masks come from one draw of N x HIDDEN_DIM,
        which the generator fills in the same order as N draws of
        HIDDEN_DIM, so every mask and the generator's end state are
        unchanged. The output projection stays a (1, HIDDEN_DIM) @
        (HIDDEN_DIM, 1) product per pass, broadcast over the passes, which
        numpy computes with the same dot routine as before. A single
        (N, HIDDEN_DIM) @ (HIDDEN_DIM, 1) product sums in another order
        and changes the last bits, so it is not used.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            plan_features:  float32 (PLAN_DIM,)

        Returns:
            UncertaintyResult with mean, std, CI bounds, and uncertainty flag.
        """
        s = self.scorer

        _, cache = s._forward(*s._standardize(runner_context, plan_features))
        H = cache["H"]                               # (HIDDEN_DIM,) post-ReLU

        # One dropout mask per pass: (n_passes, HIDDEN_DIM)
        masks     = (self._rng.random((self.n_passes,) + H.shape) > self.dropout_rate).astype(np.float32)
        H_dropped = H * masks / (1.0 - self.dropout_rate + 1e-8)

        # (1, HIDDEN_DIM) @ (HIDDEN_DIM, 1) for each pass
        logits = (H_dropped[:, np.newaxis, :] @ s.W_o + s.b_o).reshape(self.n_passes)
        scores = np.array([
            1.0 / (1.0 + math.exp(-logit))
            for logit in logits.tolist()
        ], dtype=np.float32)

        mean  = float(scores.mean())
        std   = float(scores.std())
        lower = float(np.clip(mean - Z_95 * std, 0.0, 1.0))
        upper = float(np.clip(mean + Z_95 * std, 0.0, 1.0))

        return UncertaintyResult(
            mean_score=round(mean,  6),
            std_score=round(std,    6),
            ci_lower=round(lower,   6),
            ci_upper=round(upper,   6),
            n_passes=self.n_passes,
            is_uncertain=std > UNCERTAINTY_THRESHOLD,
        )

    def score_with_uncertainty(
        self,
        runner_context: np.ndarray,
        plan_dict:      dict,
    ) -> UncertaintyResult:
        """
        Convenience wrapper: extract plan features from a plan dict and
        return the uncertainty result.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            plan_dict:      Candidate plan dict.

        Returns:
            UncertaintyResult for this runner-plan pair.
        """
        plan_feat = _plan_features(plan_dict)
        return self.predict_with_uncertainty(runner_context, plan_feat)

    # -- Plan selection with uncertainty -------------------------------------

    def select_plan_with_uncertainty(
        self,
        runner_context: np.ndarray,
        candidates:     List[dict],
    ) -> Tuple[dict, UncertaintyResult]:
        """
        Score all candidate plans with uncertainty and return the best plan
        and its uncertainty result.

        Selection is based on mean_score (identical to point-estimate
        selection). The uncertainty result for the selected plan is
        returned alongside it for logging and coach notification.

        Active (non-rest) candidates only — rest days are skipped.

        Args:
            runner_context: float32 (RUNNER_CONTEXT_DIM,)
            candidates:     List of candidate plan dicts.

        Returns:
            Tuple of (selected_plan_dict, UncertaintyResult).
        """
        best_mean      = -float("inf")
        best_candidate = candidates[0]
        best_result: Optional[UncertaintyResult] = None

        for candidate in candidates:
            if candidate.get("prescribed_activity_type") == "rest":
                continue
            result = self.score_with_uncertainty(runner_context, candidate)
            if result.mean_score > best_mean:
                best_mean      = result.mean_score
                best_candidate = candidate
                best_result    = result

        # Fallback: if all candidates are rest days
        if best_result is None:
            plan_feat   = _plan_features(candidates[0])
            best_result = self.predict_with_uncertainty(runner_context, plan_feat)
            best_candidate = candidates[0]

        return best_candidate, best_result

    def batch_uncertainty(
        self,
        runner_context: np.ndarray,
        plan_features_list: List[np.ndarray],
    ) -> List[UncertaintyResult]:
        """
        Compute uncertainty results for a list of plan feature vectors.

        Useful for dissertation analysis — compute uncertainty across all
        candidates simultaneously for a given runner context.

        Args:
            runner_context:      float32 (RUNNER_CONTEXT_DIM,)
            plan_features_list:  List of float32 (PLAN_DIM,) arrays.

        Returns:
            List of UncertaintyResult, one per plan feature vector.
        """
        return [
            self.predict_with_uncertainty(runner_context, pf)
            for pf in plan_features_list
        ]

    @property
    def uncertainty_threshold(self) -> float:
        """Return the current uncertainty threshold for is_uncertain flag."""
        return UNCERTAINTY_THRESHOLD

    def describe_config(self) -> str:
        """Return a human-readable summary of the MC Dropout configuration."""
        return (
            f"MCDropoutWrapper  "
            f"n_passes={self.n_passes}  "
            f"dropout_rate={self.dropout_rate}  "
            f"threshold={UNCERTAINTY_THRESHOLD}  "
            f"scorer_trained={self.scorer.is_trained}"
        )