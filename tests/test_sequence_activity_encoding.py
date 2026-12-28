"""
test_sequence_activity_encoding.py
----------------------------------
The sequence encoder shared by sasrec and transformer feeds activity one-hot, as TFN and logreg encode it.

  S1  _plan_feature_vector: the activity block is one-hot over ACTIVITY_VOCAB
      at every value, all-zero for an unknown activity, the other eight
      fields unchanged, N_PLAN_FEATURES wide;
  S2  encode_history's and encode_candidate's tokens carry that block at the
      same columns, TOKEN_DIM wide.
"""

import numpy as np

from src.models.transformer import sequence_encoder as se

PLAN = {"week_number": 7, "day_number": 3, "prescribed_distance_mi": 6.0,
        "prescribed_duration_min": 55.0, "prescribed_rpe_target": 4,
        "prescribed_weekly_volume_mi": 30.0, "weekly_volume_at_entry_mi": 12.0,
        "training_phase": "build", "prescribed_activity_type": "easy_run"}
HEAD = [7.0, 3.0, 6.0, 55.0, 4.0, 30.0, 12.0, float(se.PHASE_VOCAB.index("build"))]


def one_hot(a):
    v = np.zeros(len(se.ACTIVITY_VOCAB), dtype=np.float32)
    v[se.ACTIVITY_VOCAB.index(a)] = 1.0
    return v


def test_plan_vector_activity_is_one_hot():
    """S1: one 1.0 at the activity's vocabulary position, zeros elsewhere; none for an unknown activity."""
    for a in se.ACTIVITY_VOCAB:
        pf = se._plan_feature_vector({**PLAN, "prescribed_activity_type": a})
        assert pf.shape == (se.N_PLAN_FEATURES,) == (len(HEAD) + len(se.ACTIVITY_VOCAB),), pf.shape
        assert np.array_equal(pf[:len(HEAD)], np.array(HEAD, dtype=np.float32))
        assert np.array_equal(pf[len(HEAD):], one_hot(a)), a
    unknown = se._plan_feature_vector({**PLAN, "prescribed_activity_type": "not_an_activity"})
    assert not unknown[len(HEAD):].any()
    print(f"[sequence_encoder] plan vector {len(HEAD)} + {len(se.ACTIVITY_VOCAB)} one-hot; "
          f"N_PLAN_FEATURES {se.N_PLAN_FEATURES}, TOKEN_DIM {se.TOKEN_DIM}")


def test_history_and_candidate_tokens_carry_the_block(test_cohort):
    """S2: the same one-hot block at the same token columns in history and candidate tokens."""
    from src.data_gen.performance_log import PerformanceLog
    profile = test_cohort[0]
    start = se.N_RUNNER_FEATURES + len(HEAD)
    block = slice(start, start + len(se.ACTIVITY_VOCAB))
    log = PerformanceLog(
        runner_id=profile.runner_id, week_number=7, day_number=3, training_phase="build",
        prescribed_activity_type="interval", prescribed_distance_mi=6.0, prescribed_duration_min=55.0,
        prescribed_rpe_target=8, prescribed_weekly_volume_mi=30.0, weekly_volume_at_entry_mi=12.0,
        actual_distance_mi=6.0, actual_duration_min=55.0, actual_rpe_reported=8,
        adherence_status="full", adherence_score=1.0, progressive_overload_compliant=True,
        periodization_compliant=True, ten_percent_rule_compliant=True)
    parity = se.pf.parity_vector([log], 7, 3)
    seq, mask = se.encode_history(profile, [log], parity)
    hist = seq.numpy()[-1]
    cand = se.encode_candidate(profile, {**PLAN, "prescribed_activity_type": "tempo_run"}, 1.0, 6.0,
                               parity).numpy()
    assert seq.shape == (se.MAX_SEQ_LEN, se.TOKEN_DIM) and cand.shape == (se.TOKEN_DIM,)
    assert np.array_equal(hist[block], one_hot("interval"))
    assert np.array_equal(cand[block], one_hot("tempo_run"))
    print(f"[sequence_encoder] history token block = one-hot(interval), candidate = one-hot(tempo_run), "
          f"columns {block.start}..{block.stop - 1} of {se.TOKEN_DIM}")
