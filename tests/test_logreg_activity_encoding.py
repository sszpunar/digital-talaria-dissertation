"""
test_logreg_activity_encoding.py
--------------------------------
The activity one-hot encoding of logreg's plan features.

Fed to a linear model as one number, the activity's index in the alphabetical
vocabulary, activity preference would be a straight line through that index: it could not
prefer easy_run (1) to both cross_train (0) and fartlek (2). Activity is one-hot.

  T1  the activity block of _plan_features is one-hot over ACTIVITY_VOCAB,
      all-zero for an unknown activity, and the other four plan features are
      unchanged;
  T2  capability: trained through LogRegRecommender.train on a constructed
      set where only easy_run is adhered to, select_plan picks easy_run over
      cross_train and fartlek -- which a line through 0, 1, 2 cannot do.
No generator, no arm's logs and no statistic of any arm.
"""

import numpy as np

from src.models.logreg import logreg_recommender as lr

PLAN = {"prescribed_rpe_target": 4, "prescribed_weekly_volume_mi": 30.0,
        "week_number": 7, "training_phase": "build", "prescribed_activity_type": "easy_run"}


def test_activity_is_one_hot():
    """T1: one 1.0 at the activity's vocabulary position, zeros elsewhere; none for an unknown activity."""
    head = np.array([4.0, 30.0, 7.0, float(lr.PHASE_VOCAB.index("build"))], dtype=np.float32)
    for i, a in enumerate(lr.ACTIVITY_VOCAB):
        pf = lr._plan_features({**PLAN, "prescribed_activity_type": a})
        assert pf.shape == (4 + len(lr.ACTIVITY_VOCAB),), f"plan vector {pf.shape}"
        assert np.array_equal(pf[:4], head)
        expected = np.zeros(len(lr.ACTIVITY_VOCAB), dtype=np.float32)
        expected[i] = 1.0
        assert np.array_equal(pf[4:], expected), f"{a}: {pf[4:]}"
    unknown = lr._plan_features({**PLAN, "prescribed_activity_type": "not_an_activity"})
    assert not unknown[4:].any()
    print(f"[logreg] plan vector {len(head)} + {len(lr.ACTIVITY_VOCAB)} one-hot over {lr.ACTIVITY_VOCAB}")


def test_a_non_monotone_activity_preference_can_be_learned(test_cohort, monkeypatch):
    """T2: easy_run (alphabetical 1) preferred to cross_train (0) and fartlek (2), through train() itself."""
    profile = test_cohort[0]
    acts = ["cross_train", "easy_run", "fartlek"]
    assert [lr.ACTIVITY_VOCAB.index(a) for a in acts] == [0, 1, 2]
    cands = [{**PLAN, "prescribed_activity_type": a} for a in acts]
    parity = lr.pf.parity_vector([], PLAN["week_number"], 1)   # an empty history, as select_plan reads it
    X = np.stack([np.concatenate([lr._combined_features(profile, c), parity])
                  for c in cands for _ in range(40)]).astype(np.float32)
    y = np.array([int(c["prescribed_activity_type"] == "easy_run") for c in cands for _ in range(40)])
    monkeypatch.setattr(lr, "build_training_data", lambda profiles, log_dir, return_runners=False:
                        (X, y, np.repeat(profile.runner_id, len(y))) if return_runners else (X, y))
    rec = lr.LogRegRecommender()
    rec.train([profile], "unused")
    pick = rec.select_plan(profile, cands, [])["prescribed_activity_type"]
    proba = rec.pipeline.predict_proba(np.stack([np.concatenate([lr._combined_features(profile, c), parity])
                                                 for c in cands]))[:, 1]
    print(f"[logreg] constructed set, only easy_run adhered: P(high) "
          + ", ".join(f"{a}={p:.3f}" for a, p in zip(acts, proba)) + f"; pick {pick}")
    assert pick == "easy_run"
