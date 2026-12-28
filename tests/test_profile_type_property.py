"""
test_profile_type_property.py
-----------------------------
The closed profile_type leak, protected as a PROPERTY: two
inputs identical but for the leaked field must produce identical features
in every arm.

profile_type is the generative latent. Two profiles identical in every
field but profile_type must give identical inputs to every arm's model:
  logreg, xgb      _combined_features, over several plans
  sasrec,          the sequence encoder: runner vector, history tokens and
  transformer      candidate token
  two_tower        the runner tower's continuous inputs (with and without a
                   wearable record) and its categorical indices
  TFN family       profile_features_by_runner, the graph node features, and
                   the GraphEncoder embedding of every pool runner, for two
                   pools that differ only in one runner's profile_type
The oracle is a reference, not a learner, and has no feature path to test.

What this does NOT cover: WearableSimulator reads profile_type
(wearable_data.py), so the device record a runner receives is
type-correlated upstream of every arm. Here the wearable and the log
history are held fixed between the two profiles, so this test checks the
arms' own feature code and nothing upstream of it.
"""

import contextlib
import dataclasses
import io

import numpy as np

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.data_gen.wearable_data import WearableSimulator

TYPES = ("SD", "HS", "OW", "UW", "PA", "NM")
PLANS = [
    {"week_number": w, "day_number": d, "prescribed_distance_mi": 6.0,
     "prescribed_duration_min": 55.0, "prescribed_rpe_target": r,
     "prescribed_weekly_volume_mi": 30.0, "weekly_volume_at_entry_mi": 12.0,
     "training_phase": ph, "prescribed_activity_type": a}
    for w, d, r, ph, a in [(2, 1, 3, "base", "easy_run"), (9, 2, 7, "build", "tempo_run"),
                           (15, 4, 8, "peak", "interval"), (19, 6, 2, "taper", "recovery_run")]
]


def _variants(profile):
    """The profile under every other profile_type, nothing else changed."""
    out = []
    for t in TYPES:
        if t == profile.profile_type:
            continue
        q = dataclasses.replace(profile, profile_type=t)
        assert q.profile_type == t and dataclasses.replace(q, profile_type=profile.profile_type) == profile
        out.append(q)
    return out


def _log(runner_id, week, day, activity):
    return PerformanceLog(
        runner_id=runner_id, week_number=week, day_number=day,
        training_phase=MARATHON_PHASE_SCHEDULE[week],
        prescribed_activity_type=activity, prescribed_distance_mi=5.0, prescribed_duration_min=45.0,
        prescribed_rpe_target=5, prescribed_weekly_volume_mi=25.0, weekly_volume_at_entry_mi=10.0,
        actual_distance_mi=4.5, actual_duration_min=42.0, actual_rpe_reported=6,
        adherence_status="partial", adherence_score=0.8, progressive_overload_compliant=True,
        periodization_compliant=True, ten_percent_rule_compliant=True)


def test_no_arm_reads_profile_type(test_cohort):
    from src.models.logreg import logreg_recommender as lr
    from src.models.xgb import xgb_recommender as xr
    from src.models.transformer import sequence_encoder as se
    from src.models.two_tower import runner_tower as rt
    from src.models.tfn.graph_encoder import GraphEncoder, _extract_node_features
    from src.models.tfn.tfn_recommender import profile_features_by_runner

    pool = list(test_cohort[:40])
    from src.models.tfn.graph_encoder import RESPONSE_ACTIVITIES
    RESPONSES = {r.runner_id: [(RESPONSE_ACTIVITIES[i % 3], 0.4 + 0.01 * ((i * 7 + j) % 11)) for j in range(4)]
                 for i, r in enumerate(pool)}
    checked = 0
    for k in (0, 7, 23):
        p = pool[k]
        history = [_log(p.runner_id, 1, d, a) for d, a in
                   [(1, "easy_run"), (2, "tempo_run"), (3, "rest"), (4, "long_run")]]
        wearable = WearableSimulator.generate(p, week_number=5, day_number=1)
        parity = se.pf.parity_vector(history, 5, 1)   # read from the log alone
        for q in _variants(p):
            for plan in PLANS:
                assert np.array_equal(lr._combined_features(p, plan), lr._combined_features(q, plan))
                assert np.array_equal(xr._combined_features(p, plan), xr._combined_features(q, plan))
                assert np.array_equal(se.encode_candidate(p, plan, 0.8, 4.5, parity).numpy(),
                                      se.encode_candidate(q, plan, 0.8, 4.5, parity).numpy())
            assert np.array_equal(se._runner_feature_vector(p), se._runner_feature_vector(q))
            (sp, mp), (sq, mq) = se.encode_history(p, history, parity), se.encode_history(q, history, parity)
            assert np.array_equal(sp.numpy(), sq.numpy()) and np.array_equal(np.asarray(mp), np.asarray(mq))
            for w in (None, wearable):
                assert np.array_equal(rt.extract_continuous_features(p, w), rt.extract_continuous_features(q, w))
            assert rt.extract_categorical_indices(p) == rt.extract_categorical_indices(q)
            assert np.array_equal(_extract_node_features(p), _extract_node_features(q))

            pool_q = pool[:k] + [q] + pool[k + 1:]
            fp, fq = profile_features_by_runner(pool, pool), profile_features_by_runner(pool_q, pool_q)
            assert fp.keys() == fq.keys() and all(np.array_equal(fp[r], fq[r]) for r in fp)
            gp, gq = GraphEncoder(random_seed=42), GraphEncoder(random_seed=42)
            with contextlib.redirect_stdout(io.StringIO()):
                gp.fit(pool, pool=pool)
                gq.fit(pool_q, pool=pool_q)
            # The block encodes once trained; one response table for both, so only the profiles
            # differ, and marked trained at its initial weights (the scorer's training is not this test's)
            for g in (gp, gq):
                g.fit_responses(RESPONSES)
                g.mark_trained()
            assert all(np.array_equal(gp.encode(r.runner_id), gq.encode(r.runner_id)) for r in pool)
            checked += 1
    assert checked == 3 * (len(TYPES) - 1)
    print(f"[profile_type] {checked} profile pairs differing only in profile_type: identical inputs in "
          f"logreg, xgb, the sequence encoder, two_tower and TFN (profile features, node features, "
          f"graph embedding); the wearable path is not covered")
