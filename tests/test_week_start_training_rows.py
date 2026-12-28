"""
The week-start rule: every learned arm's training rows are built at the context the arm is scored on.
Every learned arm selects once per runner-week, before the week's days run, with the history of the weeks before it,
and reads its context at pf.pool_read_day(candidates) = (week, 1). So a training row for the entry (w, d) carries the
context of week w's selection: the entries before (w, 1), read at (w, 1). Its plan features and its label stay the
entry's own. Rest is no training row.

On a small log written by the production training-log generator (four test-cohort training runners), for each of the
seven builders (logreg, xgb, two_tower, sasrec, transformer, TFNRecommender, TFN-no-physio's own):

- WEEK START. Each row's context equals the selection-time context of its week, built by the arm's own context code.
  The log has rows on days 2-6, where the entry's own day and the week's read day differ, so the check bites.
- NO REST. The rows are exactly the non-rest entries.
- UNCHANGED ELSEWHERE. Each row's plan features and label are the entry's own, as before the repair.
  A row's plan features are the entry's proposal (proposed_*, through proposed_plan), the
  plan the generator handed the constraint layer; its label is unchanged.

Models are stubbed or never fitted. Nothing here trains an arm, selects, scores an outcome or reads a limb.
"""
from __future__ import annotations

import copy
import importlib

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES   # the missed-entry filter
from src.data_gen.log_store import LogStore
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, proposed_plan
from src.simulation.training_split import build_training_split
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf

N = pf.N_PARITY_FEATURES
ARMS = ["logreg", "xgb", "two_tower", "sasrec", "transformer", "TFN", "TFN-no-physio"]
SEQ = {"sasrec": "src.models.sasrec.sasrec_recommender", "transformer": "src.models.transformer.transformer_recommender"}
PLAN_FIELDS = ("week_number", "day_number", "prescribed_distance_mi", "prescribed_duration_min", "prescribed_rpe_target",
               "prescribed_weekly_volume_mi", "weekly_volume_at_entry_mi", "training_phase", "prescribed_activity_type")


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    P = training[:4]
    d = str(tmp_path_factory.mktemp("week_start_rows"))
    LH.gen_logs(P, d)
    stored = LogStore(log_dir=d).load_all_runners()
    return {"P": P, "pmap": {p.runner_id: p for p in P}, "d": d, "stored": stored, "rows": {}}


def _keys(world, chronological):
    out = []
    for rid, es in world["stored"].items():
        es = sorted(es, key=lambda e: (e.week_number, e.day_number)) if chronological else es
        # A missed entry is not a training row.
        out += [(rid, e) for e in es if e.prescribed_activity_type != "rest"
                and e.adherence_status not in MISSED_STATUSES]
    return out


def _plan(e):
    """The row's plan: the entry's own fields, with the five plan fields the proposal's."""
    return {**{k: getattr(e, k) for k in PLAN_FIELDS}, **proposed_plan(e)}


def _before_week(world, rid, w):
    # A row's history is the view of the weeks before it.
    return pf.observed(sorted((e for e in world["stored"][rid] if e.week_number < w),
                              key=lambda e: (e.week_number, e.day_number)))


def _identity_stats():
    from src.models.transformer import sequence_encoder as se
    return {"mean": np.zeros(se.TOKEN_DIM), "sd": np.ones(se.TOKEN_DIM), "zero_variance": [],
            "history_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)},   # no bound, stated
            "candidate_range": {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}}


def _carry(hist):
    """The carry-over (adherence, distance) the selector receives after hist: the last non-rest entry, else
    (1.0, 0.0)."""
    nonrest = [e for e in hist if e.prescribed_activity_type != "rest"]
    return (nonrest[-1].adherence_score, nonrest[-1].actual_distance_mi) if nonrest else (1.0, 0.0)


def _rows(world, arm, monkeypatch):
    """The builder's rows as (keys, context, rest-of-row, raw output), built once per arm."""
    if arm in world["rows"]:
        return world["rows"][arm]
    P, d = world["P"], world["d"]
    if arm in ("logreg", "xgb"):
        mod = importlib.import_module(f"src.models.{arm}.{arm}_recommender")
        X, y = mod.build_training_data(P, d)
        out = (_keys(world, False), X[:, -N:], (X[:, :-N], y), mod)
    elif arm == "two_tower":
        from src.training import two_tower_pretrain as ttp
        st = {}
        with LH.patched(ttp, "TRAINING_DIR", d), LH.quiet(), LH.without_constant_column_check():   # a small fixture; the constant-column check is pinned elsewhere
            arrs = ttp._build_numpy_dataset(P, stats=st)
        out = (_keys(world, False), arrs[0][:, -N:], arrs, st)
    elif arm in SEQ:
        mod = importlib.import_module(SEQ[arm])
        with LH.quiet():
            seqs, masks, tg, _ = mod.build_training_data(P, d, _identity_stats())   # + runner ids
        out = (_keys(world, True), (seqs, masks), tg, None)
    else:
        cap = {}

        def stub(R, P_, y, groups=None, held_out=None, graph=None):
            cap.update(R=np.array(R), P=np.array(P_), y=np.array(y))
        if arm == "TFN":
            from src.models.tfn import tfn_recommender as tfr
            rec = tfr.TFNRecommender(config=tfr.TFNConfig(use_graph=False, use_uncertainty=False), random_seed=42)
            rec.scorer.train = stub
        else:
            from src.simulation import tfn_no_physio_simulation as npm
            rec = npm.TFNNoPhysioRecommender()
            rec._graph_encoder.fit = lambda *a, **k: None
            rec._graph_encoder.fit_responses = lambda *a, **k: None   # the graph is not this test's
            rec._scorer.train = stub
            monkeypatch.setattr(npm, "MCDropoutWrapper", lambda *a, **k: None)
        with LH.quiet():
            rec.train(P, d, graph_pool=list(P))   # required with the graph block
        if arm != "TFN":
            # A scorer row's graph columns are a zero placeholder the scorer fills
            # with g per batch, so the selection-time context it is compared with carries the zero block there
            gf.zero_graph(rec._graph_encoder, [p.runner_id for p in P])
        out = (_keys(world, False), cap["R"], (cap["P"], cap["y"]), rec)
    assert len(out[0]) == len(out[1][0] if arm in SEQ else out[1])
    world["rows"][arm] = out
    return out


@pytest.mark.parametrize("arm", ARMS)
def test_every_training_row_is_its_weeks_selection_time_context(world, arm, monkeypatch):
    keys, ctx, rest, aux = _rows(world, arm, monkeypatch)
    assert any(e.day_number > 1 for _, e in keys), "no row off the week's read day: the check would not bite"
    for i, (rid, e) in enumerate(keys):
        w, p = e.week_number, world["pmap"][rid]
        hist = _before_week(world, rid, w)
        pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                if c["prescribed_activity_type"] != "rest"]
        read = pf.pool_read_day(pool)
        assert read == (w, 1)
        par = pf.parity_vector(hist, *read).astype(np.float32)
        if arm in ("logreg", "xgb"):
            assert np.array_equal(ctx[i], par), f"{arm}: row {(rid, w, e.day_number)}"
        elif arm == "two_tower":
            st = aux
            exp = ((par - st["runner_mean"][-N:]) / (st["runner_std"][-N:] + 1e-8)).astype(np.float32)
            assert np.array_equal(ctx[i], exp), f"{arm}: row {(rid, w, e.day_number)}"
        elif arm in SEQ:
            from src.models.transformer import sequence_encoder as se
            stats = _identity_stats()
            hs, hm = se.encode_history(p, hist, par)
            hn = se.normalize_sequence(hs, hm, stats).numpy()
            tok = se.normalize_token(se.encode_candidate(p, _plan(e),
                                                         *_carry(hist), par), stats).numpy()
            s_exp, m_exp = se.place_candidate(hn, hm.numpy(), tok)
            seqs, masks = ctx
            assert np.array_equal(seqs[i], s_exp) and np.array_equal(masks[i], m_exp), \
                f"{arm}: row {(rid, w, e.day_number)}"
        else:
            exp = aux._build_runner_context(p, hist, read)
            assert np.array_equal(ctx[i], exp), f"{arm}: row {(rid, w, e.day_number)}"


@pytest.mark.parametrize("arm", ARMS)
def test_no_rest_rows(world, arm, monkeypatch):
    # The builder's own output, against the unfiltered logs (the keys below are built by
    # this test with rest already removed, so asserting on them alone could not fail).
    keys, ctx, *_ = _rows(world, arm, monkeypatch)
    n_rows = len(ctx[0]) if arm in SEQ else len(ctx)
    entries = [e for es in world["stored"].values() for e in es]
    n_rest = sum(e.prescribed_activity_type == "rest" for e in entries)
    assert n_rest > 0, "the logs hold no rest entry: the check would not bite"
    n_missed = sum(e.prescribed_activity_type != "rest" and e.adherence_status in MISSED_STATUSES for e in entries)
    assert n_missed > 0, "the logs hold no missed entry: the filter's half of the check would not bite"
    assert n_rows == len(entries) - n_rest - n_missed, \
        f"{arm}: {n_rows} rows from {len(entries)} entries, {n_rest} of them rest, {n_missed} missed"
    assert all(e.prescribed_activity_type != "rest" for _, e in keys)


@pytest.mark.parametrize("arm", ARMS)
def test_plan_features_and_labels_are_the_entrys_own(world, arm, monkeypatch):
    keys, ctx, rest, aux = _rows(world, arm, monkeypatch)
    for i, (rid, e) in enumerate(keys):
        p, plan = world["pmap"][rid], _plan(e)
        if arm == "logreg":
            X, y = rest
            assert np.array_equal(X[i], aux._combined_features(p, plan).astype(np.float32))
            assert y[i] == int(e.adherence_score >= aux.ADHERENCE_THRESHOLD)
        elif arm == "xgb":
            X, y = rest
            exp = np.concatenate([aux._runner_features(p), aux._plan_features(plan)]).astype(np.float32)
            assert np.array_equal(X[i], exp) and y[i] == np.float32(e.adherence_score)
        elif arm == "two_tower":
            from src.training.two_tower_pretrain import ACTIVITY_TYPE_VOCAB, TRAINING_PHASE_VOCAB
            arrs = rest
            assert arrs[3][i] == ACTIVITY_TYPE_VOCAB.index(e.proposed_activity_type)
            assert arrs[4][i] == TRAINING_PHASE_VOCAB.index(e.training_phase)
            assert arrs[5][i] == np.float32(e.adherence_score)
        elif arm in SEQ:
            from src.models.transformer import sequence_encoder as se
            seqs, _ = ctx
            tok = se.encode_candidate(p, plan, 0.0, 0.0, np.zeros(N)).numpy()
            lo, hi = se.N_RUNNER_FEATURES, se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES
            assert np.array_equal(seqs[i][-1, lo:hi], tok[lo:hi]) and rest[i] == np.float32(e.adherence_score)
        else:
            from src.models.tfn.tfn_recommender import _plan_features
            Pm, y = rest
            assert np.array_equal(Pm[i], _plan_features({**e.__dict__, **proposed_plan(e)})) \
                and y[i] == np.float32(e.adherence_score)
