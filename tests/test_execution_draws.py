"""How much of a session is run. The nine tests:

1. The guard: a running session prescribed 0.0 mi raises.
2. Skipping and amount are separate: with the execution stream perturbed, the skipped set is unchanged.
   (The skip is itself a draw on the execution stream, so every S2 label is perturbed and the skip's two are not.)
3. No per-runner execution parameter reads profile_type: two profiles identical but for type get identical S2 draws.
4. The disrupted set is plan-independent: the same (runner, week, day) set under two different picks.
5. The bands: typical in [0.95, 1.00]; obligation in [0.53, 0.73]; under-reach in [0.70, 0.90] when f >= 0.8205,
   reported one point harder; rounding within 5%, both ways.
   (The bands are the execution share, read with the overrun habit off, OVERRUN_RATE = 0; an overrun run lies outside them by
   design, and its bound is tests/test_overrun_habit.py's (v).)
6. Option A's law: at fixed f, the mean share over many draws is 0.975 x f, to a stated tolerance.
7. The filter: two training logs identical but for the label of missed rows give identical targets in every arm,
   at all 11 target sites.
8. A completed session is never scaled by m; the missed share tracks 1 - m.
9. The worlds stay paired: the execution and availability uniforms are identical in both worlds.

No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import importlib
import os

import numpy as np
import pytest

from src.data_gen.log_store import LogStore
from src.data_gen import parity_features as pf
from src.data_gen.profile_generator import PROFILE_TYPES
from src.data_gen.parity_features import MISSED_STATUSES
from src.simulation import adherence_model as am
from src.simulation import week_context as wc
from src.simulation.runner_physiology import EXECUTED_STATUSES, RUN_ACTIVITIES, PhysiologyReading
from src.simulation.training_split import build_training_split
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf

NEUTRAL = PhysiologyReading.neutral()
DAYS = [(w, d) for w in range(1, 21) for d in range(1, 8)]


def _sa(p, act="easy_run", dist=5.0, rpe=5, w=1, d=1, m=1.0, reading=NEUTRAL, dur=None):
    if act not in RUN_ACTIVITIES and dur is None:
        dur = 45.0
    return am.simulate_adherence(p, act, dist if act in RUN_ACTIVITIES else 0.0, rpe, w, d,
                                 executed_load_multiplier=m, physiology=reading, prescribed_duration_min=dur)


@pytest.fixture(scope="module")
def runners(test_cohort):
    return test_cohort[:24]


# 1 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("act", sorted(RUN_ACTIVITIES))
def test_1_a_running_session_prescribed_zero_miles_raises(runners, act):
    with pytest.raises(ValueError, match="has no executed share"):
        am.simulate_adherence(runners[0], act, 0.0, 5, 1, 1, executed_load_multiplier=1.0, physiology=NEUTRAL)
    assert len(_sa(runners[0], act, 0.01)) == 5     # anything prescribed is executed or missed, not refused


def test_1_a_non_running_session_prescribed_no_time_raises(runners):
    with pytest.raises(ValueError, match="no time prescribed"):
        _sa(runners[0], "cross_train", dur=0.0)


# 2 ---------------------------------------------------------------------------------------------------------------
def test_2_the_skip_does_not_read_the_amounts_draws(runners, monkeypatch):
    def statuses():
        return {(p.runner_id, w, d): _sa(p, "interval", 6.0, 9, w, d) for p in runners for w, d in DAYS}
    base = statuses()
    # The skip is a draw on EXECUTION_STREAM ("skip", "skip_propensity"), so perturbing the stream moves it by
    # construction. The property, skipping and amount are separate, is read by perturbing every other label's key and
    # neither of the skip's (every execution draw is _execution_uniform's, read by global name).
    real = am._execution_uniform
    monkeypatch.setattr(am, "_execution_uniform", lambda label, *parts: real(
        label if label in ("skip", "skip_propensity") else label + "-perturbed", *parts))
    pert = statuses()
    skipped = {k for k, v in base.items() if v[3] == "skipped"}
    assert skipped, "no skip in the sample: the check would not bite"
    assert skipped == {k for k, v in pert.items() if v[3] == "skipped"}
    assert sum(base[k] != pert[k] for k in base if base[k][3] in EXECUTED_STATUSES) > 0, \
        "the perturbation moved no amount: the check would not bite"


# 3 ---------------------------------------------------------------------------------------------------------------
def test_3_no_execution_draw_reads_the_profile_type(runners):
    n = 0
    for p in runners[:8]:
        # The types are the generator's own list, which build_profiles draws the cohort's labels from
        # (profile_generator.PROFILE_TYPES).
        for t in PROFILE_TYPES:
            q = dataclasses.replace(p, profile_type=t)
            assert am.execution_traits(q.runner_id) == am.execution_traits(p.runner_id)
            for w, d in DAYS[::5]:
                a, b = _sa(p, w=w, d=d), _sa(q, w=w, d=d)
                if a[3] in EXECUTED_STATUSES and b[3] in EXECUTED_STATUSES:
                    assert a == b, (p.runner_id, t, w, d)
                    n += 1
    assert n > 100


# 4 ---------------------------------------------------------------------------------------------------------------
def test_4_the_disrupted_set_does_not_depend_on_the_plan(runners):
    plans = [("easy_run", 5.0, 4), ("interval", 6.0, 9), ("cross_train", 0.0, 3), ("long_run", 16.0, 6)]
    sets = []
    for act, dist, rpe in plans:
        sets.append({(p.runner_id, w, d) for p in runners for w, d in DAYS
                     if _sa(p, act, dist, rpe, w, d, m=wc.week_context(p.runner_id, w).executed_load_multiplier)[3]
                     == "disrupted"})
    assert sets[0] and all(s == sets[0] for s in sets), [len(s) for s in sets]


# 5 ---------------------------------------------------------------------------------------------------------------
# The overrun habit is off here.
def test_5_the_bands(runners, monkeypatch):
    monkeypatch.setattr(am, "OVERRUN_RATE", 0.0)
    seen = {"typical": 0, "under": 0, "oblig": 0, "round_up": 0, "round_down": 0}
    tired = dataclasses.replace(NEUTRAL, fatigue_term=0.2)       # f = 0.905 >= 0.8205: under-reach unscaled
    f = am.fatigue_execution_factor(tired)
    assert f >= am.UNDERREACH_SATURATION
    for p in runners:
        _, unit = am.execution_traits(p.runner_id)
        for w, d in DAYS:
            share, under, oblig = am.execution_share(p.runner_id, w, d, f)
            if not under and not oblig:
                assert 0.95 <= share <= 1.00
                seen["typical"] += 1
            elif oblig and not under:
                assert 0.53 <= share <= 0.73
                seen["oblig"] += 1
            elif under and not oblig:
                assert 0.70 <= share <= 0.90
                seen["under"] += 1
            out = _sa(p, "easy_run", 7.3, 5, w, d, reading=tired)
            if out[3] not in EXECUTED_STATUSES:
                continue
            # The drift against the type's typical length is added to the base step.
            base = 6 if under else 5                                # one point harder only on an under-reach
            assert out[2] == max(1, min(10, int(math.floor(base + am.rpe_drift("easy_run", out[1]) + 0.5))))
            intended = 7.3 * share
            assert abs(out[0] - intended) <= 0.05 * intended + 0.005
            if unit == "mi" and abs(out[0] - round(out[0])) < 1e-9 and abs(out[0] - intended) > 0.006:
                seen["round_up" if out[0] > intended else "round_down"] += 1
    assert all(v > 0 for v in seen.values()), seen


# 6 ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fatigue_term", [0.0, 0.1, 0.3, 0.4, 0.8, 1.5])
def test_6_option_a_the_mean_share_is_0975_f(monkeypatch, fatigue_term):
    monkeypatch.setattr(am, "OBLIGATION_RATE", 0.0)       # the law is the fatigue channel's alone
    f = am.fatigue_execution_factor(dataclasses.replace(NEUTRAL, fatigue_term=fatigue_term))
    shares = [am.execution_share(f"r{i:05d}", w, d, f)[0] for i in range(150) for w, d in DAYS]
    assert abs(np.mean(shares) - 0.975 * f) < 0.004, (f, np.mean(shares))


# 7 ---------------------------------------------------------------------------------------------------------------
SITES = ["xgb", "xgb-fixed", "sasrec", "transformer", "two_tower", "TFN", "TFN-no-physio", "logreg",
         "logreg-interaction", "graph_encoder", "multitask"]
SITE_MODULE = {
    "xgb": "src.models.xgb.xgb_recommender", "xgb-fixed": "src.models.xgb.xgb_fixed_recommender",
    "sasrec": "src.models.sasrec.sasrec_recommender", "transformer": "src.models.transformer.transformer_recommender",
    "two_tower": "src.training.two_tower_pretrain", "TFN": "src.models.tfn.tfn_recommender",
    "TFN-no-physio": "src.simulation.tfn_no_physio_simulation", "logreg": "src.models.logreg.logreg_recommender",
    "logreg-interaction": "src.models.logreg.logreg_interaction_recommender",
    "graph_encoder": "src.models.tfn.graph_encoder", "multitask": "src.models.tfn.multitask_scorer"}


@pytest.fixture(scope="module")
def two_logs(test_cohort, tmp_path_factory):
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    P = training[:4]
    d = str(tmp_path_factory.mktemp("d2_filter_a"))
    LH.gen_logs(P, d)
    stored = LogStore(log_dir=d).load_all_runners()
    missed = [e for es in stored.values() for e in es if e.adherence_status in MISSED_STATUSES]
    d2 = str(tmp_path_factory.mktemp("d2_filter_b"))
    store = LogStore(log_dir=d2)
    with store.buffered():
        for es in stored.values():
            store.append_many([dataclasses.replace(e, adherence_score=0.77)
                               if e.adherence_status in MISSED_STATUSES else e for e in es])
    return {"P": P, "a": d, "b": d2, "n_missed": len(missed)}


def _targets(site, P, d, monkeypatch):
    mod = importlib.import_module(SITE_MODULE[site])
    if site in ("xgb", "logreg"):
        return np.asarray(mod.build_training_data(P, d)[1], dtype=float)
    if site in ("xgb-fixed", "logreg-interaction"):
        return np.asarray(mod.build_training_data(P, d)[1], dtype=float)
    if site in ("sasrec", "transformer"):
        from tests.test_week_start_training_rows import _identity_stats
        with LH.quiet():
            return np.asarray(mod.build_training_data(P, d, _identity_stats())[2], dtype=float)
    if site == "two_tower":
        with LH.patched(mod, "TRAINING_DIR", d), LH.quiet(), LH.without_constant_column_check():
            return np.asarray(mod._build_numpy_dataset(P, stats={})[5], dtype=float)   # the target is [5]
    if site == "graph_encoder":
        logs = LogStore(log_dir=d).load_all_runners()
        return np.asarray([y for r in sorted(logs) for _, y in mod.response_rows(logs[r])], dtype=float)
    if site == "multitask":
        logs = LogStore(log_dir=d).load_all_runners()
        adh, inj, otr = mod.derive_multitask_labels([e for r in sorted(logs) for e in logs[r]
                                                      if e.prescribed_activity_type != "rest"])
        return np.concatenate([adh, otr]).astype(float)
    cap = {}

    def stub(R, P_, y, groups=None, held_out=None, graph=None):
        cap.update(y=np.array(y, dtype=float))
    if site == "TFN":
        rec = mod.TFNRecommender(config=mod.TFNConfig(use_graph=False, use_uncertainty=False), random_seed=42)
        rec.scorer.train = stub
    else:
        rec = mod.TFNNoPhysioRecommender()
        rec._graph_encoder.fit = lambda *a, **k: None
        rec._graph_encoder.fit_responses = lambda *a, **k: None
        rec._scorer.train = stub
        monkeypatch.setattr(mod, "MCDropoutWrapper", lambda *a, **k: None)
    with LH.quiet():
        rec.train(P, d, graph_pool=list(P))
    return cap["y"]


@pytest.mark.parametrize("site", SITES)
def test_7_a_missed_rows_label_reaches_no_target(two_logs, site, monkeypatch):
    assert two_logs["n_missed"] > 0, "the logs hold no missed row: the check would not bite"
    a = _targets(site, two_logs["P"], two_logs["a"], monkeypatch)
    b = _targets(site, two_logs["P"], two_logs["b"], monkeypatch)
    assert a.shape == b.shape and np.array_equal(a, b), site


def test_7_the_sites_import_one_predicate():
    # Each site reads the view, pf.observed, which applies the one predicate; the property is tested in
    # tests/test_real_gaps.py.
    for site, name in SITE_MODULE.items():
        m = importlib.import_module(name)
        assert getattr(m, "observed", None) is pf.observed or getattr(m, "pf", None) is pf, site
    assert pf.MISSED_STATUSES is MISSED_STATUSES


# 8 ---------------------------------------------------------------------------------------------------------------
def test_8_m2_a_completed_session_is_never_scaled_by_m(runners):
    # The control's rate is the built miss probability, min(1, (1 - m) x s), with s the
    # runner's bad-week rate times the taper factor in weeks 18-20.
    for m in (0.3, 0.6, 0.9):
        n_missed = n = 0
        want = 0.0
        for p in runners:
            for w, d in DAYS:
                full = _sa(p, w=w, d=d, m=1.0)
                out = _sa(p, w=w, d=d, m=m)
                if full[3] not in EXECUTED_STATUSES:
                    continue
                n += 1
                want += 1.0 - am.badweek_threshold(m, p.runner_id, w)
                if out[3] == "disrupted":
                    n_missed += 1
                    assert out == (0.0, 0.0, 1, "disrupted", 0.0)
                else:
                    assert out == full
        assert abs(n_missed / n - want / n) < 0.05, (m, n_missed, n, want / n)


# 9 ---------------------------------------------------------------------------------------------------------------
def test_9_the_worlds_share_every_execution_draw(test_cohort, tmp_path):
    from src.simulation import run_world
    P = copy.deepcopy(list(test_cohort[:3]))
    logs = {}
    for w in ("turnover", "monotone"):
        d = str(tmp_path / w)
        os.makedirs(d)
        logs[w] = LH.gen_logs(P, d, world=w)
    assert run_world.World("turnover") != run_world.World("monotone")
    key = {w: {(e.runner_id, e.week_number, e.day_number): e for es in logs[w].values() for e in es} for w in logs}
    assert key["turnover"].keys() == key["monotone"].keys()
    dis = {w: {k for k, e in key[w].items() if e.adherence_status == "disrupted"} for w in key}
    assert dis["turnover"] and dis["turnover"] == dis["monotone"]
    # The world reaches execution only through the fatigue factor f; the execution
    # stream's keys hold no world by construction (execution_share's arguments).
