"""Real gaps: a missed session is a gap in the plan-makers' view of the log.

The tests:

- G1, the closed-leak property, every configuration. Two logs identical except for the missed rows (their outcome
  fields altered, or the rows deleted) give:
  (a) identical training rows, inputs and targets at every trainer site (the twelve);
  (b) in every driver's own week loop, a history at each selection that is the view of what the driver stored, and a
      recommender carry that is the last observed non-rest entry (the stored rows are the full record);
  (c) identical selections at L1 and L2 in the leak harness, for every live configuration, with the simulator's own
      state (physiology, the constraint layer's carry, last week's volume) held at the dense log's.
- G2: parity, dense as built against gapped as redefined: equal; the two conditions asserted.
- G3: TFN's Banister state at the read day is equal for the dense and the gapped log.
- G4: the trainer's week-start carry equals the driver's carry at selection: sasrec and transformer (adherence and
  distance); two_tower, which receives no carry, its one log-derived week-start input, the parity set.
- G5: the store holds 140 entries per runner, one per day, missed rows included.

Every expected value here is computed with the predicate itself (`_gapped`), not with pf.observed, so each test reads
the same before and after the change. No arm is trained or run and
no outcome is read.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import os

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.log_store import LogStore
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.models.tfn.banister_encoder import BanisterEncoder
from src.models.transformer import sequence_encoder as se
from src.simulation import run_world
from src.simulation.replicate_matrix import LOG_ENTRIES_PER_RUNNER
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed
from src.simulation.training_split import build_training_split
from tests import leak_harness as LH
import tests.test_proposal_fields as proposal_tests

cohort = proposal_tests.cohort   # the module-scoped fixture, reused (the driver loop's runners)

# The outcome fields a missed row carries; G1's "fields altered" variant changes every one of them. The adherence
# score is above logreg's ADHERENCE_THRESHOLD (0.85), so a binarized target moves too.
ALTERED = dict(adherence_score=0.95, actual_distance_mi=3.3, actual_duration_min=33.0, actual_rpe_reported=7)
LOOP_RUNNERS = 3
LOOP_WEEKS = range(1, 21)   # every week, so the store's 140 entries per runner are checked (G5)
CARRIED = {"sasrec", "transformer"}                                                  # read last_adh and last_dist
TFN_FAMILY = {"TFN", "TFN-no-physio", "TFN-no-fitness", "TFN-no-constraint"}          # pass prev_adherence
NO_HISTORY = proposal_tests.OWN_SELECTION                                                       # heuristic, oracle
CARRY_COLS = [se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES, se.N_RUNNER_FEATURES + se.N_PLAN_FEATURES + 1]


def _gapped(entries):
    """What a plan-maker sees (the view): every entry whose status is not missed. Written here, not imported."""
    return [e for e in entries if e.adherence_status not in MISSED_STATUSES]


def _carry(hist):
    """The recommender carry after hist: the last non-rest entry's (adherence, distance), else (1.0, 0.0)."""
    nonrest = [e for e in hist if e.prescribed_activity_type != "rest"]
    return (nonrest[-1].adherence_score, nonrest[-1].actual_distance_mi) if nonrest else (1.0, 0.0)


def _sorted(es):
    return sorted(es, key=lambda e: (e.week_number, e.day_number))


def _keys(es):
    """Each entry's (week, day): one entry per day per runner, and log_id is assigned only when the store writes."""
    return [(e.week_number, e.day_number) for e in es]


def _write(d, logs):
    store = LogStore(log_dir=d)
    with store.buffered():
        for es in logs.values():
            store.append_many(list(es))
    return d


def _variants(stored):
    """{A: dense, B: missed rows' outcome fields altered, C: missed rows deleted}, each {runner: entries}."""
    return {"A": stored,
            "B": {r: [dataclasses.replace(e, **ALTERED) if e.adherence_status in MISSED_STATUSES else e for e in es]
                  for r, es in stored.items()},
            "C": {r: _gapped(es) for r, es in stored.items()}}


# ================================================================ G1 (a): the twelve trainer sites
@pytest.fixture(scope="module")
def three_logs(test_cohort, tmp_path_factory):
    training, _ = build_training_split(copy.deepcopy(test_cohort))
    P = training[:4]
    d = str(tmp_path_factory.mktemp("gaps_A"))
    LH.gen_logs(P, d)
    stored = {r: _sorted(es) for r, es in LogStore(log_dir=d).load_all_runners().items()}
    v = _variants(stored)
    dirs = {"A": d, "B": _write(str(tmp_path_factory.mktemp("gaps_B")), v["B"]),
            "C": _write(str(tmp_path_factory.mktemp("gaps_C")), v["C"])}
    n_missed = sum(e.adherence_status in MISSED_STATUSES for es in stored.values() for e in es)
    return {"P": P, "dirs": dirs, "n_missed": n_missed}


SITES = ["xgb", "xgb-fixed", "sasrec", "transformer", "sequence_encoder", "two_tower", "TFN", "TFN-no-physio",
         "logreg", "logreg-interaction", "graph_encoder", "multitask"]
SITE_MODULE = {
    "xgb": "src.models.xgb.xgb_recommender", "xgb-fixed": "src.models.xgb.xgb_fixed_recommender",
    "sasrec": "src.models.sasrec.sasrec_recommender", "transformer": "src.models.transformer.transformer_recommender",
    "sequence_encoder": "src.models.transformer.sequence_encoder",
    "two_tower": "src.training.two_tower_pretrain", "TFN": "src.models.tfn.tfn_recommender",
    "TFN-no-physio": "src.simulation.tfn_no_physio_simulation", "logreg": "src.models.logreg.logreg_recommender",
    "logreg-interaction": "src.models.logreg.logreg_interaction_recommender",
    "graph_encoder": "src.models.tfn.graph_encoder", "multitask": "src.models.tfn.multitask_scorer"}


def _arrays(x):
    """Every array in a nested return value, in a fixed order."""
    if isinstance(x, dict):
        return [a for k in sorted(x) for a in _arrays(x[k])]
    if isinstance(x, (list, tuple)) and x and not isinstance(x[0], (int, float, str, np.floating, np.integer)):
        return [a for v in x for a in _arrays(v)]
    return [np.asarray(x)]


def _rows(site, P, d, monkeypatch):
    """Everything the site builds from the log at d: rows, inputs and targets."""
    mod = importlib.import_module(SITE_MODULE[site])
    if site in ("xgb", "logreg", "logreg-interaction"):
        return _arrays(mod.build_training_data(P, d))
    if site == "xgb-fixed":
        return _arrays(mod.training_rows(P, d))
    if site in ("sasrec", "transformer"):
        from tests.test_week_start_training_rows import _identity_stats
        with LH.quiet():
            return _arrays(mod.build_training_data(P, d, _identity_stats()))
    if site == "sequence_encoder":
        with LH.quiet():
            return _arrays(mod.corpus_statistics(P, d))
    if site == "two_tower":
        with LH.patched(mod, "TRAINING_DIR", d), LH.quiet(), LH.without_constant_column_check():
            return _arrays(mod._build_numpy_dataset(P, stats={}))
    logs = {r: _sorted(es) for r, es in LogStore(log_dir=d).load_all_runners().items()}
    if site == "graph_encoder":
        return _arrays([mod.response_rows(logs[r]) for r in sorted(logs)])
    if site == "multitask":
        return _arrays(mod.derive_multitask_labels([e for r in sorted(logs) for e in logs[r]
                                                    if e.prescribed_activity_type != "rest"]))
    cap = {}

    def stub(R, P_, y, groups=None, held_out=None, graph=None):
        cap.update(R=np.array(R), P=np.array(P_), y=np.array(y, dtype=float), g=np.array(groups))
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
    return _arrays(cap)


def _same(a, b):
    return len(a) == len(b) and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("variant", ["B", "C"])
@pytest.mark.parametrize("site", SITES)
def test_missed_rows_reach_no_training_row_input_or_target(three_logs, site, variant, monkeypatch):
    assert three_logs["n_missed"] > 0, "the logs hold no missed row: the check would not bite"
    a = _rows(site, three_logs["P"], three_logs["dirs"]["A"], monkeypatch)
    b = _rows(site, three_logs["P"], three_logs["dirs"][variant], monkeypatch)
    assert _same(a, b), f"{site}: the training rows read the missed rows (variant {variant})"


# ================================================================ G1 (b), G4, G5: every driver's own week loop
def _loop(name, runners, tmp_path_factory):
    """Run `name`'s own _run_week over every week with selection stubbed, recording at each
    selection the history and the carry it is handed."""
    from src.constraints.constraint_layer import ConstraintLayer
    seen = {}

    def stub_select(*args, **kwargs):
        profile = kwargs.get("profile", args[0] if args else None)
        pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
        hist = kwargs.get("log_history", args[2] if len(args) > 2 else None)
        if name in CARRIED:
            carry = (args[3], args[4])
        elif name in TFN_FAMILY:
            carry = (kwargs["prev_adherence"],)
        else:
            carry = ()
        seen[(profile.runner_id, pool[0]["week_number"])] = {
            "hist": _keys(hist), "carry": carry,
            "parity": pf.parity_vector(list(hist), *pf.pool_read_day(pool))}
        return pool[0]

    mod_name, cls_name = proposal_tests.DRIVERS[name]
    module = proposal_tests._mod(mod_name)
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    d = str(tmp_path_factory.mktemp(f"loop_{name}"))
    store = LogStore(log_dir=d)
    rec = type("Stub", (), {"select_plan": staticmethod(stub_select), "config": None})()
    sim = proposal_tests._made(getattr(module, cls_name), constraint=layer, _constraint=layer, store=store, _store=store,
                     recommender=rec, _recommender=rec, label=name, config=None, world=run_world.DEFAULT,
                     _physiology=PhysiologyCohort(world=run_world.DEFAULT),
                     _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                     _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                     _prev_adherence={p.runner_id: 1.0 for p in runners},
                     _rec_adherence={p.runner_id: 1.0 for p in runners},
                     _last_distance={p.runner_id: 0.0 for p in runners},
                     _injury_flags={p.runner_id: False for p in runners},
                     _log_history={p.runner_id: [] for p in runners})
    if name == "two_tower":
        sim._select_plan = stub_select
    if name in NO_HISTORY:
        sim._select_plan = lambda p, week, phase, candidates, pool, wearable: (pool[0], None)
    with replicate_seed(42), store.buffered():
        for week in LOOP_WEEKS:
            if name == "TFN-no-fitness":
                sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                              MARATHON_PHASE_SCHEDULE[week])
            else:
                sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
    stored = {r: _sorted(es) for r, es in LogStore(log_dir=d).load_all_runners().items()}
    held = {r: _keys(h) for r, h in getattr(sim, "_log_history", {}).items()}
    return {"runners": runners, "dir": d, "stored": stored, "seen": seen, "held": held}


@pytest.fixture(scope="module")
def loops(cohort, tmp_path_factory):
    with LH.quiet():
        return {name: _loop(name, cohort[:LOOP_RUNNERS], tmp_path_factory) for name in proposal_tests.DRIVERS}


@pytest.mark.parametrize("name", [n for n in proposal_tests.DRIVERS if n not in NO_HISTORY])
def test_every_driver_hands_its_plan_maker_the_view(loops, name):
    L = loops[name]
    missed_read = carry_bites = 0
    for (rid, w), got in L["seen"].items():
        before = [e for e in L["stored"][rid] if e.week_number < w]
        view = _gapped(before)
        missed_read += len(view) < len(before)
        assert got["hist"] == _keys(view), f"{name}: week {w} history holds a missed row"
        if name in CARRIED | TFN_FAMILY:
            exp = _carry(view)
            carry_bites += _carry(before) != exp
            assert got["carry"] == exp[:len(got["carry"])], (name, rid, w, got["carry"], exp)
    assert missed_read, f"{name}: no selection followed a missed row: the history check would not bite"
    if name in CARRIED | TFN_FAMILY:
        assert carry_bites, f"{name}: no week whose last non-rest entry was missed: the carry check would not bite"
    for rid, es in L["stored"].items():   # the history the driver keeps is the view of its own record, in order
        assert L["held"][rid] == _keys(_gapped(es)), name


@pytest.mark.parametrize("name", list(proposal_tests.DRIVERS))
def test_the_store_keeps_every_row(loops, name):
    L = loops[name]
    assert LOG_ENTRIES_PER_RUNNER == 140
    n_missed = 0
    for rid, es in L["stored"].items():
        assert len(es) == LOG_ENTRIES_PER_RUNNER, (name, rid, len(es))
        assert sorted((e.week_number, e.day_number) for e in es) == \
            [(w, d) for w in LOOP_WEEKS for d in range(1, 8)], (name, rid)
        n_missed += sum(e.adherence_status in MISSED_STATUSES for e in es)
    assert n_missed, f"{name}: the store holds no missed row: the check would not bite"


@pytest.mark.parametrize("arm", sorted(CARRIED))
def test_the_trainers_week_start_carry_is_the_drivers(loops, arm):
    from tests.test_week_start_training_rows import _identity_stats
    L = loops[arm]
    mod = importlib.import_module(SITE_MODULE[arm])
    with LH.quiet():
        seqs, masks, _, rids = mod.build_training_data(L["runners"], L["dir"], _identity_stats())
    stored = LogStore(log_dir=L["dir"]).load_all_runners()
    keys = [(rid, e.week_number) for rid, es in stored.items() for e in _gapped(_sorted(es))
            if e.prescribed_activity_type != "rest"]
    assert len(keys) == len(seqs) and [k[0] for k in keys] == list(rids)
    got = np.asarray(seqs)[:, -1, CARRY_COLS]
    exp = np.array([L["seen"][k]["carry"] for k in keys], dtype=np.float32)
    bad = [(keys[i], tuple(got[i]), tuple(exp[i])) for i in np.flatnonzero((got != exp).any(axis=1))]
    assert not bad, f"{arm}: {len(bad)} of {len(keys)} rows' carry is not the driver's, e.g. {bad[:3]}"


def test_two_towers_week_start_input_is_the_drivers(loops, monkeypatch):
    L = loops["two_tower"]
    mod = importlib.import_module(SITE_MODULE["two_tower"])
    calls = []
    real = pf.parity_vector

    def rec(entries, week, day=1):
        v = real(entries, week, day)
        calls.append((week, v))
        return v
    monkeypatch.setattr(mod.pf, "parity_vector", rec)
    with LH.patched(mod, "TRAINING_DIR", L["dir"]), LH.quiet(), LH.without_constant_column_check():
        out = mod._build_numpy_dataset(L["runners"], stats={})
    monkeypatch.setattr(mod.pf, "parity_vector", real)
    rids = list(out[-1])
    assert len(calls) == len(rids)
    bad = [(r, w) for r, (w, v) in zip(rids, calls) if not np.array_equal(v, L["seen"][(r, w)]["parity"])]
    assert not bad, f"two_tower: {len(bad)} of {len(rids)} rows' parity is not the driver's, e.g. {bad[:3]}"


# ================================================================ G1 (c): L1 and L2, every live configuration
@pytest.fixture(scope="module")
def harness_world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:8]))
    d = str(tmp_path_factory.mktemp("gaps_harness"))
    H = {r: _sorted(es) for r, es in LH.gen_logs(P, d).items()}
    return {"P": P, "H": H, "A": LH.Harness(P, P, d), "v": _variants(H)}


# heuristic and oracle read no log at selection (their _select_plan takes no history; OWN_SELECTION), and
# varying the simulator's own state reached neither L1 nor L2 for them: G1 (c) holds for them by construction, a
# derivation, so they are not counted here.
# G1 (c) is in fact a derivation for every configuration: with sim_H held, everything Harness.run hands a plan-maker
# from H is built from observed(H) (tests/leak_harness.py, Harness.run), and observed of A, B and C are the same
# entries, so no change to src/ can fail it; only the harness's own preload can. It shows that the harness models the
# drivers' view. That the drivers keep that view is G1 (b), and training is G1 (a). Its 36 cases are not counted as
# evidence about src/.
@pytest.mark.parametrize("variant", ["B", "C"])
@pytest.mark.parametrize("config", [c for c in LH.live_configs() if c not in NO_HISTORY])
def test_identical_selections_at_l1_and_l2(harness_world, config, variant):
    W = harness_world
    before = {r: LH.history(W["H"], r) for r in W["H"]}
    assert any(len(_gapped(h)) < len(h) for h in before.values()), "no missed row before the read week"
    # the physiology is replayed from sim_H for each run (the harness's default), so both runs start from one state
    base = W["A"].run(config, W["P"], W["v"]["A"], sim_H=W["H"])
    other = W["A"].run(config, W["P"], W["v"][variant], sim_H=W["H"])
    d = LH.diff_runs(base, other)
    assert (d["L1"][0], d["L2"][0]) == (0, 0), f"{config}, variant {variant}: {d}"


# ================================================================ G2, G3: the readers, dense against gapped
@pytest.fixture(scope="module", params=["turnover", "monotone"])
def dense(request, test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:8]))
    H = LH.gen_logs(P, str(tmp_path_factory.mktemp(f"gaps_dense_{request.param}")), world=request.param)
    return {r: _sorted(es) for r, es in H.items()}


def test_the_view_is_the_predicate_and_keeps_rest(dense):
    for es in dense.values():
        assert pf.observed(es) == _gapped(es)
        assert all(e.adherence_status not in MISSED_STATUSES for e in es if e.prescribed_activity_type == "rest")


def test_parity_dense_as_built_equals_gapped_as_redefined(dense):
    col = pf.FEATURE_NAMES.index("missed_14d")
    n_bite = 0
    for es in dense.values():
        # The two conditions: (1) rest days keep their entries; (2) every other day has exactly one entry
        assert all(e.adherence_status not in MISSED_STATUSES for e in es if e.prescribed_activity_type == "rest")
        assert sorted((e.week_number, e.day_number) for e in es) == [(w, d) for w in range(1, 21) for d in range(1, 8)]
        for w in range(2, 21):
            h = [e for e in es if e.week_number < w]
            d = pf.day_index(w, 1)
            exp = pf.parity_vector(h, w, 1).copy()
            # as built: missed_14d counted the missed rows dated in the 14 days before the read day
            exp[col] = sum(e.adherence_status in MISSED_STATUSES and d - 14 <= pf.day_index(e.week_number, e.day_number)
                           for e in h)
            n_bite += exp[col] > 0
            # missed_lags is 1.0 on a day with no entry (parity_features docstring, group 5), so it reads the
            # gaps as missed_14d does: the dense log has an entry on every day, and the gapped one lacks each missed
            # row's day.
            missed_days = {pf.day_index(e.week_number, e.day_number) for e in h if e.adherence_status in MISSED_STATUSES}
            lag0 = pf.FEATURE_NAMES.index(f"missed_lag_{pf.MISSED_LAGS_D}d")
            exp[lag0:lag0 + pf.MISSED_LAGS_D] = [float(d - k in missed_days) for k in range(pf.MISSED_LAGS_D, 0, -1)]
            got = pf.parity_vector(_gapped(h), w, 1)
            assert np.array_equal(got, exp), (w, dict(zip(pf.FEATURE_NAMES, got)), dict(zip(pf.FEATURE_NAMES, exp)))
    assert n_bite, "no read with a missed row in its window: the check would not bite"


def test_tfns_state_at_the_read_day_is_gap_invariant(dense):
    enc = BanisterEncoder()
    trailing = 0
    for es in dense.values():
        for w in range(2, 21):
            h = [e for e in es if e.week_number < w]
            g = _gapped(h)
            rd = pf.day_index(w, 1)
            trailing += bool(g) and pf.day_index(g[-1].week_number, g[-1].day_number) < rd - 1
            a, b = enc.compute_state(h, as_of_day=rd), enc.compute_state(g, as_of_day=rd)
            assert (a.fitness, a.fatigue, a.readiness) == (b.fitness, b.fatigue, b.readiness), (w, a, b)
    assert trailing, "no gapped history ends before the day before the read: the end-gap branch would not run"
