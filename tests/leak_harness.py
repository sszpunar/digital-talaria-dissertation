"""
leak_harness.py
---------------
Shared by tests/test_value_property_leak.py and tools/measure_2N.py. Not a test
module: pytest collects nothing here.

Drives a live-matrix configuration through ITS OWN SIMULATION's _run_week
for one week, with the history preloaded from a fixed log and every trained
model replaced by a deterministic stub, and records two layers of input at
every plan selection:

  L1  the select boundary: everything the simulation hands the recommender
      (profile, pool, history, scalars, wearable), serialized exactly;
  L2  what reaches the model: the feature arrays each arm builds, TFN's
      runner context, plan features, Banister states, safety-gate
      check-in and anomaly-detector arguments; the heuristic's arguments;
      the oracle's played-week outcomes (it reads true state BY DESIGN).

The simulations are the path a wired caller of parity_features will sit on
(src/simulation/*_simulation.py), so this exercises that path, which a
recommender-level harness does not.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import datetime
import hashlib
import io
import json
import os
import shutil
import tempfile
import types
from typing import Callable, Dict, List, Optional

import numpy as np

from src.data_gen.parity_features import N_PARITY_FEATURES as PARITY_WIDTH
from src.data_gen.parity_features import observed   # the plan-makers' view, as the drivers keep it
from tests.property_check_harness import CALENDAR_DATE, fixed_calendar   # shared

READ_WEEK = 9
# The L2 records whose last PARITY_WIDTH columns are the parity set: kept as VALUES under
# "P", beside L2's digests, for test_value_property_leak's Case P. TFN-B records no runner context.
def stub_graph(encoder, profiles, pool, logs) -> None:
    """A graph block built as TFNRecommender.train builds it (fit, then the response table
    from the pool runners' scorer rows), with its untrained initial weights marked trained: a stub, as every
    model here is. Its output is recorded at L2 as "graph embedding (encode)" inside a select call."""
    from src.models.tfn.graph_encoder import response_rows
    with quiet():
        encoder.fit(profiles, pool=pool)
        encoder.fit_responses({r: response_rows(l) for r, l in logs.items()})
    encoder.mark_trained()
    enc = encoder.encode

    def encode(runner_id, *a, **k):
        v = enc(runner_id, *a, **k)
        if CAP.rid is not None:
            CAP.rec("L2", "graph embedding (encode)", np.asarray(v))
        return v
    encoder.encode = encode


PARITY_RECORDS = frozenset({"X (predict_proba)", "X (model.predict)", "seq (_forward)", "runner tower[0]",
                            "runner_context (scorer input)"})
CONFIRMATORY = (2_000_000, 2_003_000)


# ---------------------------------------------------------------- utilities
@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


@contextlib.contextmanager
def without_constant_column_check():
    """two_tower does not refuse a column constant over its fit rows, so there is no check to
    switch off and this does nothing; kept so that its callers read the same."""
    yield


def _obj(cls, **attrs):
    o = object.__new__(cls)
    for k, v in attrs.items():
        setattr(o, k, v)
    return o


def _canon(x):
    """An exact, order-stable JSON form: floats by hex, arrays by bytes."""
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {"__dc__": type(x).__name__,
                **{f.name: _canon(getattr(x, f.name)) for f in dataclasses.fields(x)}}
    if isinstance(x, dict):
        return {"__d__": [[str(k), _canon(v)] for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))]}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        return {"__nd__": a.dtype.str, "shape": list(a.shape), "hex": a.tobytes().hex()}
    if hasattr(x, "numpy") and callable(x.numpy):
        return _canon(np.asarray(x.numpy()))
    if isinstance(x, (float, np.floating)):
        return {"__f__": float(x).hex()}
    if isinstance(x, (int, np.integer)):
        return int(x)
    return {"__repr__": repr(x)}


def digest(x) -> str:
    return hashlib.sha256(json.dumps(_canon(x), sort_keys=True).encode()).hexdigest()


def _hs1(b: bytes) -> float:
    return int(hashlib.sha256(b).hexdigest()[:8], 16) / 2.0 ** 32


def _hs(X) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X))
    return np.array([_hs1(np.ascontiguousarray(r).tobytes()) for r in X])


# ---------------------------------------------------------------- cohort and logs
def build_profiles(indices):
    from src.data_gen import profile_generator as pg
    lo, hi = CONFIRMATORY
    assert not any(lo <= i < hi for i in indices), "confirmatory index"
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
            for i in indices]


def load_logs(d) -> Dict[str, list]:
    from src.data_gen.log_store import LogStore
    return {rid: sorted(es, key=lambda e: (e.week_number, e.day_number))
            for rid, es in LogStore(log_dir=d).load_all_runners().items()}


def gen_logs(profiles, d, world="turnover", central_optimum_au_per_day=None) -> Dict[str, list]:
    """The production training-log generator (LogRegSimulation's), seed 42, into d, in world, at C
    (central_optimum_au_per_day; None is run_world.DEFAULT_C)."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import logreg_simulation as lsim
    from src.simulation import run_world
    c = run_world.DEFAULT_C if central_optimum_au_per_day is None else central_optimum_au_per_day
    g = _obj(lsim.LogRegSimulation, constraint=ConstraintLayer(), seed=42, world=world,
             central_optimum_au_per_day=c)
    with patched(lsim, "TRAINING_DIR", d), quiet():
        g._generate_training_logs(profiles)
    return load_logs(d)


def log_diff(a, b):
    """(entries with any field differing, log_id excluded; entries compared)."""
    n = nd = 0
    for rid in a:
        assert len(a[rid]) == len(b[rid])
        for x, y in zip(a[rid], b[rid]):
            n += 1
            nd += any(getattr(x, f.name) != getattr(y, f.name)
                      for f in dataclasses.fields(x) if f.name != "log_id")
    return nd, n


def history(H, rid, week=READ_WEEK):
    return [e for e in H[rid] if e.week_number < week]


def replay_physiology(profiles, H, seed=None, duration_mult=1.0, week=READ_WEEK, world="turnover",
                      central_optimum_au_per_day=None):
    """
    A PhysiologyCohort with every logged session before `week` recorded, as run_day records it.

    run_day records an executed run's DOSE minutes
    (adherence_model.executed_duration_min at the start-of-day reading), not
    its logged (watch) time, so the replay recomputes them from the logged
    distance; every other session records its logged time, which is its dose
    time. duration_mult scales the recorded minutes."""
    from src.simulation.adherence_model import executed_duration_min
    from src.simulation.runner_physiology import EXECUTED_STATUSES, RUN_ACTIVITIES, PhysiologyCohort
    from src.simulation import run_world
    c = run_world.DEFAULT_C if central_optimum_au_per_day is None else central_optimum_au_per_day
    cohort = (PhysiologyCohort(world=world, central_optimum_au_per_day=c) if seed is None
              else PhysiologyCohort(seed=seed, world=world, central_optimum_au_per_day=c))
    for p in profiles:
        ph = cohort.of(p)
        for e in history(H, p.runner_id, week):
            a = e.prescribed_activity_type
            minutes = e.actual_duration_min
            if a in RUN_ACTIVITIES and e.actual_distance_mi > 0.0 and e.adherence_status in EXECUTED_STATUSES:
                minutes = executed_duration_min(p, a, e.actual_distance_mi, ph.reading(e.week_number, e.day_number, a))
            ph.record(e.week_number, e.day_number, a, e.prescribed_rpe_target,
                      e.actual_distance_mi, minutes * duration_mult, e.adherence_status)
    return cohort


# ---------------------------------------------------------------- capture
class _Cap:
    def __init__(self):
        self.rid = None
        self.data = collections.defaultdict(lambda: {"L1": [], "L2": [], "P": []})

    def rec(self, level, name, value):
        assert self.rid is not None, "a model input was recorded outside a select call"
        self.data[self.rid][level].append((name, digest(value)))
        if level == "L2" and name in PARITY_RECORDS:
            self.data[self.rid]["P"].append(np.array(np.asarray(value)[..., -PARITY_WIDTH:]))


CAP = _Cap()


def compare(a, b):
    """(n runners differing, {record name: n runners}) for one level's captures."""
    names = collections.Counter()
    n = 0
    for rid in a:
        x, y = a[rid], b[rid]
        if x == y:
            continue
        n += 1
        if [k for k, _ in x] != [k for k, _ in y]:
            names["<record structure>"] += 1
        else:
            for (k, dx), (_, dy) in zip(x, y):
                if dx != dy:
                    names[k] += 1
    return n, dict(names)


class _Proxy:
    """The recommender as the simulation sees it, with select_plan recorded at L1."""

    def __init__(self, real):
        self._real = real

    def __getattr__(self, name):
        return getattr(self._real, name)

    def select_plan(self, *args, **kwargs):
        prof = kwargs.get("profile", args[0] if args else None)
        CAP.rid = prof.runner_id
        CAP.rec("L1", "select_plan args", [list(args), kwargs])
        return self._real.select_plan(*args, **kwargs)


# ---------------------------------------------------------------- the harness
def live_configs() -> List[str]:
    from src.simulation.replicate_matrix import CONFIGS
    return list(CONFIGS)


class Harness:
    """Stubbed models for every live configuration, built once on (profiles, corpus, Hdir)."""

    def __init__(self, profiles, corpus, Hdir):
        import tensorflow as tf
        from src.models.logreg import logreg_recommender as lr
        from src.models.xgb import xgb_recommender as xr
        from src.models.sasrec import sasrec_recommender as sr
        from src.models.transformer import transformer_recommender as trr
        from src.models.transformer import sequence_encoder as se
        from src.simulation import two_tower_simulation as ttsim
        from src.training import two_tower_pretrain as ttp
        from src.models.tfn import tfn_recommender as tfr
        from src.simulation.replicate_matrix import TFN_LABELS, TFN_REPLICATES

        self.tf, self.ttsim = tf, ttsim
        self.profiles, self.corpus = profiles, corpus
        self.rec = {}
        r = lr.LogRegRecommender()
        r._trained = True
        r.pipeline = types.SimpleNamespace(
            classes_=[0, 1],
            predict_proba=lambda X: (CAP.rec("L2", "X (predict_proba)", np.asarray(X)),
                                     np.column_stack([1 - _hs(X), _hs(X)]))[1])
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}   # no bound, stated, for the stand-in model (TFN's context is
        # captured before its clip too; two_tower's and the sequence arms' paths carry the fitted range)
        self.rec["logreg"] = r
        r = xr.XGBRecommender()
        r._trained = True
        r.model = types.SimpleNamespace(
            predict=lambda X, *a, **k: (CAP.rec("L2", "X (model.predict)", np.asarray(X)), _hs(X))[1])
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}   # no bound, stated, for the stand-in model (TFN's context is
        # captured before its clip too; two_tower's and the sequence arms' paths carry the fitted range)
        self.rec["xgb"] = r
        # the two fixed-class members, stubbed as their twins are
        from src.models.xgb import xgb_fixed_recommender as xf
        r = xf.XGBFixedRecommender()
        r._trained = True
        # its own record name: "X (model.predict)" is in PARITY_RECORDS, and this input has no parity columns
        r.model = types.SimpleNamespace(
            predict=lambda X, *a, **k: (CAP.rec("L2", "X (xgb-fixed model.predict)", np.asarray(X)), _hs(X))[1])
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}
        self.rec["xgb-fixed"] = r
        from src.models.logreg import logreg_interaction_recommender as li
        r = li.LogRegInteractionRecommender()
        r._trained = True
        r.pipeline = types.SimpleNamespace(
            named_steps={},
            decision_function=lambda X: (CAP.rec("L2", "X (decision_function)", np.asarray(X)), _hs(X))[1])
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}
        self.rec["logreg-interaction"] = r

        r = li.LogRegInteractionRecommender(tuning="shared_split")
        r._trained = True
        r.pipeline = types.SimpleNamespace(
            named_steps={},
            decision_function=lambda X: (CAP.rec("L2", "X (decision_function)", np.asarray(X)), _hs(X))[1])
        r.input_range = {"columns": np.zeros(0, dtype=np.int64), "lo": np.zeros(0), "hi": np.zeros(0)}
        self.rec["logreg-interaction-shared"] = r
        # both tables below omit the held-out runners by default, as production's run() and
        # train() do; the TFN tables (_tfn) omit them from the graph pool

        from src.data_gen.log_store import LogStore
        from src.data_gen.validation_runners import validation_runners
        self.corpus_logs = LogStore(log_dir=Hdir).load_all_runners()   # the graph's response rows
        self.held_out = validation_runners(self.corpus_logs)
        st = {}
        with patched(ttp, "TRAINING_DIR", Hdir), quiet(), without_constant_column_check():   # a small fixture
            ttp._build_numpy_dataset(profiles, stats=st)
        self.tt_norm = st
        with quiet():
            stats = se.corpus_statistics(profiles, Hdir)
        for arm, cls in (("sasrec", sr.SASRecRecommender), ("transformer", trr.TransformerRecommender)):
            r = cls()
            r._trained = True
            r.model = object()
            r.normalization = stats

            def fw(seq, mask):
                s, m = seq.numpy(), mask.numpy()
                CAP.rec("L2", "seq (_forward)", s)
                CAP.rec("L2", "mask (_forward)", m)
                return tf.constant([[_hs1(s.tobytes())]], dtype=tf.float32)
            r._forward = fw
            self.rec[arm] = r
        self.tfn_config = {c.label: c for c in tfr.ALL_CONFIGS}
        assert set(TFN_LABELS) <= set(self.tfn_config), "a TFN label with no TFNConfig"
        for label in TFN_LABELS:
            self.rec[label] = self._tfn(tfr, self.tfn_config[label])
        for label, spec in TFN_REPLICATES.items():
            self.rec[label] = self.rec[spec]
        # TFN-no-fitness and TFN-no-constraint carry TFNRecommender(TFNConfig.tfn())
        # (tfn_no_fitness_simulation.py, tfn_no_constraint_simulation.py).
        # TFN-no-fitness's tables are fitted on ZEROED profiles, as
        # TFNNoFitnessSimulation._train fits them (train(profiles=all_profiles_zeroed,
        # graph_pool=zeroed training)); fitted
        # unzeroed, its scorer input would be TFN's. TFN-no-constraint zeroes nothing
        # (TFNNoConstraintSimulation._train), so it takes no transform.
        from src.simulation import tfn_no_fitness_simulation as tnf
        self.rec["TFN-no-fitness"] = self._tfn(tfr, tfr.TFNConfig.tfn(), transform=tnf._zero_fitness_features)
        self.rec["TFN-no-constraint"] = self._tfn(tfr, tfr.TFNConfig.tfn())

    def _tfn(self, tfr, config, transform=None):
        """A stubbed TFNRecommender whose fitted tables are built as TFNRecommender.train builds them:
        graph_encoder.fit(profiles, pool=graph_pool) and profile_features_by_runner(profiles, graph_pool),
        with this harness's profiles as production's all_profiles and its corpus as the graph pool. transform,
        if given, is applied to both, as the arm's production _train applies it.
        With a scorer the pool is the corpus without the held-out runners (pool_without), as
        TFNRecommender.train fits it.
        The gate is the study's, as every study driver builds it
        (tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT): no device block reaches it and its three load-ratio rules
        are dormant. load_ratio_rules() below gives a test the product's gate for a control."""
        profiles = self.profiles if transform is None else [transform(p) for p in self.profiles]
        corpus = self.corpus if transform is None else [transform(p) for p in self.corpus]
        t = tfr.TFNRecommender(config=config, random_seed=42, load_ratio_rules_act=tfr.STUDY_LOAD_RATIO_RULES_ACT)
        if config.use_scorer:
            corpus = tfr.pool_without(profiles, corpus, self.held_out)
        if config.use_graph:
            stub_graph(t.graph_encoder, profiles, corpus, self.corpus_logs)
        if config.use_scorer:
            t._profile_features = tfr.profile_features_by_runner(profiles, corpus)

            def score(rc, pfeat, *a, **k):
                CAP.rec("L2", "plan_feat (scorer input)", np.asarray(pfeat))
                return _hs1(np.asarray(rc).tobytes() + np.asarray(pfeat).tobytes())
            if config.use_uncertainty:
                t.uq_wrapper = types.SimpleNamespace(predict_with_uncertainty=lambda rc, pf, *a, **k:
                                                     types.SimpleNamespace(mean_score=score(rc, pf)))
            else:
                t.scorer = types.SimpleNamespace(score=score)
        if config.use_safety:
            t.contraindication_engine, t.anomaly_detector = tfr.build_safety_gate(t.load_ratio_rules_act)
            ev = t.contraindication_engine.evaluate

            def evaluate(checkin, *a, **k):
                CAP.rec("L2", "gate: contraindication check-in", checkin)
                r = ev(checkin, *a, **k)
                CAP.rec("L2", "gate: contraindication cleared", bool(r.cleared))
                return r
            t.contraindication_engine.evaluate = evaluate
            dt = t.anomaly_detector.detect

            def detect(*a, **k):
                CAP.rec("L2", "gate: anomaly-detector arguments", [list(a), k])
                r = dt(*a, **k)
                CAP.rec("L2", "gate: anomaly-detector result",
                        [r.severity, r.anomaly_type, r.recommended_action, bool(r.requires_rest),
                         sorted((str(k2), v) for k2, v in r.features.items())])
                return r
            t.anomaly_detector.detect = detect
        cs = t.banister_encoder.compute_state

        def compute_state(h, *a, **k):
            s = cs(h, *a, **k)
            CAP.rec("L2", "Banister state (fit,fat,ready)", [s.fitness, s.fatigue, s.readiness])
            return s
        t.banister_encoder.compute_state = compute_state
        if config.use_scorer:
            brc = t._build_runner_context

            def build_rc(p, h, *a, **k):   # the context takes no wearable; pass through
                v = brc(p, h, *a, **k)
                CAP.rec("L2", "runner_context (scorer input)", np.asarray(v))
                return v
            t._build_runner_context = build_rc
        t._trained = True
        return t

    # ------------------------------------------------------------ one week
    def run(self, config: str, profiles, H, physiology=None, week: int = READ_WEEK,
            sim_H=None) -> Dict[str, dict]:
        """
        Run `config`'s own _run_week for `week` with history H preloaded; return {rid: {L1, L2}}.

        The plan-makers' state, the
        history and the recommender's carry (the last observed non-rest entry),
        is read from the view of H (observed), as every driver now keeps it. The
        simulator's own state, the physiology, the constraint layer's carry and
        last week's volume and prescription, is read from sim_H (H by default),
        so a test can hold it at one log while H varies.
        """
        import importlib
        from src.constraints.constraint_layer import ConstraintLayer
        from src.data_gen.log_store import LogStore
        from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
        from src.simulation import tfn_simulation as tfsim
        from src.simulation.replicate_matrix import MODULES, TFN_LABELS, TFN_REPLICATES

        assert not os.environ.get("TALARIA_ACTION_AUDIT"), "the action audit would write files"
        CAP.rid = None
        CAP.data.clear()
        tmp = tempfile.mkdtemp(prefix="leak_harness_")
        try:
            store = LogStore(log_dir=tmp)
            S = H if sim_H is None else sim_H   # the simulator's own record
            phys = physiology if physiology is not None else replay_physiology(profiles, S, week=week)
            # the plan-makers' history is the view.
            hist = {p.runner_id: observed(history(H, p.runner_id, week)) for p in profiles}
            sim_hist = {p.runner_id: history(S, p.runner_id, week) for p in profiles}
            act = {r: [e for e in h if e.prescribed_activity_type != "rest"] for r, h in sim_hist.items()}
            seen = {r: [e for e in h if e.prescribed_activity_type != "rest"] for r, h in hist.items()}
            prev = {r: [e for e in h if e.week_number == week - 1] for r, h in sim_hist.items()}
            state = dict(
                _physiology=phys,
                # the constraint layer's carry, as built: the last non-rest entry of the full record
                _prev_adherence={r: (float(a[-1].adherence_score) if a else 1.0) for r, a in act.items()},
                # the recommender's carry, the last observed non-rest entry.
                _rec_adherence={r: (float(a[-1].adherence_score) if a else 1.0) for r, a in seen.items()},
                _last_distance={r: (float(a[-1].actual_distance_mi) if a else 0.0) for r, a in seen.items()},
                _prev_actual={r: float(sum(e.actual_distance_mi for e in prev[r])) for r in hist},
                _prev_prescribed={r: (float(prev[r][-1].prescribed_weekly_volume_mi) if prev[r]
                                      else next(p.weekly_mileage_baseline_mi for p in profiles
                                                if p.runner_id == r)) for r in hist},
                _injury_flags={r: False for r in hist},
                _log_history={r: list(h) for r, h in hist.items()},
            )
            phase = MARATHON_PHASE_SCHEDULE[week]
            ctx = contextlib.ExitStack()
            with ctx:
                ctx.enter_context(quiet())
                # every record and check-in the run builds carries
                # CALENDAR_DATE, not the day the process runs, so two runs compared across a local midnight
                # or between sessions differ only in what their inputs change.
                ctx.enter_context(fixed_calendar())
                if config in TFN_LABELS or config in TFN_REPLICATES:
                    sim = _obj(tfsim.TFNConfigSimulation, constraint=ConstraintLayer(), store=store,
                               recommender=_Proxy(self.rec[config]), label=config,
                               config=self.rec[config].config, **state)
                    ctx.enter_context(store.buffered())
                    sim._run_week(profiles, week, phase)
                    return self._out()
                mod = importlib.import_module(f"src.simulation.{MODULES[config][0]}")
                cls = getattr(mod, MODULES[config][1])
                if config in ("TFN-no-fitness", "TFN-no-constraint"):
                    attrs = dict(_store=store, _recommender=_Proxy(self.rec[config]), **state)
                    attrs["_constraint"] = (mod.NoConstraintLayer() if config == "TFN-no-constraint"
                                            else ConstraintLayer())
                    sim = _obj(cls, **attrs)
                    ctx.enter_context(store.buffered())
                    if config == "TFN-no-fitness":
                        sim._run_week(profiles, [mod._zero_fitness_features(p) for p in profiles], week, phase)
                    else:
                        sim._run_week(profiles, week, phase)
                    return self._out()
                attrs = dict(constraint=ConstraintLayer(), store=store, **state)
                if config in ("logreg", "xgb", "sasrec", "transformer", "xgb-fixed", "logreg-interaction",
                              "logreg-interaction-shared"):   # the side variant
                    attrs["recommender"] = _Proxy(self.rec[config])
                # type_blind-ll as type_blind, under its own arm's record.
                elif config in ("type_blind", "type_blind-ll"):   # a schedule (the start one), read with the pool only
                    from src.simulation.type_blind_simulation import ScheduleRecord
                    attrs["schedule_record"] = ScheduleRecord.start("C300-turnover", arm=config)
                elif config in ("ceiling-open", "ceiling-closed"):
                    # a rung schedule, each runner's picks under the start type_blind
                    # schedule (rung 2's start); the closed rung's rollouts are stubbed below
                    from src.simulation import reference_rungs as RR
                    from src.simulation import type_blind as TB
                    attrs.update(_schedule=RR.RungSchedule.of("C300-turnover", {
                        p.runner_id: RR.start_picks(p, TB.Schedule.start()) for p in profiles}),
                        _picks={}, label=config, RUNG=config)
                    if config == "ceiling-closed":
                        attrs.update(draws=RR.CLOSED_LOOP_SEEDS, _rollout=None, decisions={}, rollouts=0,
                                     rollout_runner_weeks=0)
                elif config == "two_tower":
                    attrs.update(normalization=self.tt_norm, _runner_forward="R", _plan_forward="P",
                                 _runner_embs={}, _plan_embs={})
                sim = _obj(cls, **attrs)
                if config == "two_tower":
                    tf, real = self.tf, cls._select_plan

                    def emb(forward, cache, tensors):
                        for i, t in enumerate(tensors):
                            CAP.rec("L2", f"{'runner' if forward == 'R' else 'plan'} tower[{i}]", t.numpy())
                        b = b"".join(t.numpy().tobytes() for t in tensors)
                        return tf.constant(np.full((1, 4), _hs1(b), dtype=np.float32))

                    def sel(profile, candidates, log_history):   # the history, for the parity set
                        CAP.rid = profile.runner_id
                        CAP.rec("L1", "_select_plan args", [profile, candidates, log_history])
                        return real(sim, profile, candidates, log_history)
                    sim._select_plan = sel
                    ctx.enter_context(patched(self.ttsim, "_embedding", emb))
                elif config in ("heuristic", "oracle", "type_blind", "type_blind-ll", "ceiling-open", "ceiling-closed"):
                    # type_blind and the open rung as the heuristic (the pool; the open rung's
                    # schedule is fixed); the closed rung's rollouts stubbed to record the true state they fork
                    real_sel, real_play = cls._select_plan, cls._play_week
                    if config == "ceiling-closed":
                        from src.simulation import reference_rungs_simulation as rrs

                        def rollouts(drv, p, wk, base, types_, draws, roll):
                            CAP.rec("L2", CLOSED_ROLLOUT_STATE,
                                    [digest(drv._physiology.of(p).state(wk, 1)),
                                     [getattr(drv, n)[p.runner_id] for n in rrs.HARNESS_FIELDS], list(types_)])
                            return {t: 0.0 for t in types_}
                        ctx.enter_context(patched(rrs, "rollout_table", rollouts))

                    def sel(p, wk, ph, candidates, pool, wearable):
                        CAP.rid = p.runner_id
                        CAP.rec("L1", "_select_plan args", [p, wk, ph, candidates, pool, wearable])
                        if config in ("heuristic", "type_blind", "type_blind-ll", "ceiling-open"):
                            CAP.rec("L2", f"{config}: pool it reads", pool)
                        return real_sel(sim, p, wk, ph, candidates, pool, wearable)

                    def play(p, wk, ph, candidates, selected, wearable):
                        out = real_play(sim, p, wk, ph, candidates, selected, wearable)
                        if CAP.rid == p.runner_id and config == "oracle":
                            CAP.rec("L2", "oracle: played-week outcomes (reads true state)",
                                    [[d.adherence_score, d.adherence_status] for d in out])
                        return out
                    sim._select_plan, sim._play_week = sel, play
                ctx.enter_context(store.buffered())
                sim._run_week(profiles, week, phase)
                return self._out()
        finally:
            CAP.rid = None
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _out():
        return {rid: {"L1": list(v["L1"]), "L2": list(v["L2"]), "P": list(v["P"])}
                for rid, v in CAP.data.items()}


RAW_DETECTOR_ARGS = "gate: anomaly-detector arguments"
# What rung 3's rollout forks at a week start (reference_rungs_simulation.capture): the
# runner's true state and its harness fields. The closed rung reads true state by design (its docstring), as the
# oracle does.
CLOSED_ROLLOUT_STATE = "ceiling-closed: the true state its rollouts fork (reads true state)"


@contextlib.contextmanager
def load_ratio_rules(rec, act: bool):
    """A built TFN stub (Harness.rec[label]) with its gate's load-ratio rules acting (act=True: the product's
    gate) or dormant (False: the study's, as built) for the duration, then restored. The device view, the engine
    and the detector are switched together. The capture wrappers call the same engine and
    detector, so they record the switched gate."""
    parts = (rec, rec.contraindication_engine, rec.anomaly_detector)
    old = [p.__dict__["load_ratio_rules_act"] for p in parts]
    for p in parts:
        p.load_ratio_rules_act = act
    try:
        yield rec
    finally:
        for p, v in zip(parts, old):
            p.load_ratio_rules_act = v


def moved_l2(a, b, drop=()):
    """(n runners whose L2 differs, {record: n}), ignoring the records named in drop."""
    keep = lambda run: {r: [x for x in run[r]["L2"] if x[0] not in drop] for r in run}
    return compare(keep(a), keep(b))


# ---------------------------------------------------------------- perturbations (same as tools/measure_2N.py)
@contextlib.contextmanager
def wearable_trimp(mult):
    """WearableSimulator.generate with training_load.trimp_estimate scaled; every other field unchanged."""
    from src.data_gen.wearable_data import WearableSimulator
    old = WearableSimulator.__dict__["generate"]
    orig = old.__get__(None, WearableSimulator)

    def gen(cls, *a, **k):
        w = orig(*a, **k)
        if w.training_load is not None and w.training_load.trimp_estimate is not None:
            w = dataclasses.replace(w, training_load=dataclasses.replace(
                w.training_load, trimp_estimate=round(w.training_load.trimp_estimate * mult, 4)))
        return w
    WearableSimulator.generate = classmethod(gen)
    try:
        yield
    finally:
        WearableSimulator.generate = old
    assert WearableSimulator.__dict__["generate"] is old


@contextlib.contextmanager
def wearable_gate_view():
    """WearableSimulator.generate reduced to TFN's safety-gate view (tfn_recommender.gate_device_record: the
    cumulative_load block only). The reduction is the function as it stands on ENTRY, so a planted
    gate_device_record entered later does not weaken the perturbation itself."""
    from src.data_gen.wearable_data import WearableSimulator
    from src.models.tfn.tfn_recommender import gate_device_record as reduce
    old = WearableSimulator.__dict__["generate"]
    orig = old.__get__(None, WearableSimulator)

    def gen(cls, *a, **k):
        return reduce(orig(*a, **k))
    WearableSimulator.generate = classmethod(gen)
    try:
        yield
    finally:
        WearableSimulator.generate = old
    assert WearableSimulator.__dict__["generate"] is old


# ---------------------------------------------------------------- device-record VALUE perturbations
DEVICE_BLOCKS = ("recovery", "sleep", "training_load", "cumulative_load")


def scale_device_values(w, k, blocks=DEVICE_BLOCKS, acwr=False):
    """The record with every float field of `blocks` multiplied by k; cumulative_load.acwr only if acwr=True.
    Ints, strings, bools and None unchanged. Values perturbed, not removed: a reader that tolerates None
    passes a removal test (the gate view) and fails this one."""
    if w is None:
        return None
    out = {}
    for b in blocks:
        blk = getattr(w, b)
        if blk is None:
            continue
        ch = {f.name: getattr(blk, f.name) * k for f in dataclasses.fields(blk)
              if isinstance(getattr(blk, f.name), float) and not isinstance(getattr(blk, f.name), bool)
              and (acwr or not (b == "cumulative_load" and f.name == "acwr"))}
        out[b] = dataclasses.replace(blk, **ch)
    return dataclasses.replace(w, **out)


def scale_acwr_only(w, k):
    """The record with cumulative_load.acwr x k and nothing else changed."""
    if w is None or w.cumulative_load is None or w.cumulative_load.acwr is None:
        return w
    return dataclasses.replace(w, cumulative_load=dataclasses.replace(
        w.cumulative_load, acwr=w.cumulative_load.acwr * k))


@contextlib.contextmanager
def wearable_mapped(fn):
    """WearableSimulator.generate with fn applied to every record it returns; restored on exit."""
    from src.data_gen.wearable_data import WearableSimulator
    old = WearableSimulator.__dict__["generate"]
    orig = old.__get__(None, WearableSimulator)

    def gen(cls, *a, **k):
        return fn(orig(*a, **k))
    WearableSimulator.generate = classmethod(gen)
    try:
        yield
    finally:
        WearableSimulator.generate = old
    assert WearableSimulator.__dict__["generate"] is old


@contextlib.contextmanager
def moved_clock(days: int):
    """The calendar date both wall-clock reads that reach a capture see, moved by `days` (a
    local midnight, or another session): the name `date` in wearable_data (WearableSimulator.generate's
    `record_date or date.today()`) and the name `date` in the datetime module (build_simulation_checkin's
    `from datetime import date as _date` at the call). Every value returned is a real datetime.date."""
    from src.data_gen import wearable_data as wd
    real = datetime.date

    class Moved(real):
        @classmethod
        def today(cls):
            return real.fromordinal(real.today().toordinal() + days)

    assert wd.date is real, "wearable_data's date is already replaced"
    wd.date, datetime.date = Moved, Moved
    try:
        yield
    finally:
        wd.date, datetime.date = real, real


def calendar_seen(profile):
    """(record_date, (checkin_date at each module name that builds a check-in)) that a caller
    passing no date is given now."""
    from src.data_gen.wearable_data import WearableSimulator
    from src.models.tfn import contraindication_engine as ce
    from src.models.tfn import tfn_recommender as tr
    from src.simulation import tfn_no_physio_simulation as tnp
    w = WearableSimulator.generate(profile, week_number=READ_WEEK, day_number=1)
    return (w.record_date, tuple(m.build_simulation_checkin(profile, READ_WEEK, 1, wearable=w).checkin_date
                                 for m in (ce, tr, tnp)))


@contextlib.contextmanager
def selections():
    """Every weekly selection the simulations record, {runner_id: digest of `selected`}, captured at
    ActionAudit.record_selection (every live simulation calls it once per runner-week, before the day loop,
    so the week's own adherence cannot reach it). The real method still runs; with the audit off it writes
    nothing."""
    from src.simulation.action_audit import ActionAudit
    old = ActionAudit.__dict__["record_selection"]
    got = {}

    def rec(self, runner_id, week, pool, selected):
        got[runner_id] = digest(selected)
        return old(self, runner_id, week, pool, selected)
    ActionAudit.record_selection = rec
    try:
        yield got
    finally:
        ActionAudit.record_selection = old
    assert ActionAudit.__dict__["record_selection"] is old


def swap_types(profiles):
    """Each profile's profile_type rotated to the next in the vocabulary; nothing else changed."""
    from src.models.logreg import logreg_recommender as lr
    t = list(lr.PROFILE_TYPE_VOCAB)
    return [dataclasses.replace(p, profile_type=t[(t.index(p.profile_type) + 1) % len(t)]) for p in profiles]


def bump_baseline(profiles, mi=5.0):
    return [dataclasses.replace(p, weekly_mileage_baseline_mi=p.weekly_mileage_baseline_mi + mi) for p in profiles]


def bump_newest_duration(H, week=READ_WEEK):
    """The newest non-rest entry before `week`: actual_duration_min x1.5 (0 -> 30)."""
    out = {}
    for rid, es in H.items():
        es = list(es)
        i = max(j for j, e in enumerate(es) if e.week_number < week and e.prescribed_activity_type != "rest")
        e = es[i]
        es[i] = dataclasses.replace(e, actual_duration_min=e.actual_duration_min * 1.5 if e.actual_duration_min > 0 else 30.0)
        out[rid] = es
    return out


def diff_runs(a, b):
    """{level: (n runners differing, {record: n})} between two runs of one config."""
    assert a.keys() == b.keys(), "the two runs captured different runners"
    return {lv: compare({r: a[r][lv] for r in a}, {r: b[r][lv] for r in b}) for lv in ("L1", "L2")}
