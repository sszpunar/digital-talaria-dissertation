"""
A learned plan-maker's training rows read the plan proposed to
the constraint layer, which is what it scores at selection, not the corrected
plan the runner executed.

Its tests:

  1  per learned pipeline, each training row's plan vector is the vector of the
     proposal for that runner-day: test_training_rows_read_the_proposal, and,
     on the selection side, test_the_week_loop_logs_the_proposal_it_validated
  2  the control: a day the 10% rule corrects is forced (FORCED_WEEK's
     catalog volume tripled after a lower executed week), and on it the
     training vector differs from the corrected plan's
  3  history positions read the executed fields:
     test_history_positions_read_the_executed_fields
  4  the fixed members stay history-free: test_the_fixed_members_rows_read_no_history,
     beside the selection-side tests in test_xgb_fixed.py and test_logreg_interaction.py
  5  the projection that drops proposed_* is the pre-fix log:
     test_the_fix_leaves_every_executed_field_unchanged
  6  a log without proposals cannot train an arm:
     test_a_log_written_before_the_fix_cannot_train_an_arm
  7  mutants: test_a_builder_pointed_back_at_the_corrected_fields_fails

The test cohort is 6 generated profiles, indices 1,100,000 to 1,100,005; no
file is read. Every generator and week loop runs in a temporary directory.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import types
import zlib

import numpy as np
import pytest

from src.constraints import constraint_layer as cl
from src.data_gen import parity_features as pf
from src.data_gen.parity_features import MISSED_STATUSES
from src.data_gen import performance_log as plog
from src.data_gen import profile_generator as pg
from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PROPOSAL_SUFFIXES, PROPOSED_FIELDS
from src.data_gen.plan_catalog import build_plan_catalog   # the week-loop test
from src.data_gen.training_load import is_running
from src.simulation import run_world
from src.simulation.runner_physiology import PhysiologyCohort
from src.simulation.seeding import replicate_seed

COHORT = range(1_100_000, 1_100_006)
FORCED_WEEK = 2          # its catalog volume is tripled, so the 10% rule corrects it (the control, test 2)
LOOP_WEEKS = range(1, 4)

GENERATORS = {
    "logreg":             ("logreg_simulation", "LogRegSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "xgb":                ("xgb_simulation", "XGBSimulation"),
    "xgb-fixed":          ("xgb_fixed_simulation", "XGBFixedSimulation"),
    "sasrec":             ("sasrec_simulation", "SASRecSimulation"),
    "transformer":        ("transformer_simulation", "TransformerSimulation"),
    "two_tower":          (None, None),   # two_tower_pretrain._generate_training_logs
    "TFN":                ("tfn_simulation", "TFNSimulation"),
    "TFN-no-physio":      ("tfn_no_physio_simulation", "TFNNoPhysioSimulation"),
    "TFN-no-fitness":     ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation"),
    "TFN-no-constraint":  ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
}

DRIVERS = {
    "logreg":             ("logreg_simulation", "LogRegSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "xgb":                ("xgb_simulation", "XGBSimulation"),
    "xgb-fixed":          ("xgb_fixed_simulation", "XGBFixedSimulation"),
    "sasrec":             ("sasrec_simulation", "SASRecSimulation"),
    "transformer":        ("transformer_simulation", "TransformerSimulation"),
    "two_tower":          ("two_tower_simulation", "TwoTowerSimulation"),
    "TFN":                ("tfn_simulation", "TFNConfigSimulation"),
    "TFN-no-physio":      ("tfn_no_physio_simulation", "TFNNoPhysioSimulation"),
    "TFN-no-fitness":     ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation"),
    "TFN-no-constraint":  ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    "heuristic":          ("oracle_simulation", "HeuristicSimulation"),
    "oracle":             ("oracle_simulation", "OracleSimulation"),
}
OWN_SELECTION = {"heuristic", "oracle"}   # the references keep their own selection


def _mod(name: str):
    return importlib.import_module(name if name.startswith("src.") else f"src.simulation.{name}")


def _made(cls, **attrs):
    obj = object.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


@pytest.fixture(scope="module")
def cohort():
    return [pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                 rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD) for i in COHORT]


def _key(x) -> tuple:
    return (x.runner_id, x.week_number, x.day_number)


def _record_validations(mp, seen: dict) -> None:
    """Every ProposedPlan a layer validates, by runner-day: the last one is the day's (the oracle plays forward first)."""
    layers = {cl.ConstraintLayer}
    for name in ("tfn_no_constraint_simulation",):
        layers.add(_mod(name).NoConstraintLayer)
    for layer in layers:
        if "validate" not in vars(layer):
            continue
        original = vars(layer)["validate"]

        def validate(self, plan, *a, _original=original, **k):
            report = _original(self, plan, *a, **k)
            seen[_key(plan)] = (plog.proposal_fields(plan), report)
            return report
        mp.setattr(layer, "validate", validate)


def _force_a_correction(mp, module) -> None:
    """Test 2: FORCED_WEEK's catalog volume is tripled, after a week executed below its own catalog's."""
    original = module.build_plan_catalog

    def build(week, phase, profile, *a, **k):
        pool = original(week, phase, profile, *a, **k)
        if week == FORCED_WEEK:
            for c in pool:
                c["prescribed_weekly_volume_mi"] = round(3.0 * c["prescribed_weekly_volume_mi"], 2)
        return pool
    mp.setattr(module, "build_plan_catalog", build)


def _generate(name: str, profiles, base: str, forced: bool, prefix_fields=None) -> tuple:
    """A pipeline's training-log generator, run in base. Returns (log_dir, logs, the validated proposals)."""
    seen: dict = {}
    os.makedirs(base, exist_ok=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(base)
        _record_validations(mp, seen)
        mod_name, cls_name = GENERATORS[name]
        module = _mod("src.training.two_tower_pretrain" if mod_name is None else mod_name)
        if forced:
            _force_a_correction(mp, module)
        if prefix_fields is not None:   # test 5: the generator writing no proposal fields
            mp.setattr(module, "proposal_fields", prefix_fields)
        if mod_name is None:
            module._generate_training_logs(profiles, run_world.DEFAULT)
            where = module.TRAINING_DIR
        else:
            layer = cl.ConstraintLayer()
            gen = _made(getattr(module, cls_name), constraint=layer, _constraint=layer, seed=42, _seed=42,
                        world=run_world.DEFAULT)
            gen._generate_training_logs(profiles)
            where = getattr(module, "TRAINING_DIR", None) or getattr(module, "TRAINING_LOG_DIR")
        log_dir = os.path.abspath(where)
        logs = LogStore(log_dir=log_dir).load_all_runners()
    return log_dir, logs, seen


@pytest.fixture(scope="module")
def generated(cohort, tmp_path_factory):
    cache: dict = {}

    def get(name: str, forced: bool = True):
        if (name, forced) not in cache:
            base = str(tmp_path_factory.mktemp(f"gen_{name}_{forced}"))
            cache[(name, forced)] = (base, *_generate(name, cohort, base, forced))
        return cache[(name, forced)]
    return get


def _projection(logs: dict) -> list:
    return sorted((rid, [sorted((k, v) for k, v in vars(e).items() if k != "log_id" and k not in PROPOSED_FIELDS)
                         for e in es]) for rid, es in logs.items())


# ---------------------------------------------------------------------------
# every logging site records the proposal it handed the constraint layer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("forced", [False, True])
@pytest.mark.parametrize("name", list(GENERATORS))
def test_the_generator_logs_the_proposal_it_validated(name, forced, generated):
    _, _, logs, seen = generated(name, forced)
    entries = [e for es in logs.values() for e in es]
    assert len(entries) == len(seen) == len(COHORT) * 20 * 7
    for e in entries:
        assert {f: getattr(e, f) for f in PROPOSED_FIELDS} == seen[_key(e)][0], (name, _key(e))
    if forced:
        # The control reaches the log: every runner's forced week is a proposal the layer cut back. The cap that
        # acts is 1.1 x the previous week's executed volume (constraint_layer.py, step 1's partial-week branch, or
        # step 2's 10% rule when that week was complete), so the corrected volume is below the proposal.
        forced_week = [e for e in entries if e.week_number == FORCED_WEEK]
        assert {e.runner_id for e in forced_week if e.proposed_weekly_volume_mi > e.prescribed_weekly_volume_mi} \
            == set(logs), name


@pytest.mark.parametrize("name", list(DRIVERS))
def test_the_week_loop_logs_the_proposal_it_validated(name, cohort, tmp_path, monkeypatch):
    """The selection side of test 1, with selection stubbed: each logged proposal is what the loop
    validated, and on an active day it is the pick's activity and RPE target."""
    from src.constraints.constraint_layer import ConstraintLayer
    monkeypatch.chdir(tmp_path)
    seen: dict = {}
    _record_validations(monkeypatch, seen)
    picks: dict = {}

    def stub_select(*args, **kwargs):
        profile = kwargs.get("profile", args[0] if args else None)
        pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
        pick = pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]
        picks[(profile.runner_id, pool[0]["week_number"])] = dict(pick)
        return pick

    mod_name, cls_name = DRIVERS[name]
    module = _mod(mod_name)
    layer = module.NoConstraintLayer() if name == "TFN-no-constraint" else ConstraintLayer()
    runners = cohort[:4]
    store = LogStore(log_dir=os.path.join("loop_logs", name))
    rec = type("Stub", (), {"select_plan": staticmethod(stub_select), "config": None})()
    sim = _made(getattr(module, cls_name), constraint=layer, _constraint=layer, store=store, _store=store,
                recommender=rec, _recommender=rec, label=name, config=None, world=run_world.DEFAULT,
                _physiology=PhysiologyCohort(world=run_world.DEFAULT),
                _prev_actual={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                _prev_prescribed={p.runner_id: p.weekly_mileage_baseline_mi for p in runners},
                _prev_adherence={p.runner_id: 1.0 for p in runners},
                _last_distance={p.runner_id: 0.0 for p in runners},
                _rec_adherence={p.runner_id: 1.0 for p in runners},   # the recommender's carry
                _injury_flags={p.runner_id: False for p in runners},
                _log_history={p.runner_id: [] for p in runners})
    if name == "two_tower":
        sim._select_plan = stub_select
    with replicate_seed(42), store.buffered():
        for week in LOOP_WEEKS:
            if name == "TFN-no-fitness":
                sim._run_week(runners, [module._zero_fitness_features(p) for p in runners], week,
                              MARATHON_PHASE_SCHEDULE[week])
            else:
                sim._run_week(runners, week, MARATHON_PHASE_SCHEDULE[week])
    entries = [e for es in store.load_all_runners().values() for e in es]
    assert len(entries) == len(runners) * len(LOOP_WEEKS) * 7
    # The pick lands on a non-rest day of its own class (running / non-running) only, so the pick is asserted on
    # those days; tests/test_class_preserving_stamp.py T1 and T2 assert the other-class days keep their session.
    template = {(p.runner_id, w): build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                for p in runners for w in LOOP_WEEKS}
    for e in entries:
        assert {f: getattr(e, f) for f in PROPOSED_FIELDS} == seen[_key(e)][0], (name, _key(e))
        if name not in OWN_SELECTION and e.proposed_activity_type != "rest":
            pick = picks[(e.runner_id, e.week_number)]
            own = template[(e.runner_id, e.week_number)][e.day_number - 1]["prescribed_activity_type"]
            if is_running(own) != is_running(pick["prescribed_activity_type"]):
                continue
            assert e.proposed_activity_type == pick["prescribed_activity_type"]
            assert e.proposed_rpe_target == pick["prescribed_rpe_target"]
    if name not in OWN_SELECTION:
        assert picks


# ---------------------------------------------------------------------------
# tests 1, 2, 6, 7: each learned pipeline's training rows
# ---------------------------------------------------------------------------

class _Built(Exception):
    """Raised where a TFN pipeline would start fitting, once its training rows exist."""


def _hook(mp, module, attr: str, index: int = 0) -> list:
    """Record the plan dict (positional argument `index`) each call of module.attr receives, and its output."""
    original = getattr(module, attr)
    calls: list = []

    def hooked(*a, **k):
        out = original(*a, **k)
        calls.append((dict(a[index]), out))
        return out
    mp.setattr(module, attr, hooked)
    return calls


def _noop(*a, **k):
    return None


def _rows_xgb(profiles, log_dir, mp):
    from src.models.xgb import xgb_recommender as xr
    calls = _hook(mp, xr, "_plan_features")
    xr.build_training_data(profiles, log_dir)
    return calls, xr._plan_features


def _rows_xgb_fixed(profiles, log_dir, mp):
    from src.models.xgb import xgb_fixed_recommender as xf
    from src.models.xgb import xgb_recommender as xr
    calls = _hook(mp, xr, "_plan_features")
    xf.training_rows(profiles, log_dir)
    return calls, xr._plan_features


def _rows_logreg(profiles, log_dir, mp, interaction=False):
    from src.data_gen import near_zero_variance as nzv
    from src.models.logreg import logreg_interaction_recommender as li
    from src.models.logreg import logreg_recommender as lr
    mp.setattr(nzv, "assert_rule_does_not_fire", _noop)   # the near-zero-variance check is not what this test reads; 6 runners
    calls = _hook(mp, lr, "_plan_features")
    (li if interaction else lr).build_training_data(profiles, log_dir)
    return calls, lr._plan_features


def _rows_sequence(module_name, profiles, log_dir, mp):
    module = importlib.import_module(module_name)
    mp.setattr(module, "normalize_sequence", lambda s, m, st: s)
    mp.setattr(module, "normalize_token", lambda t, st: t)
    calls = _hook(mp, module, "encode_candidate", index=1)
    module.build_training_data(profiles, log_dir, {})
    return calls, None


def _rows_two_tower(profiles, log_dir, mp):
    from src.data_gen import near_zero_variance as nzv
    from src.models import input_range as ir
    from src.models.two_tower.plan_tower import ACTIVITY_TYPE_VOCAB
    from src.training import two_tower_pretrain as ttp
    mp.setattr(nzv, "assert_rule_does_not_fire", _noop)
    mp.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(log_dir)))))
    stats: dict = {}
    _, _, p_cont, p_act, _, _, _ = ttp._build_numpy_dataset(profiles, stats=stats, held_out=())
    raw = p_cont * (stats["plan_std"] + 1e-8) + stats["plan_mean"]   # every row is a fit row, so the clip is the identity
    calls = [({"prescribed_rpe_target": r[0], "prescribed_weekly_volume_mi": r[1], "week_number": r[2],
               "prescribed_activity_type": ACTIVITY_TYPE_VOCAB[a]}, None) for r, a in zip(raw, p_act)]
    return calls, None


def _rows_tfn(profiles, log_dir, mp):
    from src.models.tfn import tfn_recommender as tr
    from src.models.tfn.tfn_recommender import TFNConfig
    rec = tr.TFNRecommender(config=TFNConfig.tfn(), random_seed=42)
    calls = _hook(mp, tr, "_plan_features")
    mp.setattr(rec, "_build_runner_context", lambda *a, **k: np.zeros(3, dtype=np.float32))
    if getattr(rec, "graph_encoder", None) is not None:
        mp.setattr(rec.graph_encoder, "fit", _noop)
        mp.setattr(rec.graph_encoder, "fit_responses", _noop)   # the graph is not this test's

    def stop(*a, **k):
        raise _Built
    mp.setattr(rec.scorer, "train", stop)
    with pytest.raises(_Built):
        rec.train(profiles, log_dir=log_dir, graph_pool=list(profiles))   # required with the graph
    return calls, tr._plan_features


def _rows_tfn_no_physio(profiles, log_dir, mp):
    npm = _mod("tfn_no_physio_simulation")
    rec = npm.TFNNoPhysioRecommender()
    calls = _hook(mp, npm, "_plan_features")
    mp.setattr(rec, "_build_runner_context", lambda *a, **k: np.zeros(3, dtype=np.float32))
    for attr in ("graph_encoder", "_graph_encoder"):
        if getattr(rec, attr, None) is not None:
            mp.setattr(getattr(rec, attr), "fit", _noop)
            mp.setattr(getattr(rec, attr), "fit_responses", _noop)

    def stop(*a, **k):
        raise _Built
    mp.setattr(rec._scorer, "train", stop)
    with pytest.raises(_Built):
        rec.train(profiles, log_dir=log_dir, graph_pool=list(profiles))   # required with the graph
    return calls, npm._plan_features


# pipeline: (the generator whose logs it trains on, its rows, the module whose proposed_plan its builder calls)
PIPELINES = {
    "xgb":                ("xgb", _rows_xgb, "src.models.xgb.xgb_recommender"),
    "xgb-fixed":          ("xgb-fixed", _rows_xgb_fixed, "src.models.xgb.xgb_fixed_recommender"),
    "logreg":             ("logreg", _rows_logreg, "src.models.logreg.logreg_recommender"),
    "logreg-interaction": ("logreg-interaction", lambda p, d, mp: _rows_logreg(p, d, mp, True),
                           "src.models.logreg.logreg_interaction_recommender"),
    "sasrec":             ("sasrec", lambda p, d, mp: _rows_sequence("src.models.sasrec.sasrec_recommender", p, d, mp),
                           "src.models.sasrec.sasrec_recommender"),
    "transformer":        ("transformer",
                           lambda p, d, mp: _rows_sequence("src.models.transformer.transformer_recommender", p, d, mp),
                           "src.models.transformer.transformer_recommender"),
    "two_tower":          ("two_tower", _rows_two_tower, "src.training.two_tower_pretrain"),
    "TFN":                ("TFN", _rows_tfn, "src.models.tfn.tfn_recommender"),
    "TFN-no-fitness":     ("TFN-no-fitness", _rows_tfn, "src.models.tfn.tfn_recommender"),
    "TFN-no-constraint":  ("TFN-no-constraint", _rows_tfn, "src.models.tfn.tfn_recommender"),
    "TFN-no-physio":      ("TFN-no-physio", _rows_tfn_no_physio, "src.simulation.tfn_no_physio_simulation"),
}
PLAN_KEYS = tuple(f"prescribed_{s}" for s in PROPOSAL_SUFFIXES)


def _check_rows(pipeline: str, generated, mp) -> int:
    """Tests 1 and 2. Returns the number of rows on which the proposal and the correction differ."""
    gen_name, rows, _ = PIPELINES[pipeline]
    _, log_dir, logs, seen = generated(gen_name, True)
    profiles = _cohort_of(logs)
    calls, f = rows(profiles, log_dir, mp)
    # The missed-session filter: missed entries are no training row.
    expected = [e for es in LogStore(log_dir=log_dir).load_all_runners().values() for e in es
                if e.prescribed_activity_type != "rest"   # the row filter reads the executed type
                and e.adherence_status not in MISSED_STATUSES]
    assert len(calls) == len(expected), (pipeline, len(calls), len(expected))
    differ = 0
    for (plan, vector), e in zip(calls, expected):
        proposal = {f"prescribed_{s}": seen[_key(e)][0][f"proposed_{s}"] for s in PROPOSAL_SUFFIXES}
        corrected = {k: getattr(e, k) for k in PLAN_KEYS}
        for k in plan:
            if k in PLAN_KEYS:
                assert plan[k] == pytest.approx(proposal[k], rel=1e-5, abs=1e-4), (pipeline, _key(e), k)
        if f is not None:   # the same function on the same dict
            base = {**plan, **proposal}
            assert np.array_equal(vector, f(base)), (pipeline, _key(e))
            if not np.array_equal(f(base), f({**plan, **corrected})):
                differ += 1
                assert not np.array_equal(vector, f({**plan, **corrected}))
        elif any(k in plan and plan[k] != pytest.approx(corrected[k], rel=1e-5, abs=1e-4) for k in PLAN_KEYS):
            differ += 1
    return differ


_PROFILES: list = []


def _cohort_of(logs: dict):
    """The test cohort's profiles, which every generated log set is made from."""
    if not _PROFILES:
        _PROFILES.extend(pg._generate_profile(index=i, age_division=pg.AGE_DIVISIONS[0], gender=pg.GENDERS[0],
                                              rng=pg._runner_rng(i), non_vo2_sd=pg.NON_VO2_PERFORMANCE_SD)
                         for i in COHORT)
    assert {p.runner_id for p in _PROFILES} >= set(logs)
    return list(_PROFILES)


@pytest.mark.parametrize("pipeline", list(PIPELINES))
def test_training_rows_read_the_proposal(pipeline, generated, monkeypatch):
    """Test 1, with test 2's control: the forced week gives at least one row whose proposal and correction differ."""
    assert _check_rows(pipeline, generated, monkeypatch) >= 1, pipeline


@pytest.mark.parametrize("pipeline", list(PIPELINES))
def test_a_builder_pointed_back_at_the_corrected_fields_fails(pipeline, generated, monkeypatch):
    """Test 7: the mutant reads entry.prescribed_* again, and test 1 fails on the forced correction."""
    module = importlib.import_module(PIPELINES[pipeline][2])
    monkeypatch.setattr(module, "proposed_plan", lambda e: {k: getattr(e, k) for k in PLAN_KEYS})
    with pytest.raises(AssertionError):
        _check_rows(pipeline, generated, monkeypatch)


@pytest.mark.parametrize("pipeline", list(PIPELINES))
def test_a_log_written_before_the_fix_cannot_train_an_arm(pipeline, generated, tmp_path, monkeypatch):
    """Test 6: proposed_* None, and the builder raises."""
    gen_name, rows, _ = PIPELINES[pipeline]
    base, log_dir, logs, _ = generated(gen_name, True)
    old_dir = os.path.join(str(tmp_path), os.path.relpath(log_dir, base))
    store = LogStore(log_dir=old_dir)
    with store.buffered():
        for es in logs.values():
            for e in es:
                store.append(dataclasses.replace(e, **{f: None for f in PROPOSED_FIELDS}, log_id=""))
    with pytest.raises(ValueError, match="it was written without them"):
        rows(_cohort_of(logs), old_dir, monkeypatch)


def test_proposed_plan_refuses_an_entry_without_a_proposal():
    e = plog.PerformanceLog(runner_id="r", week_number=1, day_number=1, training_phase="base")
    with pytest.raises(ValueError, match="it was written without them"):
        plog.proposed_plan(e)
    e = dataclasses.replace(e, proposed_activity_type="tempo", proposed_distance_mi=5.0, proposed_duration_min=40.0,
                            proposed_rpe_target=6, proposed_weekly_volume_mi=30.0)
    assert plog.proposed_plan(e) == {"prescribed_activity_type": "tempo", "prescribed_distance_mi": 5.0,
                                     "prescribed_duration_min": 40.0, "prescribed_rpe_target": 6,
                                     "prescribed_weekly_volume_mi": 30.0}


def test_the_proposal_survives_the_log_store(generated):
    _, log_dir, logs, _ = generated("xgb", True)
    again = LogStore(log_dir=log_dir).load_all_runners()
    assert all(getattr(a, f) == getattr(b, f) and getattr(a, f) is not None
               for rid in logs for a, b in zip(logs[rid], again[rid]) for f in PROPOSED_FIELDS)


# ---------------------------------------------------------------------------
# tests 3, 4, 5
# ---------------------------------------------------------------------------

def _perturbed(logs: dict) -> dict:
    """Every proposal changed, the executed record kept."""
    return {rid: [dataclasses.replace(e, proposed_activity_type="rest", proposed_distance_mi=99.0,
                                      proposed_duration_min=999.0, proposed_rpe_target=(e.prescribed_rpe_target % 10) + 1,
                                      proposed_weekly_volume_mi=999.0) for e in es] for rid, es in logs.items()}


def _write(logs: dict, log_dir: str) -> str:
    store = LogStore(log_dir=log_dir)
    with store.buffered():
        for es in logs.values():
            for e in es:
                store.append(dataclasses.replace(e, log_id=""))
    return log_dir


def test_history_positions_read_the_executed_fields(generated, tmp_path, monkeypatch):
    """Test 3: the parity set, the sequence encoders' history, the row filter and every non-plan column of a row
    read the executed fields: changing every proposal changes none of them."""
    from src.models.transformer.sequence_encoder import encode_history
    from src.models.xgb import xgb_recommender as xr
    _, log_dir, logs, _ = generated("xgb", True)
    other = _perturbed(logs)
    profiles = {p.runner_id: p for p in _cohort_of(logs)}
    for rid in logs:
        a, b = logs[rid], other[rid]
        for week in range(1, 21):
            pa, pb = pf.parity_vector(a, week, 1), pf.parity_vector(b, week, 1)
            assert np.array_equal(pa, pb), (rid, week)
            ha = [e for e in a if e.week_number < week]
            hb = [e for e in b if e.week_number < week]
            sa, ma = encode_history(profiles[rid], ha, pa)
            sb, mb = encode_history(profiles[rid], hb, pb)
            assert np.array_equal(sa.numpy(), sb.numpy()) and np.array_equal(ma.numpy(), mb.numpy())
    p_list = list(profiles.values())
    Xa, ya = xr.build_training_data(p_list, log_dir)
    Xb, yb = xr.build_training_data(p_list, _write(other, str(tmp_path / "perturbed")))
    assert Xa.shape == Xb.shape and np.array_equal(ya, yb)   # the filter reads the executed type
    assert np.array_equal(Xa[:, :24], Xb[:, :24]) and np.array_equal(Xa[:, 29:], Xb[:, 29:])
    assert not np.array_equal(Xa[:, 24:29], Xb[:, 24:29])


def _history_changed(logs: dict) -> dict:
    """Every executed field a history position reads changed; the proposal, the entry's own target and type kept."""
    return {rid: [dataclasses.replace(e, actual_distance_mi=e.actual_distance_mi * 0.5 + 1.0,
                                      actual_duration_min=e.actual_duration_min * 0.5 + 3.0,
                                      actual_rpe_reported=(e.actual_rpe_reported % 10) + 1) for e in es]
            for rid, es in logs.items()}


@pytest.mark.parametrize("fixed, learned", [("xgb-fixed", "xgb"), ("logreg-interaction", "logreg")])
def test_the_fixed_members_rows_read_no_history(fixed, learned, generated, tmp_path, monkeypatch):
    """Test 4, the training side: a fixed member's rows do not move when the history moves; its learned twin's do
    (the control). The selection side is in tests/test_xgb_fixed.py and tests/test_logreg_interaction.py."""
    from src.data_gen import near_zero_variance as nzv
    from src.models.logreg import logreg_interaction_recommender as li
    from src.models.logreg import logreg_recommender as lr
    from src.models.xgb import xgb_fixed_recommender as xf
    from src.models.xgb import xgb_recommender as xr
    monkeypatch.setattr(nzv, "assert_rule_does_not_fire", _noop)
    _, log_dir, logs, _ = generated(fixed, True)
    profiles = _cohort_of(logs)
    moved = _write(_history_changed(logs), str(tmp_path / "moved"))
    rows = {"xgb-fixed": lambda d: xf.training_rows(profiles, d)[0],
            "xgb": lambda d: xr.build_training_data(profiles, d)[0],
            "logreg-interaction": lambda d: li.build_training_data(profiles, d)[0],
            "logreg": lambda d: lr.build_training_data(profiles, d)[0]}
    assert np.array_equal(rows[fixed](log_dir), rows[fixed](moved))
    assert not np.array_equal(rows[learned](log_dir), rows[learned](moved))


def _pre_fix_fields(proposed) -> dict:
    return {}


@pytest.mark.parametrize("name", list(GENERATORS))
def test_the_fix_leaves_every_executed_field_unchanged(name, cohort, generated, tmp_path):
    """Test 5 in the suite: the generator with proposal_fields writing nothing and as it is writes the
    same entries once proposed_* is dropped."""
    _, _, after, _ = generated(name, False)
    _, before, _ = _generate(name, cohort, str(tmp_path), False, prefix_fields=_pre_fix_fields)
    assert all(getattr(e, f) is None for es in before.values() for e in es for f in PROPOSED_FIELDS)
    assert _projection(before) == _projection(after)
