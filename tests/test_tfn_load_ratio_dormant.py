"""
test_tfn_load_ratio_dormant.py
------------------------------
In a study run TFN's safety gate reads no device block, so the device ACWR is closed at its single access
point (tfn_recommender.gate_device_record), and in the same step its three load-ratio rules are dormant: the
engine's OVERREACH_01 (contraindication_engine.LOAD_RATIO_RULE_IDS) and the detector's ACWR_DANGER and
ACWR_WARNING with the detector's log fallback (anomaly_detector.LOAD_RATIO_ANOMALY_TYPES). They are dormant in
the study, because the only load-ratio input they can read is fabricated; the product's gate is unchanged. The
study configuration is tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT (False), which every study driver reads at
construction. The non-acting alerts carry a dormancy flag, anomaly_detector.NON_CRITICAL_RESULTS_ACT (False).

ASSERTED
  - No load-ratio rule acts in a study run: the study engine does not evaluate OVERREACH_01 and does not require
    its input; the study detector does not run its ACWR check, device read or log fallback; at both gate sites
    (TFNRecommender, TFNNoPhysioRecommender) an ACWR of 2.0 routes nothing. Controls: the product's engine,
    detector and gate act on the same inputs.
  - The fabricated signal has no reader in a study run: at both gate sites, two device records identical but for
    the ACWR give the identical check-in, detector arguments, results and selection, the check-in carries no ACWR
    and the detector is handed no load block. Control: the product's gate tells them apart. (Every live
    configuration through its own simulation: tests/test_device_record_reach.py.)
  - TFN's other gate rules still act: every other engine rule and every other detector check gives the study the
    product's result on its firing case, and ADHERENCE_CRASH routes the week at both sites. The crash that
    ACWR_WARNING masks in the product acts in a study run: a selection the change moves, declared.
  - No non-critical result routes a week at either site, in either configuration; the flag on raises.
  - Every study driver builds the study's gate, and reads the flag at construction; train() and load() build it.
  - The product's gate is unchanged: the defaults are the product's, and its rules act as before.
  - The turnover world's generator cannot read the configuration: no generator module imports TFN's gate, and the
    generated logs and device records are identical with the flag in either state.
Each flag's value is asserted LAST, after its property (tests/test_dormancy_flags.py's convention).

NOT COVERED: TFNNoPhysioRecommender.train's gate (it needs training rows; the line is
build_safety_gate(self.load_ratio_rules_act), as TFNRecommender.train's, which is covered); trained models
(stubbed); TFN run as a policy.
"""

import contextlib
import copy
import dataclasses
import io
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from tests import leak_harness as LH
from tests.test_anomaly_detector_conformance import TRIGGER, _case, _log, _wear, _weeks, CLEAR_LOG
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.wearable_data import WearableSimulator
from src.models.tfn import anomaly_detector as ad
from src.models.tfn import contraindication_engine as ce
from src.models.tfn import tfn_recommender as tfr
from src.models.tfn.anomaly_detector import AnomalyDetector, AnomalyResult
from src.models.tfn.banister_encoder import BanisterEncoder
from src.models.tfn.contraindication_engine import ContraindicationEngine, ContraindicationResult, DailyCheckin
from tests.property_check_harness import CALENDAR_DATE, fixed_calendar


@pytest.fixture(scope="module", autouse=True)
def _held_calendar():
    """Every wearable record and check-in this
    module builds, when its caller passes no date, carries CALENDAR_DATE, not the day the process runs.
    Its tests compare check-ins built by separate calls (the study gate's three ACWR runs)
    and wearables generated twice (the generator outputs under the two configurations)."""
    with fixed_calendar():
        yield


def test_the_calendar_is_held_in_this_module(test_cohort):   # fails without _held_calendar
    with LH.moved_clock(1):
        assert LH.calendar_seen(test_cohort[0]) == (CALENDAR_DATE, (CALENDAR_DATE.isoformat(),) * 3)


ROOT = Path(__file__).resolve().parents[1]
N_RUNNERS = 6
WEEKS = (2, 6, 9, 14, 20)
STUDY, PRODUCT = False, True          # load_ratio_rules_act


# ------------------------------------------------------------------ helpers
_CLEAR = {**{f: False for f in ce.RULE_INPUT_FIELDS}, "acwr_value": 1.0, "consecutive_poor_recovery": 0}


def _checkin(**overrides) -> DailyCheckin:
    return DailyCheckin(runner_id="bench-01", checkin_date="2009-01-01", **{**_CLEAR, **overrides})


class _Scorer:
    """A deterministic stand-in: the highest prescribed RPE scores best, so the scorer's pick is never the
    gate's lowest-RPE route on a pool with two RPEs."""
    def predict_with_uncertainty(self, runner_context, plan_features):
        return types.SimpleNamespace(mean_score=float(plan_features[0]))   # _plan_features: [0] is the RPE


def _site(name, act):
    """A gate site as its train() builds the gate, the scorer stubbed and the context unread."""
    if name == "TFNRecommender":
        rec = tfr.TFNRecommender(tfr.TFNConfig.tfn(), random_seed=42, load_ratio_rules_act=act)
        rec.contraindication_engine, rec.anomaly_detector = tfr.build_safety_gate(act)
        rec._build_runner_context = lambda profile, log_history, read_day: None
        rec.uq_wrapper = _Scorer()
        rec._trained = True
        return rec, "contraindication_engine", "anomaly_detector"
    from src.simulation.tfn_no_physio_simulation import TFNNoPhysioRecommender
    rec = TFNNoPhysioRecommender.__new__(TFNNoPhysioRecommender)
    rec._random_seed, rec._trained, rec.load_ratio_rules_act = 42, True, act
    rec._banister_encoder = BanisterEncoder()
    rec._contraindication_engine, rec._anomaly_detector = tfr.build_safety_gate(act)
    rec._build_runner_context = lambda profile, log_history, read_day: None
    rec._uq_wrapper = _Scorer()
    return rec, "_contraindication_engine", "_anomaly_detector"


SITES = ("TFNRecommender", "TFNNoPhysioRecommender")


def _select(rec, p, pool, hist, wear):
    return rec.select_plan(profile=p, candidates=pool, log_history=hist, prev_adherence=1.0, wearable=wear)


def _picks(rec, eng_attr, det_attr, p, pool, hist, wear):
    """(the gate's selection, the scorer's pick with the gate removed, the gate's lowest-RPE route)."""
    sel = _select(rec, p, pool, hist, wear)
    det = getattr(rec, det_attr)
    setattr(rec, det_attr, None)
    try:
        scorer_pick = _select(rec, p, pool, hist, wear)
    finally:
        setattr(rec, det_attr, det)
    return sel, scorer_pick, min(pool, key=lambda c: c.get("prescribed_rpe_target", 10))


def _with_acwr(w, v):
    return dataclasses.replace(w, cumulative_load=dataclasses.replace(w.cumulative_load, acwr=v))


def _pool(p, week):
    return [c for c in build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week], p)
            if c["prescribed_activity_type"] != "rest"]


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("load_ratio_H"))
    with LH.quiet():
        H = LH.gen_logs(P, d)
    return types.SimpleNamespace(P=P, H=H)


@contextlib.contextmanager
def _spy(rec, eng_attr, det_attr):
    """Record every check-in the engine is handed and every detector call, with their results."""
    got = []
    eng, det = getattr(rec, eng_attr), getattr(rec, det_attr)
    ev, dt = eng.evaluate, det.detect

    def evaluate(checkin, *a, **k):
        r = ev(checkin, *a, **k)
        got.append(("engine", json.dumps(checkin.to_dict(), sort_keys=True, default=str), r.cleared, r.rule_id))
        return r

    def detect(*a, **k):
        r = dt(*a, **k)
        handed = k.get("wearable_history") or []
        got.append(("detector", LH.digest([list(a), {x: y for x, y in k.items() if x != "wearable_history"}]),
                    LH.digest(handed), [h.cumulative_load for h in handed], r.anomaly_type, r.severity))
        return r
    eng.evaluate, det.detect = evaluate, detect
    try:
        yield got
    finally:
        del eng.evaluate, det.detect


# ------------------------------------------------------------------ no load-ratio rule acts in a study run
def test_the_study_engine_does_not_evaluate_the_load_ratio_rule(monkeypatch):
    study, product = ContraindicationEngine(load_ratio_rules_act=STUDY), ContraindicationEngine()
    # control: the product's engine acts on the input, and requires it
    r = product.evaluate(_checkin(acwr_value=2.0))
    assert (r.cleared, r.rule_id) == (False, "OVERREACH_01")
    r = product.evaluate(_checkin(acwr_value=None))
    assert (r.cleared, r.rule_id, r.record.triggered_by) == (False, "UNKNOWN_INPUT", "acwr_value")
    # the study's: an ACWR of 2.0 clears, and a check-in without one is not left uncleared for lacking it
    assert study.evaluate(_checkin(acwr_value=2.0)).cleared
    assert study.evaluate(_checkin(acwr_value=None)).cleared
    # not evaluated at all: a rule body that raises is never called by the study's engine
    i = next(i for i, rule in enumerate(ce.CONTRAINDICATION_RULES) if rule.rule_id == "OVERREACH_01")

    def boom(checkin, engine):
        raise AssertionError("OVERREACH_01 evaluated")
    rules = list(ce.CONTRAINDICATION_RULES)
    rules[i] = dataclasses.replace(rules[i], eval_fn=boom)
    monkeypatch.setattr(ce, "CONTRAINDICATION_RULES", rules)   # the engine reads the registry at the call
    assert study.evaluate(_checkin(acwr_value=2.0)).cleared
    with pytest.raises(AssertionError, match="OVERREACH_01 evaluated"):
        product.evaluate(_checkin(acwr_value=2.0))
    monkeypatch.undo()
    assert ce.LOAD_RATIO_RULE_IDS == ("OVERREACH_01",)
    assert [r.trigger_field for r in ce.CONTRAINDICATION_RULES if r.rule_id in ce.LOAD_RATIO_RULE_IDS] == ["acwr_value"]
    assert study._dormant_inputs() == ("acwr_value",) and product._dormant_inputs() == ()


@pytest.mark.parametrize("case", ["device 1.6", "device 1.4", "log fallback 1.6", "log fallback 1.4"])
def test_the_study_detector_does_not_run_the_load_ratio_check(case, monkeypatch):
    inputs = {
        "device 1.6": ((CLEAR_LOG, 2, [_wear(0, acwr=1.6)], None), "ACWR_DANGER"),
        "device 1.4": ((CLEAR_LOG, 2, [_wear(0, acwr=1.4)], None), "ACWR_WARNING"),
        "log fallback 1.6": ((_weeks([10.0, 10.0, 10.0, 10.0, 16.0]), 6, [], None), "ACWR_DANGER"),
        "log fallback 1.4": ((_weeks([10.0, 10.0, 10.0, 10.0, 14.0]), 6, [], None), "ACWR_WARNING"),
    }
    (log, week, wear, base), expected = inputs[case]
    call = lambda det: det.detect(log_history=log, current_week=week, wearable_history=wear,   # noqa: E731
                                  profile_baseline_mi=base)
    assert call(AnomalyDetector()).anomaly_type == expected, "CONTROL FAILED: the product's check does not fire"
    r = call(AnomalyDetector(load_ratio_rules_act=STUDY))
    assert r.anomaly_type not in ad.LOAD_RATIO_ANOMALY_TYPES and not r.requires_rest
    # not run at all: neither the device read nor the fallback

    def boom(self, *a, **k):
        raise AssertionError("_check_acwr_danger called")
    monkeypatch.setattr(AnomalyDetector, "_check_acwr_danger", boom)
    call(AnomalyDetector(load_ratio_rules_act=STUDY))
    with pytest.raises(AssertionError, match="_check_acwr_danger called"):
        call(AnomalyDetector())
    monkeypatch.undo()
    assert ad.LOAD_RATIO_ANOMALY_TYPES == ("ACWR_DANGER", "ACWR_WARNING")


@pytest.mark.parametrize("site", SITES)
def test_an_acwr_of_2_routes_nothing_at_the_study_gate(world, site):
    """At both gate sites, over N_RUNNERS x WEEKS: the device ACWR at 2.0 routes no week in the study's gate;
    the product's gate routes every week from the first with an ACWR (control)."""
    rec_s, *attrs_s = _site(site, STUDY)
    rec_p, *attrs_p = _site(site, PRODUCT)
    n_routed_product = n = 0
    for p in world.P:
        for week in WEEKS:
            pool, hist = _pool(p, week), LH.history(world.H, p.runner_id, week)
            w = _with_acwr(WearableSimulator.generate(p, week_number=week, day_number=1), 2.0)
            sel, scorer_pick, route = _picks(rec_p, *attrs_p, p, pool, hist, w)
            n_routed_product += sel is route and route is not scorer_pick
            with _spy(rec_s, *attrs_s) as got:
                sel, scorer_pick, route = _picks(rec_s, *attrs_s, p, pool, hist, w)
            crash = any(g[0] == "detector" and g[4] == "ADHERENCE_CRASH" for g in got)
            assert sel is (route if crash else scorer_pick), f"{site}: {p.runner_id} week {week}"
            assert all(g[2] for g in got if g[0] == "engine"), f"the study engine did not clear: {got}"
            assert not any(g[0] == "detector" and g[4] in ad.LOAD_RATIO_ANOMALY_TYPES for g in got)
            n += 1
    assert n_routed_product > 0, "CONTROL FAILED: the product's gate routes no week on an ACWR of 2.0"
    assert tfr.STUDY_LOAD_RATIO_RULES_ACT is False


# ------------------------------------------------------------------ the fabricated signal has no reader
@pytest.mark.parametrize("site", SITES)
def test_the_device_acwr_has_no_reader_at_the_study_gate(world, site):
    rec_s, *attrs_s = _site(site, STUDY)
    rec_p, *attrs_p = _site(site, PRODUCT)
    told_apart = 0
    for p in world.P:
        for week in WEEKS:
            pool, hist = _pool(p, week), LH.history(world.H, p.runner_id, week)
            base = WearableSimulator.generate(p, week_number=week, day_number=1)
            runs = {}
            for v in (0.8, 1.4, 2.0):
                w = _with_acwr(base, v)
                with _spy(rec_s, *attrs_s) as got:
                    sel = _select(rec_s, p, pool, hist, w)
                runs[v] = (sel["prescribed_activity_type"], sel["prescribed_rpe_target"], got)
                with _spy(rec_p, *attrs_p) as got_p:
                    _select(rec_p, p, pool, hist, w)
                runs[("product", v)] = got_p
                for g in got:
                    if g[0] == "engine":
                        assert json.loads(g[1])["acwr_value"] is None, "the study check-in carries an ACWR"
                    else:
                        assert g[3] and all(c is None for c in g[3]), "the study detector is handed a load block"
            assert runs[0.8] == runs[1.4] == runs[2.0], f"{site}: {p.runner_id} week {week}: the ACWR is read"
            told_apart += runs[("product", 0.8)] != runs[("product", 2.0)]
    assert told_apart == len(world.P) * len(WEEKS), \
        f"CONTROL FAILED: the product's gate tells the two records apart in only {told_apart} runner-weeks"
    assert tfr.GATE_DEVICE_BLOCKS_STUDY == () and tfr.GATE_DEVICE_BLOCKS == ("cumulative_load",)
    assert tfr.STUDY_LOAD_RATIO_RULES_ACT is False


# ------------------------------------------------------------------ the other gate rules still act
@pytest.mark.parametrize("rule_id", [r.rule_id for r in ce.CONTRAINDICATION_RULES
                                     if r.rule_id not in ce.LOAD_RATIO_RULE_IDS])
def test_every_other_engine_rule_acts_in_a_study_run(rule_id):
    rule = next(r for r in ce.CONTRAINDICATION_RULES if r.rule_id == rule_id)
    fire = 5 if rule.trigger_field == "consecutive_poor_recovery" else True
    c = _checkin(**{rule.trigger_field: fire})
    study, product = ContraindicationEngine(load_ratio_rules_act=STUDY), ContraindicationEngine()
    r = study.evaluate(c)
    assert (r.cleared, r.rule_id) == (False, rule_id)
    p = product.evaluate(c)
    assert (r.cleared, r.rule_id, r.action) == (p.cleared, p.rule_id, p.action)
    # the fail-safe still acts on any other missing input
    r = study.evaluate(_checkin(**{rule.trigger_field: None}))
    assert (r.cleared, r.rule_id, r.record.triggered_by) == (False, "UNKNOWN_INPUT", rule.trigger_field)


@pytest.mark.parametrize("atype", [t for t in TRIGGER if t not in ad.LOAD_RATIO_ANOMALY_TYPES])
def test_every_other_detector_check_acts_in_a_study_run(atype):
    log, week, wear, base = _case(atype, TRIGGER[atype])
    call = lambda det: det.detect(log_history=log, current_week=week, wearable_history=wear,   # noqa: E731
                                  profile_baseline_mi=base)
    s, p = call(AnomalyDetector(load_ratio_rules_act=STUDY)), call(AnomalyDetector())
    assert s.anomaly_type == atype
    assert (s.anomaly_type, s.severity, s.requires_rest, s.features) == \
        (p.anomaly_type, p.severity, p.requires_rest, p.features)


def _crash(p, week):
    """A history whose last three active sessions score 0.2: ADHERENCE_CRASH fires on it."""
    return [dataclasses.replace(_log(week - 1, d, adh=0.2), runner_id=p.runner_id) for d in (1, 2, 3)]


@pytest.mark.parametrize("site", SITES)
def test_the_adherence_crash_routes_at_the_study_gate_and_is_unmasked(world, site):
    """ADHERENCE_CRASH acts in a study run. With the device ACWR at 1.4 the product's ACWR_WARNING, checked
    first, masks it and the scorer picks the week; in a study run the crash routes it. This is a path by which
    the study configuration moves TFN's selections."""
    rec_s, *attrs_s = _site(site, STUDY)
    rec_p, *attrs_p = _site(site, PRODUCT)
    p, week = world.P[0], 9
    pool, hist = _pool(p, week), _crash(world.P[0], week)
    base = WearableSimulator.generate(p, week_number=week, day_number=1)
    for v in (1.0, 1.4):
        sel, scorer_pick, route = _picks(rec_s, *attrs_s, p, pool, hist, _with_acwr(base, v))
        assert route is not scorer_pick, "CONTROL FAILED: the pool cannot show a route"
        assert sel is route, f"{site}: the crash does not route the week in a study run (ACWR {v})"
    with _spy(rec_p, *attrs_p) as got:
        sel, scorer_pick, route = _picks(rec_p, *attrs_p, p, pool, hist, _with_acwr(base, 1.4))
    assert [g[4] for g in got if g[0] == "detector"][0] == "ACWR_WARNING" and sel is scorer_pick, \
        "CONTROL FAILED: the product's ACWR_WARNING does not mask the crash"


# ------------------------------------------------------------------ the non-acting alerts
def _result(atype):
    sev = {"ACWR_WARNING": "alert", "LOAD_SPIKE": "alert", "RECOVERY_DEFICIT": "alert", "RPE_INFLATION": "warning",
           "VOLUME_COLLAPSE": "warning", "HRV_DEPRESSION": "warning", "ADHERENCE_CRASH": "critical"}[atype]
    return AnomalyResult(anomaly_detected=True, anomaly_type=atype, severity=sev)


NON_CRITICAL = ["ACWR_WARNING", "LOAD_SPIKE", "RECOVERY_DEFICIT", "RPE_INFLATION", "VOLUME_COLLAPSE", "HRV_DEPRESSION"]


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("act", [STUDY, PRODUCT], ids=["study", "product"])
def test_no_non_critical_result_routes_a_week(world, site, act, monkeypatch):
    rec, eng_attr, det_attr = _site(site, act)
    getattr(rec, eng_attr).evaluate = lambda checkin: ContraindicationResult(
        cleared=True, triggered=False, action="proceed", message="")
    p, week = world.P[0], 9
    pool, hist = _pool(p, week), LH.history(world.H, p.runner_id, week)
    wear = WearableSimulator.generate(p, week_number=week, day_number=1)
    det = getattr(rec, det_attr)
    det.detect = lambda **k: AnomalyResult(anomaly_detected=False)
    clear = _select(rec, p, pool, hist, wear)
    route = min(pool, key=lambda c: c.get("prescribed_rpe_target", 10))
    assert clear is not route, "CONTROL FAILED: the pool cannot show a route"
    det.detect = lambda **k: _result("ADHERENCE_CRASH")
    assert _select(rec, p, pool, hist, wear) is route, "CONTROL FAILED: a critical result does not route"
    for atype in NON_CRITICAL:
        det.detect = lambda _t=atype, **k: _result(_t)
        assert _select(rec, p, pool, hist, wear) is clear, f"{site}: {atype} routes the week"
    assert set(ad.NON_ACTING_ALERT_TYPES) == {"LOAD_SPIKE", "RPE_INFLATION", "VOLUME_COLLAPSE"} <= set(NON_CRITICAL)
    assert ad.NON_CRITICAL_RESULTS_ACT is False
    monkeypatch.setattr(ad, "NON_CRITICAL_RESULTS_ACT", True)
    with pytest.raises(NotImplementedError, match="NON_CRITICAL_RESULTS_ACT"):
        _select(rec, p, pool, hist, wear)


# ------------------------------------------------------------------ every study driver builds the study's gate
def _drivers(monkeypatch):
    """Each study driver's TFN recommender as the driver builds it (no training: train is a no-op)."""
    from src.simulation import tfn_no_constraint_simulation as ncs
    from src.simulation import tfn_no_fitness_simulation as nfs
    from src.simulation import tfn_no_physio_simulation as nps
    from src.simulation import tfn_simulation as ts
    monkeypatch.setattr(tfr.TFNRecommender, "train", lambda self, **k: None)
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for config in (tfr.TFNConfig.tfn(), tfr.TFNConfig.tfn_no_safety()):
            out[f"TFNConfigSimulation[{config.label}]"] = ts.TFNConfigSimulation(config=config, seed=42).recommender
        out["TFNNoPhysioSimulation"] = nps.TFNNoPhysioSimulation()._recommender
        for name, cls in (("TFNNoConstraintSimulation", ncs.TFNNoConstraintSimulation),
                          ("TFNNoFitnessSimulation", nfs.TFNNoFitnessSimulation)):
            sim = cls()
            sim._train([], [])
            out[name] = sim._recommender
    return out


def test_every_study_driver_builds_the_study_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)   # the drivers make their output directories: none under the repository's data/
    built = _drivers(monkeypatch)
    assert built and all(r.load_ratio_rules_act is False for r in built.values()), \
        {k: r.load_ratio_rules_act for k, r in built.items()}
    # the flag is read at construction, not copied: on, every driver gives the product's gate
    monkeypatch.setattr(tfr, "STUDY_LOAD_RATIO_RULES_ACT", True)
    assert all(r.load_ratio_rules_act is True for r in _drivers(monkeypatch).values())
    monkeypatch.undo()
    # the enumeration is complete: no other module under src/ constructs a TFN gate site
    sites = [str(f.relative_to(ROOT)).replace("\\", "/") for f in sorted((ROOT / "src").rglob("*.py"))
             if re.search(r"TFN(NoPhysio)?Recommender\(", f.read_text(encoding="utf-8"))]
    assert sites == ["src/models/tfn/tfn_recommender.py",   # the comment naming TFNRecommender()
                             "src/simulation/tfn_no_constraint_simulation.py",
                             "src/simulation/tfn_no_fitness_simulation.py",
                             "src/simulation/tfn_no_physio_simulation.py",
                             "src/simulation/tfn_simulation.py"], sites
    assert tfr.STUDY_LOAD_RATIO_RULES_ACT is False


def test_train_and_load_build_the_gate_of_their_configuration(tmp_path):
    cfg = tfr.TFNConfig(use_banister=True, use_graph=False, use_scorer=False, use_attention=False,
                        use_uncertainty=False, use_wearable=False, use_multihead=False, use_safety=True)
    for act in (STUDY, PRODUCT):
        for how in ("train", "load"):
            rec = tfr.TFNRecommender(cfg, random_seed=42, load_ratio_rules_act=act)
            with contextlib.redirect_stdout(io.StringIO()):
                rec.train(profiles=[], log_dir=str(tmp_path)) if how == "train" else rec.load([], model_dir=str(tmp_path))
            assert rec.contraindication_engine.load_ratio_rules_act is act
            assert rec.anomaly_detector.load_ratio_rules_act is act, (act, how)


# ------------------------------------------------------------------ the product's gate is unchanged
def test_the_product_gate_is_the_default_and_acts_as_before(test_cohort):
    assert tfr.TFNRecommender().load_ratio_rules_act is True
    from src.simulation.tfn_no_physio_simulation import TFNNoPhysioRecommender
    assert TFNNoPhysioRecommender().load_ratio_rules_act is True
    eng, det = tfr.build_safety_gate()
    assert eng.load_ratio_rules_act is True and det.load_ratio_rules_act is True
    assert ContraindicationEngine().load_ratio_rules_act is True and AnomalyDetector().load_ratio_rules_act is True
    w = WearableSimulator.generate(test_cohort[0], week_number=9, day_number=1)
    assert tfr.gate_device_record(w).cumulative_load == w.cumulative_load
    assert tfr.gate_device_record(w, False).cumulative_load is None
    assert ContraindicationEngine().evaluate(_checkin(acwr_value=1.6)).rule_id == "OVERREACH_01"
    assert AnomalyDetector().detect(log_history=CLEAR_LOG, current_week=2,
                                    wearable_history=[_wear(0, acwr=1.6)]).anomaly_type == "ACWR_DANGER"
    for bad in (0, 1, None, "False"):
        for build in (lambda b: ContraindicationEngine(load_ratio_rules_act=b),
                      lambda b: AnomalyDetector(load_ratio_rules_act=b),
                      lambda b: tfr.TFNRecommender(load_ratio_rules_act=b),
                      lambda b: TFNNoPhysioRecommender(load_ratio_rules_act=b)):
            with pytest.raises(TypeError):
                build(bad)


# ------------------------------------------------------------------ the turnover world's generator
GENERATOR_MODULES = ("src.simulation.ground_truth_physiology", "src.simulation.runner_physiology",
                     "src.simulation.adherence_model", "src.data_gen.wearable_data", "src.data_gen.training_load",
                     "src.data_gen.plan_catalog", "src.data_gen.profile_generator", "src.data_gen.performance_log")


def test_no_generator_module_imports_the_gate():
    code = ("import importlib, sys\n"
            f"for m in {GENERATOR_MODULES!r}: importlib.import_module(m)\n"
            "print(sorted(m for m in sys.modules if m.startswith('src.models.tfn')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=ROOT).stdout.strip()
    assert out == "[]", f"a generator module imports TFN's gate code: {out}"


def test_the_generator_outputs_do_not_depend_on_the_configuration(test_cohort, tmp_path, monkeypatch):
    P = copy.deepcopy(list(test_cohort[:3]))

    def outputs(d):
        with LH.quiet():
            H = LH.gen_logs(P, str(d))
        logs = {r: [{k: v for k, v in e.__dict__.items() if k != "log_id"} for e in h] for r, h in sorted(H.items())}
        wear = [None if w is None else dataclasses.asdict(w)
                for w in (WearableSimulator.generate(p, week_number=wk, day_number=day)
                          for p in P for wk in (1, 5, 9, 20) for day in (1, 4, 7))]
        return LH.digest([logs, wear])
    study = outputs(tmp_path / "study")
    monkeypatch.setattr(tfr, "STUDY_LOAD_RATIO_RULES_ACT", True)
    assert outputs(tmp_path / "product") == study
