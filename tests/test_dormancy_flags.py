"""
test_dormancy_flags.py
----------------------
A component the experiment does not
exercise gets a named flag, defaults off, and the off-state asserted in a test; where the harness causes the
unreachability, the harness is flagged, and tested working code is not disabled to record a property of the
simulation. Two flags are asserted here. The symptom rules and OVERREACH_02 carry harness flags of their own,
asserted in tests/test_simulation_checkin_harness.py.

GATE_SUPPLIES_DEVICE_HISTORY (src/models/tfn/tfn_recommender.py). RECOVERY_DEFICIT and HRV_DEPRESSION cannot
  fire at TFN's safety gate, for TWO INDEPENDENT CAUSES: (i) the detector's wearable_history is one record,
  and (ii) that record is gate_device_record's view, with no recovery or sleep block, so it carries no
  readiness and no HRV. THE FLAG DOCUMENTS (i); (ii) is GATE_DEVICE_BLOCKS, a closed leak. Asserted: both causes hold at both gate sites on real select_plan calls; each is sufficient
  alone; and a positive control in which neither holds makes both checks fire, so they are working code.
HARNESS_OFFERS_REST_CANDIDATE (src/simulation/harness_action_space.py). The harness strips the rest candidate
  before every arm's selection. Asserted through each live configuration's own
  _run_week and TFN-no-physio's: the week's catalog holds a rest candidate, the pool handed to selection
  holds none, and turning the flag on raises in every one of them.

Each test asserts its flag's value LAST, after the property, so a flag flipped in-process fails the property
(the gate or the harness raises), not only the symbol.

NOT COVERED: layers 2 and 3 of the rest withholding (named in harness_action_space.py);
one read week for the harness flag, six for the gate flag; models stubbed.
"""

import contextlib
import copy
import dataclasses
import importlib
import shutil
import tempfile
import types

import numpy as np
import pytest

from tests import leak_harness as LH
from src.data_gen import parity_features as pf   # the view
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.wearable_data import WearableSimulator
from src.models.tfn import tfn_recommender as tfr
from src.models.tfn.anomaly_detector import AnomalyDetector
from src.simulation import harness_action_space as has

N_RUNNERS = 12
GATE_WEEKS = (1, 5, 9, 13, 17, 20)


class _Stub:
    def predict_with_uncertainty(self, runner_context, plan_features):
        return types.SimpleNamespace(mean_score=0.0)


def _tfn_site():
    from src.models.tfn.contraindication_engine import ContraindicationEngine
    rec = tfr.TFNRecommender(tfr.TFNConfig.tfn(), random_seed=42)
    rec.contraindication_engine = ContraindicationEngine()   # as train() and load() set them
    rec.anomaly_detector = AnomalyDetector()
    rec._build_runner_context = lambda profile, log_history, read_day: None   # read by the scorer only
    rec.uq_wrapper = _Stub()
    rec._trained = True
    return rec


def _nophysio_site():
    from src.models.tfn.banister_encoder import BanisterEncoder
    from src.models.tfn.contraindication_engine import ContraindicationEngine
    from src.simulation.tfn_no_physio_simulation import TFNNoPhysioRecommender
    rec = TFNNoPhysioRecommender.__new__(TFNNoPhysioRecommender)
    rec._random_seed = 42
    rec._trained = True
    rec._banister_encoder = BanisterEncoder()
    rec._contraindication_engine = ContraindicationEngine()
    rec._anomaly_detector = AnomalyDetector()
    rec._build_runner_context = lambda profile, log_history, read_day: None   # the read day
    rec._uq_wrapper = _Stub()
    return rec


SITES = {"TFNRecommender": _tfn_site, "TFNNoPhysioRecommender": _nophysio_site}


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("dormancy_H"))
    with LH.quiet():
        H = LH.gen_logs(P, d)
        A = LH.Harness(P, P, d)
    return types.SimpleNamespace(P=P, H=H, A=A)


def _gate_inputs(world):
    for p in world.P:
        for w in GATE_WEEKS:
            pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                    if c["prescribed_activity_type"] != "rest"]
            yield p, w, pool, LH.history(world.H, p.runner_id, w), WearableSimulator.generate(
                p, week_number=w, day_number=1)


def _select(rec, p, pool, hist, wear):
    return rec.select_plan(profile=p, candidates=pool, log_history=hist, prev_adherence=1.0, wearable=wear)


# ------------------------------------------------------------------ GATE_SUPPLIES_DEVICE_HISTORY
@pytest.mark.parametrize("site", sorted(SITES))
def test_gate_device_history_is_one_stripped_record(world, site, monkeypatch):
    handed = []
    real = AnomalyDetector.detect

    def spy(self, *a, **k):
        handed.append(k.get("wearable_history"))
        return real(self, *a, **k)
    monkeypatch.setattr(AnomalyDetector, "detect", spy)
    rec = _tfn_site() if site == "TFNRecommender" else _nophysio_site()
    reached = None
    for p, w, pool, hist, wear in _gate_inputs(world):
        n = len(handed)
        _select(rec, p, pool, hist, wear)
        if len(handed) > n and reached is None:
            reached = (p, w, pool, hist, wear)
    monkeypatch.setattr(AnomalyDetector, "detect", real)

    det = AnomalyDetector()
    records = [r for wh in handed for r in (wh or [])]
    # control: the detector was reached and was handed device records, so (i) and (ii) are not vacuous
    assert len(handed) >= len(world.P) * len(GATE_WEEKS) // 2, f"{site}: detector reached {len(handed)} times"
    assert records, f"{site}: no device record reached the detector"
    # cause (i): one record
    assert all(wh is None or len(wh) == 1 for wh in handed), \
        f"{site}: lengths {sorted({0 if wh is None else len(wh) for wh in handed})}"
    # cause (ii): no recovery or sleep block, so no readiness and no HRV
    assert all(r.recovery is None and r.sleep is None for r in records)
    assert all(r.primary_readiness() is None and r.primary_hrv() is None for r in records)
    # so neither check can fire on anything the gate hands it, whatever detect()'s first-match order reaches
    assert not any(det._check_recovery_deficit(wh or []).anomaly_detected for wh in handed)
    assert not any(det._check_hrv_depression(wh or []).anomaly_detected for wh in handed)

    assert tfr.GATE_SUPPLIES_DEVICE_HISTORY is False
    monkeypatch.setattr(tfr, "GATE_SUPPLIES_DEVICE_HISTORY", True)
    with pytest.raises(NotImplementedError, match="GATE_SUPPLIES_DEVICE_HISTORY"):
        _select(rec, *reached[:1], *reached[2:])
    print(f"[3P] {site}: detector reached {len(handed)} times, every history one record, {len(records)} records "
          f"with no recovery or sleep block; RECOVERY_DEFICIT and HRV_DEPRESSION fire on none; flag off, and on raises")


def _planted_history(test_cohort):
    """Fourteen device records built from a real one, with readiness 0.10 throughout (below
    RECOVERY_DEFICIT_THRESHOLD) and HRV ~62 ms then 20 ms on the last. Test-only construction: the simulator
    is not given this data."""
    for p in test_cohort:
        for day in range(1, 8):
            real = WearableSimulator.generate(p, week_number=9, day_number=day)
            if real is not None and real.recovery is not None:
                base = dataclasses.replace(real, sleep=None)
                return [dataclasses.replace(base, recovery=dataclasses.replace(
                    real.recovery, readiness_score=0.10, recovery_score=None, body_battery=None,
                    hrv_rmssd_ms=(20.0 if i == 13 else 60.0 + i % 5), hrv_sdnn_ms=None)) for i in range(14)]
    pytest.fail("CONTROL FAILED: no test-cohort device record carries a recovery block to plant into")


def test_each_cause_alone_keeps_both_checks_dormant(test_cohort):
    det = AnomalyDetector()
    full = _planted_history(test_cohort)
    fires = lambda wh: (det._check_recovery_deficit(wh).anomaly_detected,   # noqa: E731
                        det._check_hrv_depression(wh).anomaly_detected)
    # positive control: neither cause -- fourteen records with their recovery block -- and both checks fire
    assert fires(full) == (True, True), "CONTROL FAILED: the checks do not fire on a planted deficit"
    # cause (ii) alone: fourteen records, each as gate_device_record leaves it
    assert fires([tfr.gate_device_record(r) for r in full]) == (False, False)
    # cause (i) alone: the gate's one-record history, built from an unstripped record
    assert fires(tfr.gate_wearable_history(full[-1])) == (False, False)
    # both, as at the gate
    assert fires(tfr.gate_wearable_history(tfr.gate_device_record(full[-1]))) == (False, False)
    assert tfr.gate_wearable_history(None) is None
    assert tfr.GATE_DEVICE_BLOCKS == ("cumulative_load",)
    assert tfr.GATE_SUPPLIES_DEVICE_HISTORY is False


# ------------------------------------------------------------------ HARNESS_OFFERS_REST_CANDIDATE
CONFIGS = LH.live_configs() + ["TFN-no-physio"]
SIM_MODULES = ("tfn_simulation", "logreg_simulation", "xgb_simulation", "sasrec_simulation",
               "transformer_simulation", "two_tower_simulation", "oracle_simulation",
               "tfn_no_constraint_simulation", "tfn_no_fitness_simulation", "tfn_no_physio_simulation",
               "xgb_fixed_simulation", "logreg_interaction_simulation",
               "type_blind_simulation",   # type_blind's driver (the oracle's week loop)
               "reference_rungs_simulation")   # the rungs' drivers (the same loop)


def _nophysio_run_week(world, week):
    from src.constraints.constraint_layer import ConstraintLayer
    from src.data_gen.log_store import LogStore
    from src.simulation import tfn_no_physio_simulation as npm
    P, H = world.P, world.H
    hist = {p.runner_id: LH.history(H, p.runner_id, week) for p in P}
    act = {r: [e for e in h if e.prescribed_activity_type != "rest"] for r, h in hist.items()}
    prev = {r: [e for e in h if e.week_number == week - 1] for r, h in hist.items()}
    tmp = tempfile.mkdtemp(prefix="dormancy_np_")
    try:
        store = LogStore(log_dir=tmp)
        sim = LH._obj(
            npm.TFNNoPhysioSimulation, _store=store, _recommender=_nophysio_site(), _constraint=ConstraintLayer(),
            _physiology=LH.replay_physiology(P, H, week=week),
            _prev_adherence={r: (float(a[-1].adherence_score) if a else 1.0) for r, a in act.items()},
            _last_distance={r: (float(a[-1].actual_distance_mi) if a else 0.0) for r, a in act.items()},
            # The recommender's carry, from the view
            _rec_adherence={r: (float(a[-1].adherence_score) if a else 1.0)
                            for r, a in ((r, [e for e in pf.observed(h) if e.prescribed_activity_type != "rest"])
                                         for r, h in hist.items())},
            _prev_actual={r: float(sum(e.actual_distance_mi for e in prev[r])) for r in hist},
            _prev_prescribed={r: (float(prev[r][-1].prescribed_weekly_volume_mi) if prev[r]
                                  else next(p.weekly_mileage_baseline_mi for p in P if p.runner_id == r))
                              for r in hist},
            _injury_flags={r: False for r in hist},
            # The driver keeps the view.
            _log_history={r: pf.observed(h) for r, h in hist.items()})
        with LH.quiet(), store.buffered():
            sim._run_week(P, week, MARATHON_PHASE_SCHEDULE[week])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run(world, config):
    if config == "TFN-no-physio":
        _nophysio_run_week(world, LH.READ_WEEK)
    else:
        world.A.run(config, world.P, world.H)


@contextlib.contextmanager
def _pools(monkeypatch):
    """Per runner: the rest count of the week's catalog (every build_plan_catalog call the simulation
    makes) and of the pool ActionAudit.record_selection is handed, which every live simulation calls once
    per runner-week with the candidate list the model saw."""
    from src.simulation.action_audit import ActionAudit
    got = {"catalog": {}, "pool": {}, "selected": {}}
    real_rec = ActionAudit.record_selection

    def rec(self, runner_id, week, pool, selected):
        got["pool"][runner_id] = sum(c["prescribed_activity_type"] == "rest" for c in pool)
        got["selected"][runner_id] = selected["prescribed_activity_type"]
        return real_rec(self, runner_id, week, pool, selected)
    monkeypatch.setattr(ActionAudit, "record_selection", rec)
    for m in SIM_MODULES:
        mod = importlib.import_module(f"src.simulation.{m}")
        if m in ("type_blind_simulation", "reference_rungs_simulation"):
            # their drivers run the oracle's week loop, which reads oracle_simulation's catalog,
            # patched in this loop; they hold none of their own
            from src.simulation.oracle_simulation import OracleSimulation
            assert not hasattr(mod, "build_plan_catalog")
            assert all(issubclass(getattr(mod, c), OracleSimulation) for c in
                       (("TypeBlindSimulation",) if m == "type_blind_simulation" else
                        ("OpenLoopSimulation", "ClosedLoopSimulation")))
            continue

        def cat(week, phase, p, *a, _f=mod.build_plan_catalog, **k):
            out = _f(week, phase, p, *a, **k)
            got["catalog"][p.runner_id] = sum(c["prescribed_activity_type"] == "rest" for c in out)
            return out
        monkeypatch.setattr(mod, "build_plan_catalog", cat)
    yield got


@pytest.mark.parametrize("config", CONFIGS)
def test_harness_withholds_the_rest_candidate(world, config, monkeypatch):
    with _pools(monkeypatch) as got:
        _run(world, config)
    rids = {p.runner_id for p in world.P}
    assert set(got["pool"]) == rids, f"{config}: {len(got['pool'])} selections captured for {len(rids)} runners"
    # control: there was a rest candidate to withhold
    assert all(got["catalog"].get(r, 0) >= 1 for r in rids), f"{config}: a catalog without a rest candidate"
    assert all(got["pool"][r] == 0 for r in rids), f"{config}: a rest candidate reached selection"
    assert all(got["selected"][r] != "rest" for r in rids)

    assert has.HARNESS_OFFERS_REST_CANDIDATE is False
    monkeypatch.setattr(has, "HARNESS_OFFERS_REST_CANDIDATE", True)
    with pytest.raises(NotImplementedError, match="open action-space question"):
        _run(world, config)


def test_the_live_matrix_is_the_set_this_test_covers():
    assert LH.live_configs() == [
        "logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction",
        "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
        "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "heuristic", "oracle",
        "type_blind", "logreg-interaction-shared", "ceiling-open", "ceiling-closed",
        "type_blind-ll",   # measured by test_harness_withholds_the_rest_candidate[type_blind-ll]
    ], "replicate_matrix.CONFIGS changed: cover the new configuration"
    from src.simulation.replicate_matrix import MODULES
    assert {m for m, _ in MODULES.values()} | {"tfn_simulation"} == set(SIM_MODULES)
