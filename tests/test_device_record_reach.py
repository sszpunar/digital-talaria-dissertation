"""
test_device_record_reach.py
---------------------------
The device record's VALUES,
not its presence: every float of the recovery, sleep and training_load blocks
and every non-ACWR float of cumulative_load scaled x0.9, the device ACWR held
fixed (leak_harness.scale_device_values). A reader that tolerates None passes
the existing removal test (test_value_property_leak's gate-view test) and fails
this one: two inputs identical but for the leaked field must
produce identical features in every arm.

WHAT IS ASSERTED, per live configuration (replicate_matrix.CONFIGS, 18), at
read week 9 on 12 runners, through each configuration's own _run_week with the
models stubbed (tests/leak_harness.py):
  L2   every model input identical to the base run, EXCEPT the anomaly
       detector's raw argument list ("gate: anomaly-detector arguments"),
       which carries the gate's view of the record whole -- cumulative_load
       includes hrv_trend_7d and resting_hr_trend_7d -- and is therefore
       HANDED the perturbed values. Handed is not read: the detector's
       RESULT and the contraindication check-in ARE asserted identical.
  SEL  the plan the simulation records as selected (ActionAudit.record_selection,
       captured by leak_harness.selections) identical to the base run.
EXPECTED NOT TO DIFFER, the oracle included:
  oracle  plays every candidate through run_day WITH the record. run_day does
          not pass the record on to the simulated runner's adherence, so its
          played-week outcomes and its selection are asserted IDENTICAL under
          x0.9 and x0.5
          (test_oracle_does_not_move_through_the_simulated_runner).
L1 is not asserted: the record is handed at the select boundary to 13
configurations (the TFN family, heuristic, oracle), so L1 moves by construction.

CONTROLS (not absorbed by any marker): the null control (a repeat run is
identical at L1, L2 and SEL); the perturbation control (the record changes for
every runner and its ACWR for none); the SEL control (with the device ACWR set
to 2.0, above ContraindicationEngine.ACWR_DANGER_THRESHOLD, the gate rests and
SEL moves for at least one runner in TFN) -- without it a SEL leg reading 0
could be a capture that sees nothing.

The harness's TFN family carries the study's gate, as every
study driver builds it (tfn_recommender.STUDY_LOAD_RATIO_RULES_ACT): it reads no
device block and its three load-ratio rules are dormant. So the anomaly
detector's raw argument list is not handed the perturbed values (the drop
below is kept and is inert), and the SEL control runs through the PRODUCT's
gate (leak_harness.load_ratio_rules), the only gate the device ACWR can reach.
Also asserted: in a study run the device ACWR at 2.0 reaches no model input, the raw
detector arguments included, and moves no selection, in every live
configuration, the oracle included (the fabricated signal has no reader). Its
control is the SEL control: the same perturbation, through the product's gate,
moves TFN's selection.

NOT COVERED: reach, not use (models stubbed); training time; one read week;
TFN-no-physio (not in CONFIGS). The generator side -- that the same
perturbation moves executed load in every arm's simulated runner -- is not
asserted here.
"""

import copy
import dataclasses
import types

import pytest

from tests import leak_harness as LH
from src.models.tfn import tfn_recommender as tfr
from src.simulation import oracle_simulation as osim

N_RUNNERS = 12
LIVE_CONFIGS = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction",
                "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
                "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "heuristic", "oracle",
                "type_blind", "logreg-interaction-shared",
                "ceiling-open", "ceiling-closed",
                "type_blind-ll"]
HANDED_NOT_READ = (LH.RAW_DETECTOR_ARGS,)
ORACLE_OUTCOMES = "oracle: played-week outcomes (reads true state)"


def _values(w):
    return LH.scale_device_values(w, 0.9)


def _acwr_2(w):
    if w is None or w.cumulative_load is None:
        return w
    return dataclasses.replace(w, cumulative_load=dataclasses.replace(w.cumulative_load, acwr=2.0))


def _require(cond, msg):
    if not cond:
        pytest.fail("CONTROL FAILED (the property below it would be vacuous): " + msg)


def _run(world, config, mapping=None):
    ctx = LH.wearable_mapped(mapping) if mapping else _null()
    with ctx, LH.selections() as sel:
        caps = world.A.run(config, world.P, world.H)
    return caps, dict(sel)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_RUNNERS]))
    d = str(tmp_path_factory.mktemp("reach_H"))
    H = LH.gen_logs(P, d)
    A = LH.Harness(P, P, d)
    w = types.SimpleNamespace(P=P, H=H, A=A)
    # Every base run is taken HERE, before any test perturbs anything (test_value_property_leak's lesson).
    w.base = {c: _run(w, c) for c in LIVE_CONFIGS}
    return w


def test_the_live_matrix_is_the_set_this_test_covers():
    assert LH.live_configs() == LIVE_CONFIGS, "replicate_matrix.CONFIGS changed: cover the new configuration"


def test_controls(world):
    from src.data_gen.wearable_data import WearableSimulator
    n_rec = n_acwr = 0
    for p in world.P:
        w = WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1)
        v = _values(w)
        n_rec += LH.digest(v) != LH.digest(w)
        n_acwr += v.cumulative_load.acwr != w.cumulative_load.acwr
    _require(n_rec == len(world.P), f"the perturbation changes the record for only {n_rec}/{len(world.P)} runners")
    _require(n_acwr == 0, f"the perturbation moved the device ACWR for {n_acwr} runners: it must not")
    for c in LIVE_CONFIGS:
        caps, sel = _run(world, c)
        bc, bs = world.base[c]
        _require(len(sel) == len(world.P), f"{c}: {len(sel)} selections captured for {len(world.P)} runners")
        d = LH.diff_runs(bc, caps)
        _require((d["L1"][0], d["L2"][0]) == (0, 0) and sel == bs, f"{c}: the null control differs: {d}")
    n_2 = 0
    for p in world.P:
        w = WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1)
        n_2 += _acwr_2(w).cumulative_load.acwr != w.cumulative_load.acwr
    _require(n_2 == len(world.P), f"the ACWR perturbation moves the device ACWR for only {n_2}/{len(world.P)} runners")
    # Through the PRODUCT's gate (the harness carries the study's), against a product-gate base run
    with LH.load_ratio_rules(world.A.rec["TFN"], True):
        _, base_sel = _run(world, "TFN")
        caps, sel = _run(world, "TFN", _acwr_2)
    moved = sum(sel[r] != base_sel[r] for r in sel)
    _require(moved > 0, "the device ACWR at 2.0 moves no TFN selection through the product's gate: the SEL capture "
                        "is not shown to see a gate-driven change")


@pytest.mark.parametrize("config", LIVE_CONFIGS)
def test_the_device_acwr_reaches_no_model_and_no_selection_in_a_study_run(world, config):
    """The fabricated device ACWR has no reader in a study run. Every input recorded
    at L2, the anomaly detector's raw arguments included, and every selection are identical to the base run with
    the device ACWR at 2.0 for every runner. Control: test_controls (the perturbation moves every runner's ACWR,
    and through the product's gate it moves TFN's selection)."""
    caps, sel = _run(world, config, _acwr_2)
    bc, bs = world.base[config]
    n, recs = LH.moved_l2(bc, caps)
    assert n == 0, f"{config}: the device ACWR reaches a model input for {n}/{len(world.P)} runners via {recs}"
    moved = sorted(r for r in sel if sel[r] != bs.get(r))
    assert not moved, f"{config}: the device ACWR moves the selection for {len(moved)}/{len(world.P)} runners"


@pytest.mark.parametrize("config", [c for c in LIVE_CONFIGS if c != "oracle"])
def test_device_values_outside_the_acwr_reach_no_model_and_no_selection(world, config):
    caps, sel = _run(world, config, _values)
    bc, bs = world.base[config]
    n, recs = LH.moved_l2(bc, caps, drop=HANDED_NOT_READ)
    assert n == 0, f"{config}: a non-ACWR device value reaches a model input for {n}/{len(world.P)} runners via {recs}"
    moved = sorted(r for r in sel if sel[r] != bs.get(r))
    assert not moved, f"{config}: a non-ACWR device value moves the selection for {len(moved)}/{len(world.P)} runners"


def _values_control(w):
    return LH.scale_device_values(w, 0.5)


def test_oracle_does_not_move_through_the_simulated_runner(world):
    # The device does not feed the
    # simulated runner's adherence (run_day does not pass the record on), so
    # the oracle's played-week outcomes are asserted IDENTICAL under x0.9 and x0.5, as every other configuration's
    # inputs are, and its selection with them. The bite is carried by the perturbation control
    # (the record changes for every runner) and the SEL control (ACWR 2.0 moves TFN's gate).
    bc, bs = world.base["oracle"]
    for perturb in (_values, _values_control):
        caps, sel = _run(world, "oracle", perturb)
        n, recs = LH.moved_l2(bc, caps)
        assert n == 0, (f"{perturb.__name__}: the device values reach the oracle for {n}/{len(world.P)} runners via "
                        f"{recs} ({ORACLE_OUTCOMES!r} is the simulated runner's route)")
        moved = sorted(r for r in sel if sel[r] != bs.get(r))
        assert not moved, f"{perturb.__name__}: the device values move the oracle's selection for {moved}"
