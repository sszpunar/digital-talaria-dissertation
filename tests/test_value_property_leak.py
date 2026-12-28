"""
test_value_property_leak.py
---------------------------
The value-property leak guard: two inputs identical but for the leaked field must
produce identical features in every arm.

WHY IT RUNS THE SIMULATIONS. Every live configuration (replicate_matrix.CONFIGS,
18 entries, asserted below) is driven through ITS OWN SIMULATION's _run_week
for week 9, with weeks 1-8 of a fixed log preloaded and every trained model
replaced by a deterministic stub (tests/leak_harness.py). A wired caller of
parity_features will sit on that path; the import-closure test
(test_parity_features.py) checks only what parity_features.py imports, and
cannot see what any caller hands the model. Two layers are recorded at
every plan selection: L1, what the simulation hands the recommender; L2,
what reaches the model (feature arrays, TFN's runner context, plan
features, Banister states, safety-gate check-in, anomaly-detector arguments
and result; the heuristic's pool; the oracle's played-week outcomes).

CASE A -- TRUE STATE NEVER REACHES A MODEL (holds today; ordinary tests).
  A1  each simulator constant that BITES (below) mutated in-process with the
      log held fixed. Each case first asserts its own bite -- the log
      regenerated under the mutation differs -- so a constant that stops
      biting FAILS here instead of passing vacuously. A LOG BITE ONLY SHOWS
      THE MUTATION IS LIVE IN-PROCESS (not bound as a default argument). It
      does not show that any TRUE STATE an arm could read differs with the log
      held fixed: for 12 of the 39 it does not (0/12 runners at week 9 day 1: the eight
      adherence-model and week-context constants, rp.KM_PER_MILE,
      gt.FATIGUE_SENSITIVITY_CV, gt.STRENGTH_SPEED_REFERENCE_KMH,
      gt.STRENGTH_SPEED_SLOPE_PER_KMH). Those 12 test only that no arm reads
      the constant, or what it drives, other than through the log. The other
      27 (STATE_MOVING) also assert in-test that the fixed-log state differs,
      so they test a true-state change. A2 is the direct true-state case.
  A2  the true physiological state itself changed with the log held fixed:
      the cohort replayed at another seed, and with every executed duration
      doubled. Bite asserted in-test: the state at week 9 day 1 differs for
      every runner, and the ORACLE, which reads true state by design, moves.
  Every configuration except the oracle must be identical at L1 and L2.

CASE B -- THE HIDDEN TYPE.
  profile_type rotated, log held fixed. WearableSimulator reads profile_type
  (wearable_data.py:523) and the wearable is still handed to TFN; no TFN component reads its recovery, sleep or training-load
  blocks, and the safety gate reads its cumulative_load block only
  (tfn_recommender.gate_device_record). One ORDINARY test per configuration,
  so ANY configuration acquiring the channel turns the suite red.
  Asserted on the WHOLE of L2, including the raw anomaly-detector argument
  list; L1 is not asserted, since the profile itself is handed over.
CASE D1 -- THE DEVICE TRIMP.
  The wearable's training_load.trimp_estimate x1.1, all else fixed. Asserted on the whole of L2, as Case B.

WHY xfail AND NOT A CHARACTERIZATION TEST. A
test asserting "TFN moves" would encode the defect as a specification. A
single all-arms xfail would already be failing and so blind to a second
arm acquiring the channel. Per-configuration strict xfail keeps every
non-holder a live guard and makes the closure fail loudly; raises=
AssertionError stops it absorbing a crash, and bites and null controls
inside the xfail tests call pytest.fail, which the marker does not absorb.
No configuration is marked; the machinery (_per_config) stays
for any channel found open later.

SIMULATOR CONSTANTS THAT DO NOT BITE -- do not add them to A1, they test
nothing (mutated in-process, x1.5 or +1, 12 runners x 20 weeks,
0 of 1,680 log entries changed). gt = ground_truth_physiology,
rp = runner_physiology, am = adherence_model, ih = injury_hazard,
wc = week_context.
  Bound as a DEFAULT ARGUMENT at definition, no function-body read (10):
    gt.FATIGUE_GAIN_TAU_D (also used at module level), gt.CENTRAL_OPTIMUM_AU_PER_DAY,
    rp.PHYSIOLOGY_SEED, ih.CAPACITY_LOADING_SCALE, ih.LAMBDA_DISPERSION,
    ih.LAMBDA_DELTA_PRIOR_INJURY, ih.LAMBDA_RHO, ih.H0_WEEKLY,
    wc.EXOGENOUS_CV, wc.DISRUPTION_RATE
  Default argument AND a function-body read, still no effect (3):
    gt.HERITAGE_REFERENCE_BASELINE_ML_KG_MIN, ih.BETA_A, ih.BETA_C
  Read nowhere in a function body (1): gt.MECHANICAL_REFERENCE_SPEED_MPS
  Read in a function body, no effect on this log (13):
    gt.DIMINISHING_RETURNS_EXPONENT, gt.HERITAGE_GAIN_MAX_ML, gt.MECHANICAL_BEND_MI,
    gt.MECHANICAL_EXCESS_PER_MI2, gt.MECHANICAL_STRESS_EXPONENT,
    gt.MECHANICAL_CYCLES_SPEED_EXPONENT, gt.STRENGTH_HAZARD_RR,
    gt.STRENGTH_HAZARD_WINDOW_D, gt.CROSS_TRAINING_WARRANT_D, gt.RUNNING_WINDOW_D,
    ih.CAPACITY_LOAD_FITNESS, ih.CAPACITY_LOAD_BODY, ih.C_REF_MI
  A constant's true-state change is still covered by A2, which changes the
  state directly rather than through a constant.

CASE P -- THE PARITY SET.
  Every configuration the parity rule binds (all but the heuristic, the oracle and TFN-B)
  carries the parity set in its model input for every runner, and no unbound one does.
  Its parity columns, kept as values by the harness ("P"), move under the log bite and do not move
  when profile_type is rotated (Case B's hidden field) or the true state is replayed at another seed
  (A2's), with the log fixed. Training rows, timing and the one-computation property are
  tests/test_parity_wiring.py's.

NOT COVERED.
  - Reach, not use: models are stubbed, so nothing here says what a trained
    arm does with an input.
  - Training time: the training-data builders are not exercised; a true-state
    or type leak into training rows would not be seen here.
  - The anomaly detector's intermediate values: its arguments and its
    result are recorded, not what it computes in between. It
    receives the device record with its cumulative_load block only, and its
    raw argument list is asserted in Cases B and D1.
  - TFN-no-physio: in replicate_matrix.MODULES but not in CONFIGS, so not run.
  - One read week (9), one log seed (42), one magnitude per mutation;
    data_gen-side constants (wearable, catalog) are not mutated.
  - The arms' FEATURE FUNCTIONS under profile_type alone, with the wearable
    held fixed, are tests/test_profile_type_property.py's job, not this one.
"""

import copy
import dataclasses
import importlib
import types

import pytest

from tests import leak_harness as LH
from tests.property_check_harness import CALENDAR_DATE, fixed_calendar


@pytest.fixture(scope="module", autouse=True)
def _held_calendar():
    """Every wearable record and check-in this
    module builds, when its caller passes no date, carries CALENDAR_DATE, not the day the process runs.
    Its Case D1 control compares wearables generated by separate calls; its harness runs
    hold the date in leak_harness.Harness.run."""
    with fixed_calendar():
        yield


def test_the_calendar_is_held_in_this_module(test_cohort):   # fails without _held_calendar
    with LH.moved_clock(1):
        assert LH.calendar_seen(test_cohort[0]) == (CALENDAR_DATE, (CALENDAR_DATE.isoformat(),) * 3)


LIVE_CONFIGS = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "xgb-fixed", "logreg-interaction",
                "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA", "TFN-B",
                "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate", "heuristic", "oracle",
                "type_blind", "logreg-interaction-shared",
                "ceiling-open", "ceiling-closed",
                "type_blind-ll"]
N_CASE_A = 4            # Case A sample: test cohort 1,100,000-1,100,003
N_CASE_BD = 12          # Cases B and D1: the 12 runners 1,100,000-1,100,011

# Configurations measured as holding each channel, carried as strict xfail; none holds one, so each is a live
# guard. Add a configuration here only on a MEASUREMENT that it holds a channel, never to quiet a failure.
B_HOLDERS: set = set()
D1_HOLDERS: set = set()

# (module in src.simulation, constant, mutated value); entries changed of 1,680
BITING = [
    ("ground_truth_physiology", "TAU_RISE_D", 7.5),                              # 1605
    ("ground_truth_physiology", "TAU_FITNESS_MEAN_D", 63.75),                    # 1621
    ("ground_truth_physiology", "TAU_FITNESS_SD_D", 22.5),                       # 408
    ("ground_truth_physiology", "TAU_FATIGUE_MEAN_D", 21.75),                    # 1627
    ("ground_truth_physiology", "TAU_FATIGUE_SD_D", 16.5),                       # 1539
    ("ground_truth_physiology", "FATIGUE_GAIN_CV", 0.43499999999999994),         # 1544
    ("ground_truth_physiology", "HIGH_CHANNEL_TIME_SCALE", 0.75),                # 1099
    ("ground_truth_physiology", "HERITAGE_GAIN_MEAN_ML", 576.0),                 # 1627
    ("ground_truth_physiology", "HERITAGE_GAIN_SD_ML", 303.0),                   # 406
    ("ground_truth_physiology", "HERITAGE_GAIN_FLOOR_ML", 150.0),                # 274
    ("ground_truth_physiology", "HERITAGE_REFERENCE_MASS_KG", 112.5),            # 1632
    ("ground_truth_physiology", "HERITAGE_PROTOCOL_WEEKS", 21),                  # 1539
    ("ground_truth_physiology", "HERITAGE_PROTOCOL_RAMP_WEEKS", 15),             # 1511
    ("ground_truth_physiology", "FATIGUE_SENSITIVITY_CV", 0.44999999999999996),  # 1607
    ("ground_truth_physiology", "INTENSITY_TOLERANCE_CV", 0.44999999999999996),  # 942
    ("ground_truth_physiology", "INTENSITY_TOLERANCE_FITNESS_SHARE", 0.75),      # 1014
    ("ground_truth_physiology", "STRENGTH_SATURATION_SESSIONS", 3.0),            # 785
    ("ground_truth_physiology", "STRENGTH_FREQUENCY_WINDOW_D", 42.0),            # 1384
    ("ground_truth_physiology", "STRENGTH_SPEED_REFERENCE_KMH", 18.0),           # 670
    ("ground_truth_physiology", "STRENGTH_SPEED_SLOPE_PER_KMH", 0.07500000000000001),  # 479
    ("ground_truth_physiology", "STRENGTH_ECONOMY_COST_TAU_H", 21.626840307594804),    # 311
    ("ground_truth_physiology", "STRENGTH_ECONOMY_COST_AMPLITUDE", 0.04180098507025328),  # 139
    ("ground_truth_physiology", "STRENGTH_NEUROMUSCULAR_AMPLITUDE", 1.5),        # 468
    ("ground_truth_physiology", "STRENGTH_NEUROMUSCULAR_TAU_H", 36.0),           # 578
    ("ground_truth_physiology", "NEUROMUSCULAR_FATIGUE_WEIGHT", 0.03),           # 468
    ("ground_truth_physiology", "STRENGTH_HABITUATION_FLOOR", 0.44999999999999996),  # 77
    ("ground_truth_physiology", "STRENGTH_HABITUATION_SCALE_SESSIONS", 3.0),     # 106
    ("ground_truth_physiology", "STRENGTH_HABITUATION_DECAY_D", 10.5),           # 165
    ("ground_truth_physiology", "VOLUME_ECONOMY_SLOPE", 0.0015),                 # 1513
    ("ground_truth_physiology", "KM_PER_MILE", 2.414016),                        # 1513
    ("runner_physiology", "KM_PER_MILE", 2.414016),                              # 726
    # SKIP_RATE x1.5 changes 0/560 entries of the 4-runner log and 429/6720 of the 48-runner sample, so
    # the control bites through wide_world (x0.5: 75/560; x2: 117/560). ADHERENCE_SEED and FATIGUE_EXECUTION_GAIN:
    # 537/560 and 335/560.
    ("adherence_model", "SKIP_RATE", 0.0075),                                    # 0/560; 429/6720
    ("adherence_model", "ADHERENCE_SEED", 43),                                   # 1659
    ("adherence_model", "FATIGUE_EXECUTION_GAIN", 0.75),                         # 1628
    ("adherence_model", "RPE_DRIFT_PER_HOUR", 0.75),                             # 105
    ("week_context", "WEEK_CONTEXT_SEED", 1),                                    # 1676
    # The pace stream. It moves the logged running time, and a minute-rounder's logged distance, and through that
    # distance a minute-rounder's live true state. It is not STATE_MOVING, which is defined on the
    # fixed-log state: leak_harness.replay_physiology rebuilds that from the logged distance by
    # executed_duration_min, reading no observed performance. It tests that no arm reads the pace draw, or the
    # observed performance it drives, other than through the log.
    ("runner_physiology", "PACE_SEED", 5559606655155964396),
    # Make-up
    # load's two constants, at x1.5. MAKEUP_RATE 0.25 -> 0.375 changes 0/560 entries of the 4-runner log and
    # 1040/6720 of the 48-runner sample, so the control bites through wide_world, as SKIP_RATE's row does (x0.5:
    # 168/560; x2: 80/560). MAKEUP_FRACTION 0.5 -> 0.75 changes 191/560 (x0.5: 212/560; x2: 213/560).
    # Neither moves the fixed-log true state (the replay reads the
    # logged distance), so neither is STATE_MOVING.
    ("adherence_model", "MAKEUP_RATE", 0.375),                                   # 0/560; 1040/6720
    ("adherence_model", "MAKEUP_FRACTION", 0.75),                                # 191/560
    # The overrun habit's three constants. OVERRUN_RATE 0.10 -> 0.15 changes 171/560 entries (x0.5: 173/560; x2:
    # 235/560); OVERRUN_SIZE x1.5 changes 212/560 (x0.5: 208/560; x2: 225/560). OVERRUN_MAX_MULTIPLE at x1.5 (3.0)
    # changes 0/560 and 0/6720, as derived: at the headline size a run reaches at most 1.5 x 1.05 x its plan + 0.005
    # mi, so a bound of 2 or more binds only below a 0.0118-mile plan, and none exists (x2, 4.0: 0/560). The row is
    # taken at 1.2, which binds at the headline size and changes 182/560 (1.0: 213/560).
    # None moves the fixed-log true state (the replay reads the
    # logged distance), so none is STATE_MOVING.
    ("adherence_model", "OVERRUN_RATE", 0.15000000000000002),                    # 171/560
    ("adherence_model", "OVERRUN_SIZE", (0.15000000000000002, 0.75)),            # 212/560
    ("adherence_model", "OVERRUN_MAX_MULTIPLE", 1.2),                            # 182/560
]

# The 27 whose fixed-log true state at week 9 day 1 differs on this test's 4 runners. The other 12 change the
# log, not the fixed-log state.
STATE_MOVING = {
    "ground_truth_physiology." + n for n in (
        "TAU_RISE_D", "TAU_FITNESS_MEAN_D", "TAU_FITNESS_SD_D", "TAU_FATIGUE_MEAN_D", "TAU_FATIGUE_SD_D",
        "FATIGUE_GAIN_CV", "HIGH_CHANNEL_TIME_SCALE", "HERITAGE_GAIN_MEAN_ML", "HERITAGE_GAIN_SD_ML",
        "HERITAGE_GAIN_FLOOR_ML", "HERITAGE_REFERENCE_MASS_KG", "HERITAGE_PROTOCOL_WEEKS",
        "HERITAGE_PROTOCOL_RAMP_WEEKS", "INTENSITY_TOLERANCE_CV", "INTENSITY_TOLERANCE_FITNESS_SHARE",
        "STRENGTH_SATURATION_SESSIONS", "STRENGTH_FREQUENCY_WINDOW_D", "NEUROMUSCULAR_FATIGUE_WEIGHT",
        "VOLUME_ECONOMY_SLOPE", "STRENGTH_ECONOMY_COST_TAU_H", "STRENGTH_ECONOMY_COST_AMPLITUDE", "STRENGTH_NEUROMUSCULAR_AMPLITUDE",
        "STRENGTH_NEUROMUSCULAR_TAU_H", "STRENGTH_HABITUATION_FLOOR", "STRENGTH_HABITUATION_SCALE_SESSIONS",
        "STRENGTH_HABITUATION_DECAY_D", "KM_PER_MILE")}

# Rung 3 decides by rollouts forked from the runner's true state, by design (its docstring),
# as the oracle reads it; it is held out with the oracle.
TRUE_STATE_READERS = ("oracle", "ceiling-closed")
NON_ORACLE = [c for c in LIVE_CONFIGS if c not in TRUE_STATE_READERS]


def _require(cond, msg):
    """A control that must hold for the property to mean anything. Not absorbed by xfail(raises=AssertionError)."""
    if not cond:
        pytest.fail("CONTROL FAILED (the property below it would be vacuous): " + msg)


@pytest.fixture(scope="module")
def world(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:N_CASE_BD]))
    d = str(tmp_path_factory.mktemp("leak_H"))
    H = LH.gen_logs(P, d)
    A = LH.Harness(P, P, d)
    P4 = P[:N_CASE_A]
    H4 = {p.runner_id: H[p.runner_id] for p in P4}
    # Every base run is taken HERE, before any test mutates anything. Computed lazily, the first test to
    # ask for a base would compute it inside its own mutation and compare mutated with mutated (and a
    # case selected alone would pass with a planted leak).
    b12 = {c: A.run(c, P, H) for c in LIVE_CONFIGS}
    b4 = {c: A.run(c, P4, H4) for c in LIVE_CONFIGS}
    ph4 = LH.replay_physiology(P4, H4)
    state4 = {p.runner_id: ph4.of(p).state(LH.READ_WEEK, 1) for p in P4}
    return types.SimpleNamespace(P=P, H=H, A=A, P4=P4, H4=H4, base=b12.__getitem__, base4=b4.__getitem__,
                                 state4=state4)


def _quiet_diff(a, b):
    d = LH.diff_runs(a, b)
    return d["L1"][0], d["L2"][0], d


# ------------------------------------------------------------------ scope and controls
def test_the_live_matrix_is_the_set_this_test_covers():
    assert LH.live_configs() == LIVE_CONFIGS, (
        "replicate_matrix.CONFIGS changed: add the new configuration to this test's cases")
    assert B_HOLDERS <= set(LIVE_CONFIGS) and D1_HOLDERS <= set(LIVE_CONFIGS)


def test_null_control_and_bites_on_both_samples(world):
    """Deep copies give identical captures; every configuration can move (profile or log bite)."""
    for P, H, base in ((world.P4, world.H4, world.base4), (world.P, world.H, world.base)):
        k1P, k2H = LH.bump_baseline(P), LH.bump_newest_duration(H)
        for c in LIVE_CONFIGS:
            l1, l2, d = _quiet_diff(base(c), world.A.run(c, copy.deepcopy(P), copy.deepcopy(H)))
            assert (l1, l2) == (0, 0), f"{c}: null control differs on {len(P)} runners: {d}"
            m1 = LH.diff_runs(base(c), world.A.run(c, k1P, H))["L2"][0]
            m2 = LH.diff_runs(base(c), world.A.run(c, P, k2H))["L2"][0]
            assert m1 or m2, f"{c}: neither the profile nor the log bite moves its model input on {len(P)} runners"


# ------------------------------------------------------------------ Case A
@pytest.fixture(scope="module")
def wide_world(test_cohort, tmp_path_factory):
    """The 48-runner log sample the bite control falls back on."""
    P = copy.deepcopy(list(test_cohort[:48]))
    return types.SimpleNamespace(P=P, H=LH.gen_logs(P, str(tmp_path_factory.mktemp("leak_wide"))))


@pytest.mark.parametrize("module,name,mutated", BITING, ids=[f"{m}.{n}" for m, n, _ in BITING])
def test_a_simulator_constant_never_reaches_a_model(world, wide_world, tmp_path, module, name, mutated):
    m = importlib.import_module(f"src.simulation.{module}")
    original = getattr(m, name)
    setattr(m, name, mutated)
    try:
        # A constant that acts only on the
        # skip draw or only on the fatigue factor (the strength and neuromuscular
        # constants) changes no entry of this 4-runner log. Where the log bite is
        # zero, a STATE_MOVING constant's fixed-log state bite counts, and any other constant must bite the log of
        # the 48-runner sample (wide_world). The property itself is still read on this sample with
        # the log held fixed.
        L = LH.gen_logs(world.P4, str(tmp_path))
        nd, n = LH.log_diff(world.H4, L)
        n_state = 0
        if f"{module}.{name}" in STATE_MOVING:
            ph = LH.replay_physiology(world.P4, world.H4)
            n_state = sum(LH.digest(world.state4[p.runner_id]) != LH.digest(ph.of(p).state(LH.READ_WEEK, 1))
                          for p in world.P4)
            _require(n_state > 0, f"{module}.{name} no longer changes the fixed-log true state: move it out "
                                  f"of STATE_MOVING (it then tests only direct reads of the constant)")
        nd_wide = n_wide = 0
        if nd == 0 and n_state == 0:
            wide = tmp_path / "wide"
            wide.mkdir()
            nd_wide, n_wide = LH.log_diff(wide_world.H, LH.gen_logs(wide_world.P, str(wide)))
        _require(nd > 0 or n_state > 0 or nd_wide > 0,
                 f"{module}.{name} -> {mutated!r} changes 0/{n} log entries on this sample, no fixed-log state, "
                 f"and 0/{n_wide} entries on the 48-runner sample: it does not bite, so its invariance would be a "
                 f"derivation")
        moved = {}
        for c in NON_ORACLE:
            l1, l2, d = _quiet_diff(world.base4(c), world.A.run(c, world.P4, world.H4))
            if l1 or l2:
                moved[c] = d
    finally:
        setattr(m, name, original)
    assert getattr(m, name) == original
    assert not moved, f"{module}.{name} reaches a model with the log held fixed: {moved}"


@pytest.mark.parametrize("variant", ["seed+1", "duration_x2"])
def test_a_true_state_never_reaches_a_model(world, variant):
    from src.simulation import runner_physiology as rp
    kw = dict(seed=rp.PHYSIOLOGY_SEED + 1) if variant == "seed+1" else dict(duration_mult=2.0)
    base_ph = LH.replay_physiology(world.P4, world.H4)
    ph = LH.replay_physiology(world.P4, world.H4, **kw)
    n_state = sum(LH.digest(base_ph.of(p).state(LH.READ_WEEK, 1)) != LH.digest(ph.of(p).state(LH.READ_WEEK, 1))
                  for p in world.P4)
    _require(n_state == len(world.P4), f"true state differs for only {n_state}/{len(world.P4)} runners")
    oracle = LH.diff_runs(world.base4("oracle"),
                          world.A.run("oracle", world.P4, world.H4,
                                      physiology=LH.replay_physiology(world.P4, world.H4, **kw)))
    _require(oracle["L2"][0] > 0, "the oracle, which reads true state by design, did not move: "
                                  "the harness is not seeing true state at all")
    moved = {}
    for c in NON_ORACLE:
        l1, l2, d = _quiet_diff(world.base4(c),
                                world.A.run(c, world.P4, world.H4,
                                            physiology=LH.replay_physiology(world.P4, world.H4, **kw)))
        if l1 or l2:
            moved[c] = d
    assert not moved, f"true state ({variant}) reaches a model with the log held fixed: {moved}"


# ------------------------------------------------------------------ Cases B and D1
def _per_config(holders, defect):
    return [pytest.param(c, marks=pytest.mark.xfail(
                strict=True, raises=AssertionError,
                reason=f"{defect}: the channel is open "
                       f"in {c}. When this XPASSes the channel is closed: remove the marker."))
            if c in holders else c for c in NON_ORACLE]


def _controls_12(world, c):
    l1, l2, _ = _quiet_diff(world.base(c), world.A.run(c, copy.deepcopy(world.P), copy.deepcopy(world.H)))
    _require((l1, l2) == (0, 0), f"{c}: null control differs")
    m1 = LH.diff_runs(world.base(c), world.A.run(c, LH.bump_baseline(world.P), world.H))["L2"][0]
    m2 = LH.diff_runs(world.base(c), world.A.run(c, world.P, LH.bump_newest_duration(world.H)))["L2"][0]
    _require(m1 or m2, f"{c}: no bite moves its model input")


@pytest.mark.parametrize("config", _per_config(B_HOLDERS, "the hidden profile type"))
def test_b_the_hidden_type_reaches_no_model(world, config):
    from src.data_gen.wearable_data import WearableSimulator
    _controls_12(world, config)
    Ps = LH.swap_types(world.P)
    n_w = sum(LH.digest(WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1))
              != LH.digest(WearableSimulator.generate(q, week_number=LH.READ_WEEK, day_number=1))
              for p, q in zip(world.P, Ps))
    _require(n_w > 0, "the profile_type swap no longer moves the wearable. If the channel was closed AT THE SOURCE "
                      "(the wearable stopped reading profile_type), Case B tests nothing and must be reworked")
    n, recs = LH.moved_l2(world.base(config), world.A.run(config, Ps, world.H))
    assert n == 0, f"{config}: profile_type reaches the model for {n}/{len(world.P)} runners via {recs}"


@pytest.mark.parametrize("config", _per_config(D1_HOLDERS, "the device TRIMP"))
def test_the_device_trimp_reaches_no_model(world, config):
    from src.data_gen.wearable_data import WearableSimulator
    _controls_12(world, config)
    # The control is on the PERTURBATION (the device field moves), not on the channel (the Banister
    # state moves): a control on the channel would fail when D1 is repaired, instead of XPASSing.
    n_w = 0
    for p in world.P:
        w = WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1)
        with LH.wearable_trimp(1.1):
            w2 = WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1)
        n_w += (w.training_load.trimp_estimate != w2.training_load.trimp_estimate
                and LH.digest(dataclasses.replace(w2, training_load=w.training_load)) == LH.digest(w))
    _require(n_w > 0, "the perturbation changes no wearable's trimp_estimate alone: Case D1 would test nothing")
    with LH.wearable_trimp(1.1):
        run = world.A.run(config, world.P, world.H)
    n, recs = LH.moved_l2(world.base(config), run)
    assert n == 0, f"{config}: the device trimp reaches the model for {n}/{len(world.P)} runners via {recs}"


# ------------------------------------------------------------------ Case P
PARITY_UNBOUND = {"heuristic", "oracle", "TFN-B"}   # references and the scorer-less floor
# The two history-free fixed-class members read no history at selection, so the parity rule does
# not bind them. Here their zero parity capture holds by the stub's record name; that their inputs carry no
# parity columns is tested in tests/test_xgb_fixed.py and tests/test_logreg_interaction.py.
PARITY_UNBOUND |= {"xgb-fixed", "logreg-interaction"}
# type_blind is a reference (its pick reads the week's ranking and the pool only), and the side
# variant selects with the interaction arm's code
PARITY_UNBOUND |= {"type_blind", "logreg-interaction-shared"}
PARITY_UNBOUND |= {"ceiling-open", "ceiling-closed"}   # references, as the oracle
PARITY_UNBOUND |= {"type_blind-ll"}   # type_blind's driver; its pick reads the week's ranking and the pool only
PARITY_BOUND = [c for c in LIVE_CONFIGS if c not in PARITY_UNBOUND]


def _parity(run):
    return {rid: LH.digest(v["P"]) for rid, v in run.items()}


def test_p_the_parity_set_reaches_exactly_the_bound_configurations(world):
    for c in LIVE_CONFIGS:
        n = sum(bool(v["P"]) for v in world.base(c).values())
        if c in PARITY_UNBOUND:
            assert n == 0, f"{c}: parity columns captured in a configuration the rule does not bind"
        else:
            assert n == len(world.P), f"{c}: the parity set reaches the model for {n}/{len(world.P)} runners"


@pytest.mark.parametrize("config", PARITY_BOUND)
def test_p_no_hidden_field_moves_the_parity_set(world, config):
    from src.simulation import runner_physiology as rp
    base = _parity(world.base(config))
    bitten = _parity(world.A.run(config, world.P, LH.bump_newest_duration(world.H)))
    _require(sum(base[r] != bitten[r] for r in base) > 0, f"{config}: the log bite moves no runner's parity set")
    swapped = _parity(world.A.run(config, LH.swap_types(world.P), world.H))
    assert swapped == base, f"{config}: profile_type moves the parity set with the log fixed"
    ph = LH.replay_physiology(world.P4, world.H4, seed=rp.PHYSIOLOGY_SEED + 1)
    state = _parity(world.A.run(config, world.P4, world.H4, physiology=ph))
    assert state == _parity(world.base4(config)), f"{config}: true state moves the parity set with the log fixed"


def test_no_device_field_outside_the_gate_view_reaches_a_model(world):
    """What it guards:
    no field of the device record outside the safety gate's view -- tfn_recommender.gate_device_record, the
    cumulative_load block, i.e. the device ACWR -- reaches any model input. Every
    non-oracle configuration is run with the device record reduced to that view and must give exactly its
    base run's L2. Cases B and D1 perturb only the type-conditioned fields and the TRIMP; this covers every
    other field outside the gate's view. Bite: with gate_device_record planted as the
    identity, the TFN-family configurations move."""
    from src.data_gen.wearable_data import WearableSimulator
    from src.models.tfn.tfn_recommender import gate_device_record
    n_w = sum(LH.digest(gate_device_record(w)) != LH.digest(w)
              for w in (WearableSimulator.generate(p, week_number=LH.READ_WEEK, day_number=1) for p in world.P))
    _require(n_w == len(world.P), f"the gate's view changes the device record for only {n_w}/{len(world.P)} "
                                  f"runners: the reduction would test nothing")
    moved = {}
    with LH.wearable_gate_view():
        for c in NON_ORACLE:
            n, recs = LH.moved_l2(world.base(c), world.A.run(c, world.P, world.H))
            if n:
                moved[c] = (n, recs)
    assert not moved, f"a device field outside the safety gate's view reaches a model input: {moved}"
