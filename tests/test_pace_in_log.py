"""
Pace in the training log.

The generator logs a running session's true time: its intake-pace minutes over the runner's observed performance that
day (PhysiologyReading.performance_observed, on the pace stream). The dose stays today's minutes. The tests are:

  L1  a responsiveness twin changes logged pace; every other logged field and the true state are unchanged
      against the generator with the logged time put back to the dose minutes.
      The one declared exception: a minute-rounder's distance follows the watch time.
  L2  the logged duration is a function of (VDOT, type, distance, performance_observed) only.
  L3  the pace draw is the same for one runner-day under two plans; noise_cv = 0 changes no other draw.
  L4  pace_change_14d is invariant to scaling every logged pace by k > 0, so no pace constant reaches it.
  Reach  changing only logged pace moves the pace_change_14d parity column of every bound arm, and the model input of
      no fixed member, the heuristic or TFN-B. TFN-no-physio, a reader the harness has no configuration for, is checked
      through its own context builder: changing only logged pace moves its context at the parity block's pace index
      alone, for exactly the runners whose pace column moves. The oracle, a non-reader: changing only the plan-makers'
      log moves neither its model input (its played-week outcomes) nor its selection.
"""
from __future__ import annotations

import copy
import dataclasses
import types

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.data_gen.plan_catalog import build_plan_catalog
from src.data_gen.training_load import ZONE_OF_ACTIVITY, runner_vdot, session_duration_min
from src.data_gen.wearable_data import WearableSimulator
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp
from src.simulation.race_day import RACE_DAY
from tests import leak_harness as LH
from tests.tfn import graph_fixture as gf   # TFN-no-physio's graph block, stood in

N = 12          # runners of the declared test cohort used by the generator-side tests
WEEKS = 20
E_RUNS = frozenset(a for a, z in ZONE_OF_ACTIVITY.items() if z == "E" and a in rp.RUN_ACTIVITIES)
PACE = pf.FEATURE_NAMES.index("pace_change_14d")


def _rounder(p) -> bool:
    return am.execution_traits(p.runner_id)[1] == "min"


def _block(p, phys, plan_scale=1.0):
    """The catalog plan through run_day, as the training-log generators call it; per day the run_day tuple."""
    days = []
    for w in range(1, WEEKS + 1):
        wearable = WearableSimulator.generate(p, week_number=w, day_number=1)
        for d in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p):
            a = d["prescribed_activity_type"]
            out = am.run_day(runner_physiology=phys, profile=p, activity_type=a,
                             prescribed_distance_mi=d["prescribed_distance_mi"] * plan_scale,
                             prescribed_duration_min=d["prescribed_duration_min"],
                             prescribed_rpe_target=d["prescribed_rpe_target"],
                             week_number=w, day_number=d["day_number"], wearable=wearable)
            days.append((w, d["day_number"], a) + tuple(out))
    return days


def _state(phys):
    return dataclasses.astuple(phys._tracker.state_at(float(RACE_DAY)))


def _pace(day):
    w, d, a, dist, dur, rpe, status, score = day
    return dur / dist if a in rp.RUN_ACTIVITIES and status in ("full", "partial") and dist > 0 else None


# ---------------------------------------------------------------- the reading
def test_the_reading_carries_the_observed_performance(test_cohort):
    p = test_cohort[0]
    phys = rp.SimulatedPhysiology.for_profile(p)
    assert phys.runner_id == p.runner_id
    for (w, d, a) in ((1, 2, "easy_run"), (9, 4, "tempo_run"), (14, 6, "long_run")):
        r = phys.reading(w, d, a)
        s = phys.state(w, d, a)
        assert r.performance_observed == gt.observe_performance(s, phys.params, rp.pace_rng(p.runner_id, w, d))
        assert r.performance_observed != s.performance      # the noise is live (noise_cv > 0 by draw)


def test_a_physiology_without_a_runner_id_refuses_to_read(test_cohort):
    base = rp.SimulatedPhysiology.for_profile(test_cohort[0])
    unkeyed = rp.SimulatedPhysiology(base.params, base._vdot)
    with pytest.raises(ValueError, match="runner_id"):
        unkeyed.reading(1, 1, "easy_run")


def test_the_logged_pace_is_derived_from_time_and_distance(tmp_path, test_cohort):
    H = LH.gen_logs(copy.deepcopy(list(test_cohort[:2])), str(tmp_path))
    n = 0
    for es in H.values():
        for e in es:
            v = e.actual_pace_min_per_mi
            if e.prescribed_activity_type in rp.RUN_ACTIVITIES and e.adherence_status in ("full", "partial") \
                    and e.actual_distance_mi > 0:
                assert v == e.actual_duration_min / e.actual_distance_mi
                n += 1
            else:
                assert v is None
    assert n > 0


# ---------------------------------------------------------------- L1
def test_l1_a_responsiveness_twin_changes_logged_pace(test_cohort):
    """A responsiveness twin changes logged pace only."""
    moved = 0
    for p in test_cohort[:N]:
        ref = rp.SimulatedPhysiology.for_profile(p)
        # The twin takes the profile's training age, as for_profile passes it to its reference, so the two differ in
        # responsiveness only.
        twin = rp.SimulatedPhysiology(dataclasses.replace(ref.params, responsiveness=ref.params.responsiveness * 1.5),
                                      ref._vdot, ref._tracker.baseline_weekly_km, ref.world, runner_id=p.runner_id,
                                      training_age_years=p.training_age_years)
        a, b = _block(p, ref), _block(p, twin)
        moved += [_pace(x) for x in a] != [_pace(x) for x in b]
    assert moved == N, f"the twin's logged pace differs for {moved}/{N} runners"


def test_l1_only_the_logged_time_moves_on_the_block(test_cohort, monkeypatch):
    """Against the dose-time generator: a non-rounder changes only its logged duration, and no true state moves."""
    built = {p.runner_id: _block(p, phys := rp.SimulatedPhysiology.for_profile(p)) + [_state(phys)]
             for p in test_cohort[:N]}
    with monkeypatch.context() as mp:
        mp.setattr(am, "logged_duration_min", am.executed_duration_min)
        mp.setattr(am, "watch_minutes_per_mile",
                   lambda p, a, r: session_duration_min(runner_vdot(p), a, 1.0) * r.economy_factor)
        dose = {p.runner_id: _block(p, phys := rp.SimulatedPhysiology.for_profile(p)) + [_state(phys)]
                for p in test_cohort[:N]}
    plain = [p for p in test_cohort[:N] if not _rounder(p)]
    assert plain, "no non-rounder in the sample"
    n_dur = 0
    for p in plain:
        x, y = built[p.runner_id], dose[p.runner_id]
        assert x[-1] == y[-1], f"{p.runner_id}: the race-day true state moved"
        for u, v in zip(x[:-1], y[:-1]):
            assert u[:4] + u[5:] == v[:4] + v[5:], f"{p.runner_id}: a field other than the logged time moved: {u} {v}"
            n_dur += u[4] != v[4]
    assert n_dur > 0, "the logged time never differs from the dose minutes"


def test_l1_only_the_logged_time_moves_on_the_production_generator(tmp_path, test_cohort, monkeypatch):
    P = copy.deepcopy(list(test_cohort[:N]))
    built = LH.gen_logs(P, str(tmp_path / "built"))
    with monkeypatch.context() as mp:
        mp.setattr(am, "logged_duration_min", am.executed_duration_min)
        mp.setattr(am, "watch_minutes_per_mile",
                   lambda p, a, r: session_duration_min(runner_vdot(p), a, 1.0) * r.economy_factor)
        dose = LH.gen_logs(copy.deepcopy(P), str(tmp_path / "dose"))
    skip = {"log_id", "created_at", "actual_duration_min"}
    n_dur = 0
    for p in P:
        if _rounder(p):
            continue   # declared: its distance follows the watch time
        for x, y in zip(built[p.runner_id], dose[p.runner_id]):
            for f in dataclasses.fields(x):
                if f.name not in skip:
                    assert getattr(x, f.name) == getattr(y, f.name), (p.runner_id, f.name)
            n_dur += x.actual_duration_min != y.actual_duration_min
    assert n_dur > 0


def test_l1_the_replay_reproduces_the_generated_state(test_cohort):
    """leak_harness.replay_physiology records the dose minutes, as run_day does, so it rebuilds the live true state."""
    import types
    P = list(test_cohort[:4])
    H, live = {}, {}
    for p in P:
        phys = rp.SimulatedPhysiology.for_profile(p)
        H[p.runner_id] = [types.SimpleNamespace(week_number=w, day_number=d, prescribed_activity_type=a,
                                                prescribed_rpe_target=rpe_t, actual_distance_mi=dist,
                                                actual_duration_min=dur, adherence_status=status)
                          for (w, d, a, dist, dur, _, status, _), rpe_t in zip(
                              _block(p, phys), [c["prescribed_rpe_target"] for w in range(1, WEEKS + 1)
                                                for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)])]
        live[p.runner_id] = _state(phys)
    replay = LH.replay_physiology(P, H, week=WEEKS + 1)
    for p in P:
        assert _state(replay.of(p)) == live[p.runner_id], p.runner_id


# ---------------------------------------------------------------- L2
def test_l2_the_logged_time_reads_only_vdot_type_distance_and_observed_performance(test_cohort):
    p = test_cohort[0]
    r1 = rp.PhysiologyReading(0.0, 1.0, 1.0, 1.0, performance_observed=1.07)
    r2 = rp.PhysiologyReading(3.5, 0.93, 1.4, 1.8, performance_observed=1.07)
    other = LH.swap_types([p])[0]
    assert other.profile_type != p.profile_type
    for a in sorted(rp.RUN_ACTIVITIES):
        t = am.logged_duration_min(p, a, 6.4, r1)
        assert t == am.logged_duration_min(p, a, 6.4, r2) == am.logged_duration_min(other, a, 6.4, r1)
        assert t == round(session_duration_min(runner_vdot(p), a, 6.4) / 1.07, 1)


def test_l2_observed_performance_moves_only_the_logged_time(test_cohort):
    """Two readings that differ only in performance_observed: equal distance, status, score and RPE (non-rounders)."""
    plain = [p for p in test_cohort[:N] if not _rounder(p)]
    n = 0
    for p in plain:
        for (w, d, a, dist) in ((3, 2, "easy_run", 5.0), (8, 4, "tempo_run", 6.0), (12, 6, "long_run", 14.0)):
            base = rp.PhysiologyReading(0.4, 1.02, 1.0, 1.1, performance_observed=0.95)
            x = am.simulate_adherence(p, a, dist, 4, w, d, 1.0, physiology=base)
            y = am.simulate_adherence(p, a, dist, 4, w, d, 1.0,
                                      physiology=dataclasses.replace(base, performance_observed=1.20))
            assert (x[0],) + x[2:] == (y[0],) + y[2:], (p.runner_id, a, x, y)
            n += x[0] > 0 and x[1] != y[1]
    assert n > 0


# ---------------------------------------------------------------- L3
def test_l3_the_pace_draw_is_the_same_under_two_plans(test_cohort, monkeypatch):
    p = next(q for q in test_cohort[:N] if not _rounder(q))
    seen = {}

    def capture(tag):
        real = rp.SimulatedPhysiology.reading

        def reading(self, w, d, a):
            r = real(self, w, d, a)
            s = self.state(w, d, a)
            seen.setdefault(tag, {})[(w, d)] = (r.performance_observed / s.performance - 1.0) / self.params.noise_cv
            return r
        return reading

    for tag, scale in (("plan", 1.0), ("other plan", 0.7)):
        with monkeypatch.context() as mp:
            mp.setattr(rp.SimulatedPhysiology, "reading", capture(tag))
            _block(p, rp.SimulatedPhysiology.for_profile(p), plan_scale=scale)
    a, b = seen["plan"], seen["other plan"]
    assert a.keys() == b.keys()
    assert all(np.isclose(a[k], b[k], rtol=0, atol=1e-9) for k in a), "the pace draw depends on the plan"
    assert all(np.isclose(a[k], rp.pace_rng(p.runner_id, *k).standard_normal(), rtol=0, atol=1e-9) for k in a)


def test_l3_no_pace_noise_changes_no_other_draw(test_cohort):
    for p in [q for q in test_cohort[:N] if not _rounder(q)][:4]:
        ref = rp.SimulatedPhysiology.for_profile(p)
        # The comparand takes the profile's training age, as for_profile passes it.
        quiet = rp.SimulatedPhysiology(dataclasses.replace(ref.params, noise_cv=0.0), ref._vdot,
                                       ref._tracker.baseline_weekly_km, ref.world, runner_id=p.runner_id,
                                       training_age_years=p.training_age_years)
        x, y = _block(p, ref), _block(p, quiet)
        assert [u[:4] + u[5:] for u in x] == [v[:4] + v[5:] for v in y], p.runner_id
        assert _state(ref) == _state(quiet)
        assert any(u[4] != v[4] for u, v in zip(x, y))
        drawn = gt.draw_runner_physiology(gt.physiology_rng(p.runner_id, rp.PHYSIOLOGY_SEED), p.vo2_proxy)
        assert dataclasses.replace(drawn, noise_cv=0.0) == quiet.params


# ---------------------------------------------------------------- L4
@pytest.fixture(scope="module")
def logs(test_cohort, tmp_path_factory):
    P = copy.deepcopy(list(test_cohort[:6]))
    return P, LH.gen_logs(P, str(tmp_path_factory.mktemp("pace_logs")))


def _scaled(es, k_time=1.0, k_dist=1.0):
    return [dataclasses.replace(e, actual_duration_min=e.actual_duration_min * k_time,
                                actual_distance_mi=e.actual_distance_mi * k_dist) for e in es]


@pytest.mark.parametrize("k_time,k_dist", [(0.5, 1.0), (1.7, 1.0), (3.0, 1.0), (1.0, 0.6), (1.0, 2.5), (2.0, 0.5)])
def test_l4_the_pace_column_is_scale_invariant(logs, k_time, k_dist):
    P, H = logs
    nonzero = 0
    for p in P:
        es = H[p.runner_id]
        for w in range(2, WEEKS + 1):
            a = pf.parity_vector(es, w, 1)[PACE]
            b = pf.parity_vector(_scaled(es, k_time, k_dist), w, 1)[PACE]
            assert abs(a - b) <= 1e-12, (p.runner_id, w, a, b)
            nonzero += a != 0.0
    assert nonzero > 0, "the column is zero on every read, so its invariance tests nothing"


def test_l4_the_column_reads_e_zone_runs_only(logs):
    P, H = logs
    es = H[P[0].runner_id]
    hard = [dataclasses.replace(e, actual_duration_min=e.actual_duration_min * 1.3)
            if e.prescribed_activity_type not in E_RUNS else e for e in es]
    for w in range(2, WEEKS + 1):
        assert pf.parity_vector(es, w, 1)[PACE] == pf.parity_vector(hard, w, 1)[PACE]


def test_l4_the_column_is_empty_without_both_windows():
    assert pf.parity_vector([], 9, 1)[PACE] == 0.0
    assert pf.N_PARITY_FEATURES == 488 and PACE == 7


# ---------------------------------------------------------------- the per-arm reach check
FIXED_UNBOUND = ["xgb-fixed", "logreg-interaction", "heuristic", "TFN-B"]
BOUND = ["logreg", "xgb", "sasrec", "transformer", "two_tower", "TFN", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh",
         "TFN-noS", "TFN-noA", "TFN-no-fitness", "TFN-no-constraint", "TFN-replicate"]
# TFN-no-physio reads the parity set but is not in replicate_matrix.CONFIGS, so the harness cannot run it
# (tests/test_device_record_reach.py: "TFN-no-physio (not in CONFIGS)"); it is tested through its own context builder.
# The oracle reads no log at selection and is run through the harness.
NO_PHYSIO_READ_WEEKS = (2, 5, LH.READ_WEEK, 15)


def no_physio_recommender(P):
    """
    TFN-no-physio's recommender, built as its driver builds it, with the two blocks that are not this check's subject
    stood in: the graph gives every runner the zero embedding (tests/tfn/graph_fixture.zero_graph, as
    tests/test_parity_wiring.py stands it in), and the profile features are built as its train() builds them. Its
    Banister block is zeroed by the arm itself.
    """
    from src.models.tfn.tfn_recommender import profile_features_by_runner
    from src.simulation import tfn_no_physio_simulation as nps
    rec = nps.TFNNoPhysioRecommender()
    rec._profile_features = profile_features_by_runner(P, P)
    gf.zero_graph(rec._graph_encoder, [p.runner_id for p in P])
    return rec


def no_physio_index(col):
    """The index of parity column ``col`` in TFN-no-physio's runner context, whose parity block is appended last."""
    from src.models.tfn.cross_attention_scorer import RUNNER_CONTEXT_DIM
    return RUNNER_CONTEXT_DIM - pf.N_PARITY_FEATURES + col


def _early_pace_only(H):
    """
    Every executed E-zone run in the first 14 days (day index < 14) with its distance x 1.1 and its time held: its
    logged pace changes and its load does not. At the read day (week 9, day 1 = day index 56) no 7- or 28-day
    window reaches day 13, so among the parity columns only pace_change_14d can read the change.
    """
    out = {}
    for rid, es in H.items():
        out[rid] = [dataclasses.replace(e, actual_distance_mi=round(e.actual_distance_mi * 1.1, 2))
                    if (pf.day_index(e.week_number, e.day_number) < pf.PACE_WINDOW_D
                        and e.prescribed_activity_type in E_RUNS and e.adherence_status in ("full", "partial")
                        and e.actual_distance_mi > 0) else e for e in es]
    return out


@pytest.fixture(scope="module")
def reach(test_cohort, tmp_path_factory):
    """
    The harness on 12 runners (the graph pool needs more than K_NEIGHBORS = 5), with the log as generated and with
    _early_pace_only applied. ``movable``: the runners whose own pace column moves at the read day; a runner whose
    last 14 days hold no executed E-zone run reads 0.0 either way (the empty rule).
    """
    P = copy.deepcopy(list(test_cohort[:12]))
    d = str(tmp_path_factory.mktemp("pace_reach"))
    H = LH.gen_logs(P, d)
    M = _early_pace_only(H)
    A = LH.Harness(P, P, d)
    movable = {p.runner_id for p in P
               if pf.parity_vector(H[p.runner_id], LH.READ_WEEK, 1)[PACE]
               != pf.parity_vector(M[p.runner_id], LH.READ_WEEK, 1)[PACE]}
    picks = {"base": {}, "moved": {}}   # FIXED_UNBOUND's selections

    def run(c, log, label):   # A.run, with FIXED_UNBOUND's selections captured in the same run
        if c not in FIXED_UNBOUND:
            return A.run(c, P, log)
        with LH.selections() as sel:
            out = A.run(c, P, log)
        picks[label][c] = dict(sel)
        return out
    base = {c: run(c, H, "base") for c in BOUND + FIXED_UNBOUND}
    # The oracle, with its selections (LH.selections()). It reads true state by design, so both of its runs hold the
    # simulator's own record at H (Harness.run's sim_H): only the plan-makers' view of the log differs between them.
    oracle = {}
    for label, log in (("base", H), ("moved", M)):
        with LH.selections() as sel:
            caps = A.run("oracle", P, log, sim_H=H)
        oracle[label] = (caps, dict(sel))
    moved = {c: run(c, M, "moved") for c in BOUND + FIXED_UNBOUND}
    return types.SimpleNamespace(P=P, H=H, M=M, movable=movable, base=base, oracle=oracle, moved=moved, picks=picks)


def test_reach_the_check_changes_only_the_pace_column(reach):
    for p in reach.P:
        a = pf.parity_vector(reach.H[p.runner_id], LH.READ_WEEK, 1)
        b = pf.parity_vector(reach.M[p.runner_id], LH.READ_WEEK, 1)
        # Every column but the pace column.
        others = [c for c in range(pf.N_PARITY_FEATURES) if c != PACE]
        assert np.array_equal(a[others], b[others]), p.runner_id
    assert len(reach.movable) >= len(reach.P) // 2, f"the plant moves the pace column for {len(reach.movable)} runners"


@pytest.mark.parametrize("config", BOUND)
def test_reach_logged_pace_reaches_every_bound_arm(reach, config):
    a = {r: v["P"] for r, v in reach.base[config].items()}
    b = {r: v["P"] for r, v in reach.moved[config].items()}
    assert all(len(a[r]) for r in a), f"{config}: no parity capture"
    assert reach.movable, "the plant moves no runner's pace column, so this check would be vacuous"
    moved = {r for r in a if any(x[..., PACE].tolist() != y[..., PACE].tolist() for x, y in zip(a[r], b[r]))}
    assert moved == reach.movable, f"{config}: the pace column moves for {sorted(moved)}, not {sorted(reach.movable)}"


@pytest.mark.parametrize("config", FIXED_UNBOUND)
def test_reach_logged_pace_reaches_no_fixed_member_heuristic_or_tfn_b(reach, config):
    """Changing only logged pace moves neither the arm's model input (L2) nor its selection. Each arm's selections are
    compared (LH.selections()), as well as L2 (for the heuristic, its pool). The moved run holds the plan-makers' view
    and the simulator's record both at M (Harness.run's default), so a read of either at selection is caught. TFN-B reads
    the log, through its Banister readiness on executed load (actual RPE x actual duration for a run with distance > 0);
    _early_pace_only moves distance and holds time, so that load, and with it TFN-B's selection, does not move. A
    change that moved the logged time instead would move TFN-B legitimately, and the selection comparison would then
    not be its property."""
    d = LH.diff_runs(reach.base[config], reach.moved[config])
    assert d["L2"][0] == 0, f"{config}: logged pace reaches its model input: {d}"
    sel = reach.picks["base"][config]
    assert len(sel) == len(reach.P), f"{config}: a selection is not captured"
    assert reach.picks["moved"][config] == sel, f"{config}: logged pace moves its selection"


# TFN-no-physio and the oracle.
def test_reach_logged_pace_reaches_tfn_no_physio_at_its_pace_index(reach):
    """TFN-no-physio's context, as its own builder makes it at the read day from the plan-makers' view of H and of M:
    RUNNER_CONTEXT_DIM wide, and different only at the pace column's index, for exactly the runners whose pace column
    moves. NOT COVERED: its select_plan's hand-off of the context to the scorer."""
    from src.models.tfn.cross_attention_scorer import RUNNER_CONTEXT_DIM
    rec = no_physio_recommender(reach.P)
    at = no_physio_index(PACE)
    moved = set()
    for p in reach.P:
        a, b = (rec._build_runner_context(p, pf.observed(LH.history(log, p.runner_id)), (LH.READ_WEEK, 1))
                for log in (reach.H, reach.M))
        assert a.shape == b.shape == (RUNNER_CONTEXT_DIM,), (p.runner_id, a.shape, b.shape)
        diff = np.flatnonzero(a != b).tolist()
        assert diff in ([], [at]), (p.runner_id, f"the change lands at {diff}, not at the pace index {at} alone")
        if diff:
            moved.add(p.runner_id)
    assert reach.movable, "the plant moves no runner's pace column, so this check would be vacuous"
    assert moved == reach.movable, f"TFN-no-physio: the pace column moves for {sorted(moved)}, not {sorted(reach.movable)}"


def test_reach_logged_pace_reaches_neither_the_oracles_input_nor_its_selection(reach):
    (a, sel_a), (b, sel_b) = reach.oracle["base"], reach.oracle["moved"]
    assert len(a) == len(reach.P) and all(len(v["L2"]) for v in a.values()), "oracle: no played-week capture"
    assert len(sel_a) == len(reach.P), "oracle: a selection is not captured"
    d = LH.diff_runs(a, b)
    assert d["L2"][0] == 0, f"oracle: logged pace reaches what it plays: {d}"
    assert sel_b == sel_a, "oracle: logged pace moves its selection"
