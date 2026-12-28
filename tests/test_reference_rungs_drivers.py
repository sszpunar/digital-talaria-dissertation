"""
The rung drivers (`src/simulation/reference_rungs_simulation.py`).
T1, T3 to T5, T6's driver, T7's entries, T8's entry, T9's files and T10's drivers. The rest of the tests and their
header: tests/test_reference_rungs.py. Nothing here computes a rung's race-day value on a study runner: the drivers run
on stand-in runners of the declared test cohort with stand-in draws, or on two test-cohort runners re-identified inside
the study range only so that a file can be named. No figure is asserted or kept beyond equalities between two
computations of the same run. Tests whose name holds "closed" need rung 3's driver.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import os
import random
import types as pytypes

import numpy as np
import pytest

from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.evaluation import estimand as E
from src.simulation import action_audit
from src.simulation import race_day_record
from src.simulation import run_stores
from src.simulation import type_blind as TB
from src.simulation import type_blind_simulation as TBS
from src.simulation.seeding import replicate_seed

from src.simulation import reference_rungs as RR
from src.simulation import reference_rungs_simulation as RS
from tests.test_reference_rungs import (                       # noqa: F401  shared constants and fixtures
    CLOSED_LOOP_SEEDS, MEMBER, OPEN_LOOP_SEEDS, REALIZED, STAND_IN, STAND_IN_B, VOCAB, _pools, _random_picks, quiet,
    stand_ins, study_ids, study_store)


def _store_digest(store, runner_ids):
    """Every runner's entries, log_id aside (it carries the store's directory)."""
    h = hashlib.sha256()
    for rid in runner_ids:
        for e in store.load_runner(rid):
            d = dataclasses.asdict(e)
            d.pop("log_id", None)
            h.update(json.dumps(d, sort_keys=True, default=str).encode())
    return h.hexdigest()


def _strip_evaluation(sim, mp):
    """simulate() with its evaluation and report writers removed (tests/test_race_day_file.py, build())."""
    import src.simulation.oracle_simulation as O
    sim.evaluator = pytypes.SimpleNamespace(evaluate=lambda **k: {}, export_spss_csv=lambda **k: None)
    for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
        mp.setattr(O, writer, lambda *a, **k: None)


# ---------------------------------------------------------------------------
# T1. The open-loop driver plays exactly the given picks, through the arms' pool, stamp_day and
#     ConstraintLayer.validate
# ---------------------------------------------------------------------------

def test_the_open_loop_driver_plays_exactly_the_given_picks_on_the_arms_path(study_ids, tmp_path, monkeypatch):
    from src.simulation.oracle_simulation import HeuristicSimulation

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(action_audit.ENV_VAR, str(tmp_path / "audit"))
    monkeypatch.setattr(action_audit, "_REGISTRY", {})
    rng = random.Random(7)
    picks = {p.runner_id: _random_picks(p, rng) for p in study_ids}
    sched = RR.RungSchedule.of(MEMBER, picks)
    sim = RS.OpenLoopSimulation(sched)
    assert sim.label == sim.RACE_DAY_ARM == "ceiling-open"
    sim._simulation = list(study_ids)
    _strip_evaluation(sim, monkeypatch)
    with quiet():
        sim.simulate(42)
    action_audit.close_all()
    rows = [json.loads(line) for line in (tmp_path / "audit" / "ceiling-open.jsonl").read_text().splitlines()]
    chosen = {(r["runner_id"], r["week"]): r["chosen_action"][0] for r in rows if r["kind"] == "selection"}
    assert chosen == {(rid, w): picks[rid][w - 1] for rid in picks for w in range(1, 21)}
    for p in study_ids:
        logs = sim.store.load_runner(p.runner_id)
        assert len(logs) == 140
        for w in range(1, 21):
            assert any(e.proposed_activity_type == picks[p.runner_id][w - 1] for e in logs if e.week_number == w)
    monkeypatch.delenv(action_audit.ENV_VAR)                 # the comparison run records nothing
    # the heuristic's own driver handed the same picks: the same logs (log_id aside) and the same race-day rows
    he = HeuristicSimulation()
    he._select_plan = lambda p, week, phase, candidates, pool, wearable: (
        next(c for c in pool if c["prescribed_activity_type"] == picks[p.runner_id][week - 1]), None)
    he._simulation = list(study_ids)
    _strip_evaluation(he, monkeypatch)
    with monkeypatch.context() as mp, quiet():
        mp.setattr(race_day_record, "write", lambda *a, **k: None)
        he.simulate(42)
    ids = [p.runner_id for p in study_ids]
    assert _store_digest(sim.store, ids) == _store_digest(he.store, ids)
    assert [dataclasses.astuple(race_day_record.runner_row(sim._physiology.of(p), p)) for p in study_ids] == \
        [dataclasses.astuple(race_day_record.runner_row(he._physiology.of(p), p)) for p in study_ids]


def test_a_pick_outside_the_runner_weeks_pool_is_refused(stand_ins, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = stand_ins[0]
    absent = next(t for t in VOCAB[:-1] if t not in RR.pool_types(p, 1))
    with pytest.raises(ValueError):
        RR.RungSchedule.of(MEMBER, {p.runner_id: (absent,) * 20}).check_pools({p.runner_id: _pools(p)})
    with pytest.raises(ValueError):
        RR.RungSchedule.of(MEMBER, {p.runner_id: ("rest",) * 20})          # rest is withheld: never a pick
    with pytest.raises(ValueError):
        RR.RungSchedule.of(MEMBER, {p.runner_id: ("easy_run",) * 19})       # 20 weeks
    with pytest.raises(ValueError):
        RR.RungSchedule.of("C325-turnover", {})                             # one of the six members
    with pytest.raises(ValueError):
        RS.OpenLoopSimulation(RR.RungSchedule.of("C400-monotone", {}))     # the run's world and C are C300-turnover


# ---------------------------------------------------------------------------
# T3, T4. The open-loop objective: incremental evaluation equals full re-simulation; the null store equals the log
# ---------------------------------------------------------------------------

def _one_week_changes(p, base, weeks, rng):
    out = []
    for w in weeks:
        others = sorted(RR.pool_types(p, w) - {base[w - 1]}, key=VOCAB.index)
        if others:
            alt = list(base)
            alt[w - 1] = rng.choice(others)
            out.append(tuple(alt))
    return out


# The five harness fields, named here and not read from RS.HARNESS_FIELDS, so that a field left out of the week-start
# state is seen however it is left out (a T3 that compares the read only misses one, because `_prev_actual` reaches
# the read only when the 10% rule or a disruption branch binds).
HARNESS = ("_prev_actual", "_prev_prescribed", "_prev_adherence", "_last_distance", "_injury_flags")


def _week_starts(monkeypatch):
    """Every week a rung driver plays, by driver: (week, each runner's five harness fields at the week's start)."""
    seen = {}
    real = RS.OpenLoopSimulation._run_week

    def run_week(self, simulation, week, phase):
        seen.setdefault(id(self), []).append(
            (week, tuple(tuple(getattr(self, f)[q.runner_id] for f in HARNESS) for q in simulation)))
        return real(self, simulation, week, phase)

    monkeypatch.setattr(RS.OpenLoopSimulation, "_run_week", run_week)
    return seen


def test_incremental_evaluation_equals_full_re_simulation_exactly(stand_ins, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = stand_ins[1]
    rng = random.Random(11)
    seen = _week_starts(monkeypatch)
    inc = RS.OpenLoopObjective(p, MEMBER, STAND_IN, incremental=True, workdir=str(tmp_path / "inc"))
    full = RS.OpenLoopObjective(p, MEMBER, STAND_IN, incremental=False, workdir=str(tmp_path / "full"))

    def same(call):
        """The same value both ways, and every week the incremental play runs starts where full re-simulation is at
        that week, in all five harness fields as well as the read."""
        seen.clear()
        a, b = call(inc), call(full)
        assert a == b
        ri, rf = seen.get(id(inc.driver), []), seen.get(id(full.driver), [])
        k_draws = len(STAND_IN)
        assert len(rf) in (0, k_draws * 20) and len(ri) % k_draws == 0
        n = len(ri) // k_draws
        for k in range(k_draws if rf else 0):
            assert ri[k * n:(k + 1) * n] == rf[k * 20 + 20 - n:(k + 1) * 20], (k, n)
        return a

    start = RR.start_picks(p, TB.Schedule.start())
    same(lambda o: o.commit(start))
    for alt in _one_week_changes(p, start, (1, 20, 9, 14), rng) + [_random_picks(p, rng)]:
        same(lambda o, alt=alt: o.value(alt))
    moved = _one_week_changes(p, start, (7,), rng)[0]
    same(lambda o: o.commit(moved))                            # the winner's trajectory replaces the stored states
    for alt in _one_week_changes(p, moved, (3, 7, 12, 19), rng):
        same(lambda o, alt=alt: o.value(alt))
    assert inc.runner_weeks < full.runner_weeks                # it saves plays, and changes no value


def test_a_search_evaluation_with_the_null_store_gives_the_read_the_log_store_gives(stand_ins, tmp_path,
                                                                                     monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = stand_ins[2]
    rng = random.Random(5)
    null = RS.OpenLoopObjective(p, MEMBER, STAND_IN, incremental=False, store="null", workdir=str(tmp_path / "n"))
    log = RS.OpenLoopObjective(p, MEMBER, STAND_IN, incremental=False, store="log", workdir=str(tmp_path / "l"))
    assert isinstance(null.driver.store, RS.NullStore)
    assert not isinstance(log.driver.store, RS.NullStore)
    for picks in (RR.start_picks(p, TB.Schedule.start()), _random_picks(p, rng)):
        assert null.value(picks) == log.value(picks)
        assert len(log.driver.store.load_runner(p.runner_id)) == 140      # the log store was written
        assert null.driver.store.load_runner(p.runner_id) == []           # the null store keeps nothing


def test_a_play_from_begin_is_the_drivers_own_simulate(study_ids, tmp_path, monkeypatch):
    """`begin` repeats OracleSimulation.simulate's set-up before week 1, so the search's
    and the rollouts' plays start where a realized run starts. A play from `begin`, runner by runner, under a seed,
    gives the logs (log_id aside) and the reads the driver's own simulate gives, runners interleaved."""
    monkeypatch.chdir(tmp_path)
    rng = random.Random(13)
    sched = RR.RungSchedule.of(MEMBER, {p.runner_id: _random_picks(p, rng) for p in study_ids})
    sim = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / "s" / "logs"),
                                eval_dir=str(tmp_path / "s" / "evaluation"))
    sim._simulation = list(study_ids)
    _strip_evaluation(sim, monkeypatch)
    with monkeypatch.context() as mp, quiet():
        mp.setattr(race_day_record, "write", lambda *a, **k: None)
        sim.simulate(43)
    other = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / "b" / "logs"),
                                  eval_dir=str(tmp_path / "b" / "evaluation"))
    RS.begin(other, study_ids)
    for p in study_ids:
        RS.play(other, p, 1, 43)
    ids = [p.runner_id for p in study_ids]
    assert _store_digest(sim.store, ids) == _store_digest(other.store, ids)
    assert [RS.read(sim, p) for p in study_ids] == [RS.read(other, p) for p in study_ids]


# ---------------------------------------------------------------------------
# T5. Common random numbers: rollouts interleaved into a realized run leave it unchanged; a base rollout under the
#     realized seed reproduces the realized read; a draw of the global generator inside a day breaks it
# ---------------------------------------------------------------------------

def _t5_runs(profiles, base, tmp_path, tag):
    """A plain realized run and the same run with every pool type rolled out (8 stand-in draws) at the start of weeks
    18 to 20, and a base rollout under the realized seed there. Returns the two drivers and the replays' reads."""
    sched = RR.RungSchedule.of(MEMBER, base)
    plain = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / f"{tag}p" / "logs"),
                                  eval_dir=str(tmp_path / f"{tag}p" / "evaluation"))
    RS.begin(plain, profiles)
    with replicate_seed(REALIZED), plain.store.buffered():
        for w in range(1, 21):
            plain._run_week(profiles, w, MARATHON_PHASE_SCHEDULE[w])
    mixed = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / f"{tag}m" / "logs"),
                                  eval_dir=str(tmp_path / f"{tag}m" / "evaluation"))
    roll = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / f"{tag}r" / "logs"),
                                 eval_dir=str(tmp_path / f"{tag}r" / "evaluation"), store=RS.NullStore(),
                                 label="ceiling-closed:rollout")
    RS.begin(mixed, profiles)
    RS.begin(roll, [])
    replays = {}
    with replicate_seed(REALIZED), mixed.store.buffered():
        for w in range(1, 21):
            if w >= 18:
                for p in profiles:
                    types = tuple(t for t in VOCAB if t in RR.pool_types(p, w))
                    RS.rollout_table(mixed, p, w, base[p.runner_id], types, STAND_IN, roll)
                    state = RS.capture(mixed, p)
                    RS.restore(roll, p, state)
                    assert roll._physiology.of(p) is roll._physiology._by_runner[p.runner_id]
                    assert roll._physiology.of(p) is not state.physiology            # a fork, placed in the cohort
                    RS.set_picks(roll, p, base[p.runner_id])
                    RS.play(roll, p, w, REALIZED)
                    replays[(p.runner_id, w)] = RS.read(roll, p)
            mixed._run_week(profiles, w, MARATHON_PHASE_SCHEDULE[w])
    return plain, mixed, replays


def test_rollouts_leave_the_realized_run_unchanged_and_a_base_rollout_reproduces_it(stand_ins, tmp_path,
                                                                                    monkeypatch):
    import src.simulation.oracle_simulation as O

    monkeypatch.chdir(tmp_path)
    profiles = stand_ins[:2]
    rng = random.Random(23)
    base = {p.runner_id: _random_picks(p, rng) for p in profiles}
    ids = [p.runner_id for p in profiles]
    plain, mixed, replays = _t5_runs(profiles, base, tmp_path, "a")
    assert _store_digest(plain.store, ids) == _store_digest(mixed.store, ids)
    assert [RS.read(plain, p) for p in profiles] == [RS.read(mixed, p) for p in profiles]
    assert replays and all(v == RS.read(plain, next(p for p in profiles if p.runner_id == rid))
                           for (rid, _), v in replays.items())
    # the control: a day that draws the global generator (np.random) breaks it
    real = O.run_day

    def drawing(*a, **k):
        out = list(real(*a, **k))
        u = float(np.random.random())               # a global draw on every day
        if out[0] > 0.0:                            # moves only an executed distance (a zero volume stays zero)
            out[0] = float(out[0]) + u * 1e-6
        return tuple(out)

    monkeypatch.setattr(O, "run_day", drawing)
    plain, mixed, _ = _t5_runs(profiles, base, tmp_path, "b")
    assert _store_digest(plain.store, ids) != _store_digest(mixed.store, ids)


# ---------------------------------------------------------------------------
# T6. Rung 3's driver: every pool type rolled out on its own draws, continuing with rung 2's picks
# ---------------------------------------------------------------------------

def test_the_closed_loop_driver_rolls_out_every_pool_type_on_its_own_draws_continuing_with_rung_2s(
        stand_ins, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = stand_ins[0]
    rng = random.Random(31)
    base = _random_picks(p, rng)
    sched = RR.RungSchedule.of(MEMBER, {p.runner_id: base})
    # the realized state at the start of week 19, by the open-loop driver on rung 2's picks
    lead = RS.OpenLoopSimulation(sched, log_dir=str(tmp_path / "lead" / "logs"),
                                 eval_dir=str(tmp_path / "lead" / "evaluation"))
    RS.begin(lead, [p])
    RS.play(lead, p, 1, REALIZED, last_week=18)
    state = RS.capture(lead, p)
    sim = RS.ClosedLoopSimulation(sched, STAND_IN_B)
    assert sim.label == sim.RACE_DAY_ARM == "ceiling-closed" and sim.draws == STAND_IN_B
    RS.begin(sim, [p])
    RS.restore(sim, p, state)
    seeds_seen, rollout_picks, decided = [], [], []
    real_seed, real_select, real_decide = RS.replicate_seed, sim._rollout._select_plan, RR.decide_closed_loop

    @contextlib.contextmanager
    def spy_seed(seed):
        seeds_seen.append(seed)
        with real_seed(seed):
            yield

    def spy_select(q, week, phase, candidates, pool, wearable):
        out = real_select(q, week, phase, candidates, pool, wearable)
        rollout_picks.append((week, out[0]["prescribed_activity_type"]))
        return out

    def spy_decide(candidates, values, rung2_pick):
        decided.append((tuple(candidates), rung2_pick))
        return real_decide(candidates, values, rung2_pick)

    monkeypatch.setattr(RS, "replicate_seed", spy_seed)
    monkeypatch.setattr(sim._rollout, "_select_plan", spy_select)
    monkeypatch.setattr(RR, "decide_closed_loop", spy_decide)
    with real_seed(REALIZED), sim.store.buffered():
        for w in (19, 20):
            sim._run_week([p], w, MARATHON_PHASE_SCHEDULE[w])
    types = {w: tuple(t for t in VOCAB if t in RR.pool_types(p, w)) for w in (19, 20)}
    assert decided == [(types[19], base[18]), (types[20], base[19])]   # every pool type; rung 2's pick among them
    assert seeds_seen == [d for w in (19, 20) for _ in types[w] for d in STAND_IN_B]   # its own draws only
    assert REALIZED not in seeds_seen
    want = [(19, t) if k == 0 else (20, base[19]) for t in types[19] for _ in STAND_IN_B for k in (0, 1)]
    want += [(20, t) for t in types[20] for _ in STAND_IN_B]
    assert rollout_picks == want                                     # the candidate, then rung 2's continuation
    logs = sim.store.load_runner(p.runner_id)
    for w in (19, 20):
        chosen, _ = sim.decisions[(p.runner_id, w)]
        assert chosen in types[w]
        assert any(e.proposed_activity_type == chosen for e in logs if e.week_number == w)


# ---------------------------------------------------------------------------
# T7. The study run's entries take no draws and read the declared constants
# ---------------------------------------------------------------------------

def test_the_study_entries_take_no_draws_and_read_the_constants(stand_ins, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for fn in (RS.search_member, RS.run_member, RS._search_runners, RS.realized_driver):
        params = inspect.signature(fn).parameters
        assert not any("draw" in name for name in params), (fn.__name__, list(params))
    assert not any("seed" in name for name in inspect.signature(RS.search_member).parameters)
    got = []

    def fake_search(profile, member, start, draws, **kw):
        got.append(tuple(draws))
        return RR.OpenLoopResult(picks=tuple(start), value=0.0, start=tuple(start), steps=(), evaluations=1)

    monkeypatch.setattr(RS, "search_runner", fake_search)
    floor = TBS.ScheduleRecord.start(MEMBER, "type_blind")
    record = RS._search_runners(MEMBER, floor, stand_ins[:2], workdir=str(tmp_path))
    assert got == [OPEN_LOOP_SEEDS, OPEN_LOOP_SEEDS]
    assert record["draws"] == {"k": 8, "replicate_seeds": list(OPEN_LOOP_SEEDS)}
    sched = RR.RungSchedule.of(MEMBER, {})
    assert isinstance(RS.realized_driver(RR.OPEN, sched, log_dir=str(tmp_path / "o" / "logs"),
                                         eval_dir=str(tmp_path / "o" / "evaluation")), RS.OpenLoopSimulation)


def test_the_closed_loop_driver_reads_its_filed_draws_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sched = RR.RungSchedule.of(MEMBER, {})
    closed = RS.realized_driver(RR.CLOSED, sched, log_dir=str(tmp_path / "c" / "logs"),
                                eval_dir=str(tmp_path / "c" / "evaluation"))
    assert isinstance(closed, RS.ClosedLoopSimulation) and closed.draws == CLOSED_LOOP_SEEDS
    for other in (OPEN_LOOP_SEEDS, (42,) + STAND_IN_B[1:]):          # rung 2's draws; one of the realized seeds
        with pytest.raises(ValueError):
            RS.ClosedLoopSimulation(sched, other)


# ---------------------------------------------------------------------------
# T8. The study run's entry refuses a schedule of any other runner set
# ---------------------------------------------------------------------------

def test_the_study_entry_refuses_a_schedule_of_any_other_runner_set(study_store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stores = run_stores.RunStores.study(study_store.path)
    want = RR.subsample_ids([p.runner_id for p in stores.simulation])
    other = next(p.runner_id for p in stores.simulation if p.runner_id not in want)
    for ids in (want[:-1], want[:-1] + (other,)):
        record = {rid: ("easy_run",) * 20 for rid in ids}
        path = str(tmp_path / f"s{len(ids)}_{ids[-1]}.json")
        RS.write_schedule(path, RS.schedule_record(RR.RungSchedule.of(MEMBER, record)))
        with pytest.raises(RR.NotTheSubsample), quiet():
            RS.run_member(MEMBER, RR.OPEN, path, 42, stores=stores, log_dir=str(tmp_path / "l"),
                          eval_dir=str(tmp_path / "e"))
    assert not (tmp_path / "data" / "race_day").exists()


# ---------------------------------------------------------------------------
# T9. The rung drivers write race-day and panel records through race_day_record.write
# ---------------------------------------------------------------------------

def test_the_open_loop_driver_writes_its_files_named_by_the_replicate_seeds_pair(study_ids, tmp_path, monkeypatch):
    from src.evaluation import panels as P

    monkeypatch.chdir(tmp_path)
    rng = random.Random(41)
    sim = RS.OpenLoopSimulation(RR.RungSchedule.of(MEMBER, {p.runner_id: _random_picks(p, rng) for p in study_ids}))
    sim._simulation = list(study_ids)
    _strip_evaluation(sim, monkeypatch)
    with quiet():
        sim.simulate(44)
    name = f"ceiling-open__{MEMBER}__study__t2042_r44.json"
    assert sim.race_day_file == os.path.join("data", "race_day", name)
    rf = E.read_runner_file(tmp_path / "data" / "race_day" / name, member=MEMBER, cohort="study",
                            arm="ceiling-open", seed_pair=(2042, 44))
    assert [r.raceday_performance for r in rf.rows] == [float(sim._physiology.of(p).race_day_state().performance)
                                                        for p in study_ids]
    pf_ = P.read_panel_file(tmp_path / "data" / "race_day" / P.panel_file_name("ceiling-open", MEMBER, "study",
                                                                                (2042, 44)),
                            member=MEMBER, cohort="study", arm="ceiling-open", seed_pair=(2042, 44))
    assert [row.runner_id for row in pf_.rows] == [p.runner_id for p in study_ids]   # dose: the per-driver test


# ---------------------------------------------------------------------------
# T10. The rung drivers and entries refuse a confirmatory store
# ---------------------------------------------------------------------------

def _a_confirmatory_store():
    """A RunStores whose cohort is confirmatory, built through the private key (its constructor's conditions are
    the run stores' own tests'): only its cohort is read before the refusal."""
    return run_stores.RunStores(run_stores._KEY, cohort=run_stores.CONFIRMATORY, member=MEMBER, _study_profiles=(),
                                _training=(), _simulation=(), streams_seed=1, training_store={},
                                simulation_store={}, study_path=None, is_default=False,
                                _state={"weeks_in_streams": False})


def test_the_open_loop_driver_and_the_entries_refuse_a_confirmatory_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    conf = _a_confirmatory_store()
    sched = RR.RungSchedule.of(MEMBER, {})
    with pytest.raises(run_stores.RunStoresRefused, match="refuse[sd].* permanently"):
        RS.OpenLoopSimulation(sched).prepare(conf)
    path = str(tmp_path / "s.json")
    RS.write_schedule(path, RS.schedule_record(sched))
    with pytest.raises(run_stores.RunStoresRefused):
        RS.run_member(MEMBER, RR.OPEN, path, 42, stores=conf)
    with pytest.raises(run_stores.RunStoresRefused):
        RS.search_member(MEMBER, "no_floor.json", stores=conf)


def test_the_closed_loop_driver_refuses_a_confirmatory_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(run_stores.RunStoresRefused, match="refuse[sd].* permanently"):
        RS.ClosedLoopSimulation(RR.RungSchedule.of(MEMBER, {}), STAND_IN_B).prepare(_a_confirmatory_store())
