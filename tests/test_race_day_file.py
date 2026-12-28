"""
Every driver writes the per-runner race-day file.

Every driver (the learned and reference drivers, `type_blind` and the reference rungs) writes, per runner, after week
20: `runner_id`, race-day performance, `floored_raceday`, and the minimum start-of-day performance over t = 0 to 140,
taken from the same state each morning's reading is computed from (`state_at` is deterministic and consumes no
draw). One file per (arm, member, cohort, seed pair), with a manifest. The minimum start-of-day read is taken as the
block runs, because the tracker refuses a day before its last session. The fifth field `vdot0` is from
`runner_vdot(profile)`, cross-checked here against the profiles.

The drivers are every driver that runs a 20-week block: the driver classes of the driver modules, the arms
`replicate_matrix.py` registers among them (TFN and its labeled variants and TFN-replicate share
TFNConfigSimulation, which writes under its label), heuristic and oracle included, and TFN-no-physio, which runs a
block but is not in the matrix. `type_blind` and its like-for-like `type_blind-ll` each run their member's schedule
at the start (the vocabulary's order), not stubbed. The reference rungs
(src/simulation/reference_rungs_simulation.py) are tested too: `ceiling-open` (rung 2) runs
its schedule, each runner's picks under type_blind's start schedule, not stubbed; `ceiling-closed` (rung 3) has its
selection stubbed as the references' is (its rollouts are tested in tests/test_reference_rungs_drivers.py), with
stand-in draws. Both take no training seed.

Each run is small and constructed: two runners from the declared test cohort (conftest), given runner ids inside the
study range so the file can be named; selection is the hash stub of tests/test_c_reaches_the_draw.py; the
evaluation is removed. No outcome figure is asserted or kept; the race-day values are compared only with the same
run's own physiology.
"""

import contextlib
import dataclasses
import hashlib
import importlib
import io
import json
import os
import types
import zlib

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

from src.data_gen.training_load import runner_vdot
from src.evaluation import estimand as E
from src.simulation import runner_physiology as rp

# arm label: (module in src.simulation, class); the arm label is the one the matrix registers (CONFIGS)
DRIVERS = {
    "logreg":            ("logreg_simulation", "LogRegSimulation"),
    "xgb":               ("xgb_simulation", "XGBSimulation"),
    "sasrec":            ("sasrec_simulation", "SASRecSimulation"),
    "transformer":       ("transformer_simulation", "TransformerSimulation"),
    "two_tower":         ("two_tower_simulation", "TwoTowerSimulation"),
    "xgb-fixed":         ("xgb_fixed_simulation", "XGBFixedSimulation"),
    "logreg-interaction": ("logreg_interaction_simulation", "LogRegInteractionSimulation"),
    "TFN":               ("tfn_simulation", "TFNConfigSimulation"),
    "TFN-noG":           ("tfn_simulation", "TFNConfigSimulation"),
    "TFN-replicate":     ("tfn_simulation", "TFNConfigSimulation"),
    "TFN-no-physio":     ("tfn_no_physio_simulation", "TFNNoPhysioSimulation"),
    "TFN-no-fitness":    ("tfn_no_fitness_simulation", "TFNNoFitnessSimulation"),
    "TFN-no-constraint": ("tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    "heuristic":         ("oracle_simulation", "HeuristicSimulation"),
    "oracle":            ("oracle_simulation", "OracleSimulation"),
    "type_blind":        ("type_blind_simulation", "TypeBlindSimulation"),
    "type_blind-ll":     ("type_blind_simulation", "TypeBlindSimulation"),   # the like-for-like
    "ceiling-open":      ("reference_rungs_simulation", "OpenLoopSimulation"),     # rung 2
    "ceiling-closed":    ("reference_rungs_simulation", "ClosedLoopSimulation"),   # rung 3
}
REFERENCES = ("heuristic", "oracle")        # they take no training seed (replicate_matrix.py, _Arm.prepare)
# type_blind trains nothing and takes no training seed, as the references; it runs its member's schedule,
# built here at the start (the vocabulary's order), and keeps its own selection, which reads the week and pool only.
SCHEDULED = ("type_blind", "type_blind-ll")
RUNGS = ("ceiling-open", "ceiling-closed")  # no training seed; a per-runner schedule, set in run()
RUNG_STAND_IN_DRAWS = (201, 202, 203, 204, 205, 206, 207, 208)   # rung 3's draws here (its selection is stubbed)
MEMBER = "C300-turnover"                    # the drivers' default world and C (run_world.DEFAULT, DEFAULT_C)


def stub_select(*args, **kwargs):
    profile = kwargs.get("profile", args[0] if args else None)
    pool = kwargs.get("candidates", args[1] if len(args) > 1 else None)
    return pool[zlib.crc32(f"{profile.runner_id}|{pool[0]['week_number']}".encode()) % len(pool)]


def stub_reference(p, week, phase, candidates, pool, wearable):
    return stub_select(p, pool), None


@pytest.fixture(scope="module")
def runners(test_cohort):
    """Two runners of the declared test cohort, re-identified inside the study range (r00000 to r02999)."""
    return [dataclasses.replace(p, runner_id=f"r{2_990 + i:05d}") for i, p in enumerate(test_cohort[:2])]


def build(name, seed, mp, **kw):
    """The driver as prepare() leaves it, built by its own constructor, selection stubbed, the evaluation removed
    (tests/test_c_reaches_the_draw.py, prepared())."""
    mod_name, cls_name = DRIVERS[name]
    module = importlib.import_module(f"src.simulation.{mod_name}")
    cls = getattr(module, cls_name)
    if cls_name == "TFNConfigSimulation":
        from src.models.tfn.tfn_recommender import ALL_CONFIGS
        spec = "TFN" if name == "TFN-replicate" else name
        sim = cls(next(c for c in ALL_CONFIGS if c.label == spec), seed=seed, label=name, **kw)
    elif name in REFERENCES:
        sim = cls(**kw)
    elif name in SCHEDULED:
        sim = cls(module.ScheduleRecord.start(MEMBER, name), **kw)
    elif name in RUNGS:       # the schedule is each runner's, set in run()
        from src.simulation import reference_rungs as RR
        empty = RR.RungSchedule.of(MEMBER, {})
        sim = cls(empty, **kw) if name == RR.OPEN else cls(empty, RUNG_STAND_IN_DRAWS, **kw)
    else:
        sim = cls(seed=seed, **kw)
    rec = types.SimpleNamespace(select_plan=stub_select, uq_wrapper=None, _uq_wrapper=None, config=None)
    sim.recommender = sim._recommender = rec
    if name in REFERENCES or name == "ceiling-closed":   # rung 3's selection stubbed as the references'
        sim._select_plan = stub_reference
    if name == "two_tower":
        sim._select_plan = stub_select
    if hasattr(sim, "_evaluate_and_export"):
        sim._evaluate_and_export = lambda *a, **k: {}
    else:
        sim.evaluator = types.SimpleNamespace(evaluate=lambda **k: {}, export_spss_csv=lambda **k: None)
        # The rungs inherit OracleSimulation.simulate, which looks its writers up in oracle_simulation, so
        # they are stubbed there for a rung (where they are looked up).
        where = importlib.import_module("src.simulation.oracle_simulation") if name in RUNGS else module
        for writer in ("_write_by_type_csv", "_write_by_phase_csv", "_write_full_report"):
            mp.setattr(where, writer, lambda *a, **k: None)
    return module, sim


def run(name, sim, runners, r):
    if name in RUNGS:   # each runner's picks under type_blind's start schedule
        from src.simulation import reference_rungs as RR
        from src.simulation import type_blind as TB
        sim.schedule = RR.RungSchedule.of(MEMBER, {p.runner_id: RR.start_picks(p, TB.Schedule.start())
                                                   for p in runners})
    sim._simulation = list(runners)
    sim._split = ([], list(runners))
    with contextlib.redirect_stdout(io.StringIO()):
        if type(sim).__name__ == "TFNConfigSimulation":
            sim.simulate(list(runners), [], seed=r)
        else:
            sim.simulate(seed=r)


def store_digest(sim) -> str:
    store = getattr(sim, "store", None) or sim._store
    logs = store.load_all_runners()
    return hashlib.sha256(repr(sorted((rid, [sorted((k, v) for k, v in vars(e).items() if k != "log_id") for e in es])
                                      for rid, es in logs.items())).encode()).hexdigest()


def spy_mornings(mp, sim):
    """Each morning's reading, recomputed independently of the driver's file: (runner, day) -> the performance of
    the same state the reading is computed from (SimulatedPhysiology.state at the session's activity type). Only the
    run's own physiology is recorded: the oracle's counterfactual weeks read forks of it."""
    seen = {}
    real = rp.SimulatedPhysiology.reading

    def reading(self, week_number, day_number, activity_type):
        out = real(self, week_number, day_number, activity_type)
        cohort = getattr(sim, "_physiology", None)
        if cohort is not None and cohort._by_runner.get(self.runner_id) is self:
            seen.setdefault(self.runner_id, {})[rp.day_index(week_number, day_number)] = \
                float(self.state(week_number, day_number, activity_type).performance)
        return out

    mp.setattr(rp.SimulatedPhysiology, "reading", reading)
    return seen


@pytest.mark.parametrize("name", DRIVERS)
def test_every_driver_writes_its_race_day_file(name, runners, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    t, r = (1042, 43) if name in ("xgb", "TFN-noG", "oracle") else (42, 42)   # two of the seed pairs, both reached
    _, sim = build(name, t, monkeypatch)
    mornings = spy_mornings(monkeypatch, sim)
    run(name, sim, runners, r)
    path = tmp_path / "data" / "race_day" / f"{name}__{MEMBER}__study__t{t}_r{r}.json"
    assert sim.race_day_file == os.path.join("data", "race_day", path.name)
    assert path.is_file() and E.manifest_path(path).is_file()
    rf = E.read_runner_file(path, member=MEMBER, cohort="study", arm=name, seed_pair=(t, r))
    assert [row.runner_id for row in rf.rows] == [p.runner_id for p in runners]
    for other in ({"member": "C300-monotone"}, {"cohort": "confirmatory"}, {"seed_pair": (2042, 44)}):
        with pytest.raises(E.RecordRefused):          # another member's, cohort's or seed pair's file is refused
            E.read_runner_file(path, **{"member": MEMBER, "cohort": "study", "arm": name, "seed_pair": (t, r),
                                        **other})
    for p, row in zip(runners, rf.rows):
        phys = sim._physiology.of(p)
        race = float(phys.race_day_state().performance)
        assert row.raceday_performance == race
        assert row.floored_raceday == (race == 0.0)
        assert row.vdot0 == runner_vdot(p)                                     # against the profile
        assert sorted(mornings[p.runner_id]) == [float(d) for d in range(140)]  # every morning, t = 0 to 139
        assert row.min_start_of_day_performance == min(min(mornings[p.runner_id].values()), race)   # and t = 140
    manifest = json.loads(E.manifest_path(path).read_bytes())
    assert (manifest["arm"], manifest["member"], manifest["cohort"], manifest["world"],
            manifest["central_optimum_au_per_day"], manifest["training_seed"], manifest["replicate_seed"]) == \
        (name, MEMBER, "study", "turnover", 300.0, t, r)
    for key in ("profiles_sha256", "generator_sha256", "generator_sources", "python", "numpy"):
        assert key in manifest
    assert manifest["generator_sha256"] is not None
    assert f"src/simulation/{DRIVERS[name][0]}.py" in manifest["generator_sources"]


@pytest.mark.parametrize("name", DRIVERS)
def test_writing_the_file_changes_no_other_output(name, runners, tmp_path, monkeypatch):
    from src.simulation import race_day_record

    digests = {}
    for writes in (True, False):
        where = tmp_path / ("with" if writes else "without")
        where.mkdir()
        monkeypatch.chdir(where)
        with monkeypatch.context() as mp:
            if not writes:
                mp.setattr(race_day_record, "write", lambda *a, **k: None)
            _, sim = build(name, 42, mp)
            run(name, sim, runners, 42)
            digests[writes] = store_digest(sim)
        assert (where / "data" / "race_day").is_dir() == writes
    assert digests[True] == digests[False]


def test_no_file_outside_the_design(runners, test_cohort, tmp_path, monkeypatch):
    """No file can be named for a run outside the declared seed pairs, the six members or the registered cohorts, so none is written, and
    the driver says why. A run with no replicate seed (the modules' own CLI) is not the declared pair (42, 42)."""
    monkeypatch.chdir(tmp_path)
    cases = [({}, 7, runners, "seed pair"), ({}, None, runners, "seed pair"),
             ({"central_optimum_au_per_day": 325.0}, 42, runners, "member"),
             ({}, 42, test_cohort[:2], "cohort")]
    for kw, r, who, why in cases:
        _, sim = build("logreg", 42, monkeypatch, **kw)
        run("logreg", sim, who, r)
        assert sim.race_day_file is None and why in sim.race_day_not_written
    assert not (tmp_path / "data" / "race_day").exists()


def test_a_reference_takes_its_seed_pair_from_the_replicate_seed(runners, tmp_path, monkeypatch):
    # heuristic and the oracle take no training seed: "their cells are the same runs" (replicate_matrix.py). Under
    # the one-to-one pairs, the replicate seed names the pair.
    monkeypatch.chdir(tmp_path)
    _, sim = build("heuristic", None, monkeypatch)
    run("heuristic", sim, runners, 45)
    assert os.path.basename(sim.race_day_file) == f"heuristic__{MEMBER}__study__t3042_r45.json"


def test_a_runner_without_every_morning_is_refused(runners):
    from src.simulation import race_day_record
    from src.simulation.runner_physiology import PhysiologyCohort

    cohort = PhysiologyCohort()
    phys = cohort.of(runners[0])
    for day in range(139):                                   # day 139's morning is never read
        phys.reading(day // 7 + 1, day % 7 + 1, "rest")
    with pytest.raises(E.RecordRefused):
        race_day_record.runner_row(phys, runners[0])
    phys.reading(20, 7, "rest")
    row = race_day_record.runner_row(phys, runners[0])
    assert row.runner_id == runners[0].runner_id and row.vdot0 == runner_vdot(runners[0])
    with pytest.raises(E.RecordRefused):                    # a runner the run never drew
        race_day_record.runner_row(cohort.of(runners[1]), runners[1])


def test_the_cohort_and_seed_pair_are_read_from_the_seed_lists():
    from src.simulation import race_day_record as R

    assert R.cohort_of(["r00000", "r02999"]) == "study"
    assert R.cohort_of(["r2000000", "r2002999"]) == "confirmatory"
    assert R.cohort_of(["r1100000"]) is None and R.cohort_of(["r3000000"]) is None
    with pytest.raises(E.RecordRefused):
        R.cohort_of(["r00048", "r2000001"])                  # two cohorts in one run
    assert R.seed_pair_of(1042, 43) == (1042, 43) and R.seed_pair_of(42, 43) is None
    assert R.seed_pair_of(None, 46) == (4042, 46) and R.seed_pair_of(None, 47) is None
    assert R.seed_pair_of(42, None) is None


def test_race_day_enters_the_minimum(runners):
    """t = 140 is inside "the minimum start-of-day performance over t = 0 to 140": a constructed runner whose race-day
    performance is below every morning's has it as the minimum (none of the real runs above has
    such a runner, so they cannot tell)."""
    from src.simulation import race_day_record

    def phys(race):
        return types.SimpleNamespace(morning_days_read=set(race_day_record.MORNINGS), morning_performance_min=0.9,
                                     race_day_state=lambda: types.SimpleNamespace(performance=race))

    assert race_day_record.runner_row(phys(0.5), runners[0]).min_start_of_day_performance == 0.5
    assert race_day_record.runner_row(phys(1.1), runners[0]).min_start_of_day_performance == 0.9
    floored = race_day_record.runner_row(phys(0.0), runners[0])
    assert floored.floored_raceday and floored.min_start_of_day_performance == 0.0
