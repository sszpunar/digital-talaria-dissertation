"""
test_evaluation_store_cleared.py
--------------------------------
Every run() empties its evaluation store before simulating.

LogStore.append reads a runner's existing file and adds to it, so without that
a second run() would evaluate two runs' logs as one. This holds in all six arms, the three TFN
ablations and both references.

Constructed at each of the simulation classes, with run()'s
prepare/train steps replaced by no-ops and simulate() replaced by a stand-in
that appends exactly one simulation's entries through the arm's own LogStore:
  run() twice, default arguments -> the store holds the expected entries, not twice them;
  every class under src/simulation that has a run() and a simulate() is in the list (introspection), so none
  is left out;
  force_restart=True -> clear_all is called once per run(), on the evaluation store and on no other directory.
TFN's full_report.txt header reads report keys; checked on a constructed evaluation whose true mean adherence is
0.7500 by construction (every adherence_score set to 0.75) -- no arm's
statistic.
"""

import dataclasses
import importlib
import inspect
import json
import os
import shutil
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

# (id, module, class, shape of run())
ARMS = [
    ("logreg",            "src.simulation.logreg_simulation",            "LogRegSimulation",          "baseline"),
    ("xgb",               "src.simulation.xgb_simulation",               "XGBSimulation",             "baseline"),
    ("sasrec",            "src.simulation.sasrec_simulation",            "SASRecSimulation",          "baseline"),
    ("transformer",       "src.simulation.transformer_simulation",       "TransformerSimulation",     "baseline"),
    ("two_tower",         "src.simulation.two_tower_simulation",         "TwoTowerSimulation",        "baseline"),
    ("tfn",               "src.simulation.tfn_simulation",               "TFNConfigSimulation",       "tfn"),
    ("tfn_no_constraint", "src.simulation.tfn_no_constraint_simulation", "TFNNoConstraintSimulation", "ablation"),
    ("tfn_no_fitness",    "src.simulation.tfn_no_fitness_simulation",    "TFNNoFitnessSimulation",    "ablation"),
    ("tfn_no_physio",     "src.simulation.tfn_no_physio_simulation",     "TFNNoPhysioSimulation",     "ablation"),
    ("oracle",            "src.simulation.oracle_simulation",            "OracleSimulation",          "baseline"),
    ("heuristic",         "src.simulation.oracle_simulation",            "HeuristicSimulation",       "baseline"),
    ("xgb_fixed",         "src.simulation.xgb_fixed_simulation",         "XGBFixedSimulation",        "baseline"),
    ("logreg_interaction", "src.simulation.logreg_interaction_simulation", "LogRegInteractionSimulation", "baseline"),
    ("type_blind",        "src.simulation.type_blind_simulation",        "TypeBlindSimulation",       "baseline"),   # the oracle's run(), as the heuristic's
    ("ceiling_open",      "src.simulation.reference_rungs_simulation",   "OpenLoopSimulation",        "baseline"),   # the oracle's run()
    ("ceiling_closed",    "src.simulation.reference_rungs_simulation",   "ClosedLoopSimulation",      "baseline"),   # the oracle's run()
    ("rung_base",         "src.simulation.reference_rungs_simulation",   "_RungDriver",               "baseline"),   # the rungs' shared base
    ("logreg_interaction_shared", "src.simulation.logreg_interaction_simulation", "LogRegInteractionSharedSimulation",
     "baseline"),   # the side variant, the interaction arm's run()
]
arms = pytest.mark.parametrize("arm", ARMS, ids=[a[0] for a in ARMS])


def generate(profiles, d):
    """Logs for these profiles, 20 weeks, by a real generator (logreg's rule-based one)."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import logreg_simulation as lr
    saved = lr.TRAINING_DIR
    lr.TRAINING_DIR = d
    try:
        lr.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()),
                                                    list(profiles))
    finally:
        lr.TRAINING_DIR = saved
    return d


@pytest.fixture(scope="module")
def split(test_cohort):
    from src.simulation.training_split import build_training_split
    training, simulation = build_training_split(test_cohort)
    return test_cohort, training[:2], simulation[:2]


@pytest.fixture(scope="module")
def one_simulation(split, tmp_path_factory):
    """One simulation's entries for the two simulation runners, as PerformanceLogs."""
    from src.data_gen.log_store import LogStore
    d = generate(split[2], str(tmp_path_factory.mktemp("one") / "logs"))
    return LogStore(log_dir=d).load_all_runners()


def entries(d):
    from src.data_gen.log_store import LogStore
    return sum(len(v) for v in LogStore(log_dir=d).load_all_runners().values())


class Rig:
    """One class's run(), with its training stubbed and simulate() appending one simulation's entries."""

    def __init__(self, arm, split, logs, log_dir):
        from src.data_gen.log_store import LogStore
        _, mod_name, cls_name, shape = arm
        cls = getattr(importlib.import_module(mod_name), cls_name)
        all_profiles, training, simulation = split
        s = cls.__new__(cls)
        store = LogStore(log_dir=log_dir)
        self.log_dir, self.expected = log_dir, sum(len(v) for v in logs.values())

        def simulate(*a, **k):
            # Buffered, as every real simulate() is (test cost only):
            # unbuffered, each append re-read and rewrote the runner's file.
            with store.buffered():
                for runner_logs in logs.values():
                    store.append_many(runner_logs)
            return "simulated"
        s.simulate = simulate
        s._evaluate_and_export = lambda *a: "evaluated"
        if shape == "baseline":
            s.store = store
            s.prepare = lambda: None
            self.call = lambda **kw: s.run(**kw)
        elif shape == "tfn":
            s.store, s.label = store, "TFN"
            s.train = lambda *a, **k: None
            self.call = lambda **kw: s.run(all_profiles, training, simulation, **kw)
        else:
            s._store = store
            s._prepare_data = lambda: (all_profiles, training, simulation)
            s._train = lambda *a, **k: None
            self.call = lambda **kw: s.run(**kw)


@arms
def test_second_run_does_not_append(arm, split, one_simulation, tmp_path):
    """run() twice, default arguments -> one simulation's entries, not two."""
    rig = Rig(arm, split, one_simulation, str(tmp_path / "eval_logs"))
    rig.call()
    first = entries(rig.log_dir)
    rig.call()
    second = entries(rig.log_dir)
    print(f"[{arm[0]}] expected {rig.expected}: after run() 1 -> {first}, after run() 2 -> {second}")
    assert first == rig.expected
    assert second == rig.expected, f"{arm[0]}: the second run() appended ({second} = {second / rig.expected:.0f} x expected)"


@arms
def test_force_restart_clears_the_evaluation_store_only(arm, split, one_simulation, tmp_path, monkeypatch):
    """force_restart=True -> one clear_all per run(), on the evaluation store alone."""
    from src.data_gen.log_store import LogStore
    cleared = []
    orig = LogStore.clear_all

    def spy(self):
        cleared.append(os.path.normcase(os.path.abspath(self.log_dir)))
        return orig(self)
    monkeypatch.setattr(LogStore, "clear_all", spy)
    rig = Rig(arm, split, one_simulation, str(tmp_path / "eval_logs"))
    rig.call(force_restart=True)
    rig.call(force_restart=True)
    me = os.path.normcase(os.path.abspath(rig.log_dir))
    print(f"[{arm[0]}] force_restart twice: clear_all on the evaluation store {cleared.count(me)} time(s), "
          f"elsewhere {len(cleared) - cleared.count(me)}; entries {entries(rig.log_dir)} (expected {rig.expected})")
    assert cleared == [me, me]
    assert entries(rig.log_dir) == rig.expected


def test_every_simulating_class_is_covered():
    """Every class under src/simulation with a run() and a simulate() is in ARMS."""
    import pkgutil
    import src.simulation as pkg
    found = set()
    for info in pkgutil.iter_modules(pkg.__path__):
        if not info.name.endswith("_simulation"):
            continue
        mod = importlib.import_module(f"src.simulation.{info.name}")
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and callable(getattr(cls, "run", None)) \
                    and callable(getattr(cls, "simulate", None)):
                found.add((mod.__name__, name))
    covered = {(a[1], a[2]) for a in ARMS}
    print(f"classes with run() and simulate(): {sorted(n for _, n in found)}")
    assert found == covered, f"not covered: {sorted(found - covered)}; listed but absent: {sorted(covered - found)}"


def test_tfn_report_header_reads_the_evaluators_keys(test_cohort, tmp_path, monkeypatch):
    """The header's mean adherence and runner count come from keys Evaluator.evaluate returns."""
    from src.evaluation import evaluator
    from src.evaluation.evaluator import Evaluator
    from src.simulation import tfn_simulation as m
    # The cohort's own live ids, with the evaluator's profile index set to these two runners: the per-type cut
    # looks each id up there.
    runners = list(test_cohort[:2])
    monkeypatch.setattr(evaluator, "_PROFILE_INDEX", {r.runner_id: r for r in runners})
    d = generate(runners, str(tmp_path / "logs"))
    for f in os.listdir(d):
        if f.endswith(".json"):
            p = os.path.join(d, f)
            with open(p, encoding="utf-8") as fh:
                e = json.load(fh)
            for row in e:
                row["adherence_score"] = 0.75          # the true mean is 0.7500 by construction
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(e, fh)
    report = Evaluator(log_dir=d, eval_dir=str(tmp_path / "eval")).evaluate(
        runner_ids=[r.runner_id for r in runners])
    path = str(tmp_path / "full_report.txt")
    m._write_full_report(report, [], "TFN", path)
    with open(path, encoding="utf-8") as fh:
        header = [line.rstrip("\n") for line in fh if line.startswith(("Overall mean adherence", "Runners evaluated"))]
    print(f"[tfn] constructed fixture (2 runners, every adherence_score 0.75): header {header}")
    assert header == ["Overall mean adherence: 0.7500", "Runners evaluated:      2"]
