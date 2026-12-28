"""
test_tfn_output_reuse.py
------------------------
The TFN family's run() never skips the simulation because the evaluation store already holds the expected number of
entries; re-evaluating existing logs is an explicit, keyword-only opt-in that no state on disk can select.

Constructed at each of the four arms (TFN, and the no-constraint,
no-fitness and no-physio ablations), with an evaluation store written by a
real generator at exactly the expected count, and run()'s training,
simulation and evaluation replaced by recorders, so what is tested is run()'s
own control flow:
  default  called with default arguments, matching count -> trains and simulates;
  asked    when requested -> re-evaluates the existing logs, nothing simulated; not
           asked -> simulates whatever the store holds, and never reads it;
           a value other than True/False, a positional value, an incomplete
           store, or force_restart together -> refused;
  the signature: keyword-only, default the literal False; and the TFN
  orchestrator passes it through.
"""

import importlib
import inspect
import os
import shutil
import types

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pytest

OPT_IN = "reevaluate_existing_logs"

ARMS = [
    ("tfn",               "src.simulation.tfn_simulation",               "TFNConfigSimulation"),
    ("tfn_no_constraint", "src.simulation.tfn_no_constraint_simulation", "TFNNoConstraintSimulation"),
    ("tfn_no_fitness",    "src.simulation.tfn_no_fitness_simulation",    "TFNNoFitnessSimulation"),
    ("tfn_no_physio",     "src.simulation.tfn_no_physio_simulation",     "TFNNoPhysioSimulation"),
]
arms = pytest.mark.parametrize("arm", ARMS, ids=[a[0] for a in ARMS])


@pytest.fixture(scope="module")
def split(test_cohort):
    from src.simulation.training_split import build_training_split
    training, simulation = build_training_split(test_cohort)
    return test_cohort, training[:2], simulation[:2]


@pytest.fixture(scope="module")
def full_store(split, tmp_path_factory):
    """Evaluation logs for the two simulation runners at the full count, by a real generator."""
    from src.constraints.constraint_layer import ConstraintLayer
    from src.simulation import logreg_simulation as lr
    _, _, simulation = split
    d = str(tmp_path_factory.mktemp("full") / "logs")
    saved = lr.TRAINING_DIR
    lr.TRAINING_DIR = d
    try:
        lr.LogRegSimulation._generate_training_logs(types.SimpleNamespace(constraint=ConstraintLayer()),
                                                    simulation)
    finally:
        lr.TRAINING_DIR = saved
    return d


def entries(d):
    from src.data_gen.log_store import LogStore
    return sum(len(v) for v in LogStore(log_dir=d).load_all_runners().values())


class Rig:
    """One arm's run(), with training, simulation and evaluation replaced by recorders."""

    def __init__(self, arm, split, log_dir):
        from src.data_gen.log_store import LogStore
        name, mod_name, cls_name = arm
        self.mod = importlib.import_module(mod_name)
        self.cls = getattr(self.mod, cls_name)
        all_profiles, training, simulation = split
        self.expected = len(simulation) * self.mod.SIMULATION_WEEKS * self.mod.DAYS_PER_WEEK
        self.log_dir = log_dir
        self.calls = []
        s = self.cls.__new__(self.cls)
        store = LogStore(log_dir=log_dir)
        s._evaluate_and_export = lambda *args: self._record("evaluate", args)
        if name == "tfn":
            s.store, s.label = store, "TFN"
            s.train = lambda *a, **k: self._record("train")
            s.simulate = lambda *a, **k: self._record("simulate")
            self.call = lambda *args, **kw: s.run(all_profiles, training, simulation, *args, **kw)
        else:
            s._store = store
            s._prepare_data = lambda: (all_profiles, training, simulation)
            s._train = lambda *a, **k: self._record("train")
            s.simulate = lambda *a, **k: self._record("simulate")
            self.call = lambda *args, **kw: s.run(*args, **kw)

    def _record(self, what, args=None):
        self.calls.append(what if args is None else (what, args))
        return what

    def names(self):
        return [c if isinstance(c, str) else c[0] for c in self.calls]


def rig_with(arm, split, tmp_path, store_from=None, copies=1):
    d = str(tmp_path / "eval_logs")
    if store_from:
        shutil.copytree(store_from, d)
        if copies == 2:                                   # an over-full store: every file doubled
            import json
            for f in os.listdir(d):
                if f.endswith(".json"):
                    p = os.path.join(d, f)
                    with open(p, encoding="utf-8") as fh:
                        e = json.load(fh)
                    with open(p, "w", encoding="utf-8") as fh:
                        json.dump(e + e, fh)
    return Rig(arm, split, d)


@arms
def test_simulates_when_count_matches(arm, split, full_store, tmp_path):
    """Evaluation logs present at exactly the expected count, default arguments -> simulates."""
    rig = rig_with(arm, split, tmp_path, full_store)
    assert entries(rig.log_dir) == rig.expected
    result = rig.call()
    print(f"[{arm[0]}] store at the expected {rig.expected} entries, default run(): calls {rig.names()}")
    assert rig.names() == ["train", "simulate"] and result == "simulate", \
        f"{arm[0]}: run() skipped the simulation on a matching count"


@arms
def test_reuses_when_asked(arm, split, full_store, tmp_path):
    """Asked explicitly, store complete -> re-evaluates the logs on disk, simulates nothing."""
    rig = rig_with(arm, split, tmp_path, full_store)
    result = rig.call(**{OPT_IN: True})
    print(f"[{arm[0]}] {OPT_IN}=True: calls {rig.names()}")
    assert rig.names() == ["evaluate"] and result == "evaluate"
    assert rig.calls[0][1][0] == []                       # the old branch's call, unchanged
    assert entries(rig.log_dir) == rig.expected           # the logs it evaluated, untouched


@arms
def test_not_asked_simulates_whatever_is_on_disk(arm, split, full_store, tmp_path, monkeypatch):
    """Not asked -> simulates for an empty, partial, complete or over-full store,
    and the store is never read on that path, so no state on disk can select the reuse."""
    from src.data_gen.log_store import LogStore
    reads = []
    orig = LogStore.load_all_runners

    def spy(self):
        reads.append(self.log_dir)
        return orig(self)
    seen = {}
    for state, src, copies in (("empty", None, 1), ("complete", full_store, 1), ("over-full", full_store, 2)):
        rig = rig_with(arm, split, tmp_path / state, src, copies)
        monkeypatch.setattr(LogStore, "load_all_runners", spy)
        rig.call()
        monkeypatch.setattr(LogStore, "load_all_runners", orig)
        seen[state] = rig.names()
    partial = rig_with(arm, split, tmp_path / "partial", full_store)
    first = sorted(f for f in os.listdir(partial.log_dir) if f.endswith(".json"))[0]
    os.remove(os.path.join(partial.log_dir, first))
    monkeypatch.setattr(LogStore, "load_all_runners", spy)
    partial.call()
    monkeypatch.setattr(LogStore, "load_all_runners", orig)
    seen["partial"] = partial.names()
    print(f"[{arm[0]}] not asked: {seen}; store reads on the default path: {len(reads)}")
    assert all(v == ["train", "simulate"] for v in seen.values()), f"{arm[0]}: {seen}"
    assert reads == [], f"{arm[0]}: the default path read the evaluation store"


@arms
def test_opt_in_cannot_be_selected_by_accident(arm, split, full_store, tmp_path):
    """Only the literal True, by keyword, on a complete store, without force_restart."""
    rig = rig_with(arm, split, tmp_path, full_store)
    for value in (1, "yes", "True", None, 1.0):
        with pytest.raises(TypeError, match=f"{OPT_IN} must be True or False"):
            rig.call(**{OPT_IN: value})
    with pytest.raises(ValueError, match="force_restart"):
        rig.call(force_restart=True, **{OPT_IN: True})
    assert entries(rig.log_dir) == rig.expected, "a refused request cleared the store"
    with pytest.raises(TypeError):
        rig.call(False, True)                             # positionally: not accepted
    partial = rig_with(arm, split, tmp_path / "partial", full_store)
    first = sorted(f for f in os.listdir(partial.log_dir) if f.endswith(".json"))[0]
    os.remove(os.path.join(partial.log_dir, first))
    with pytest.raises(ValueError, match="entries"):
        partial.call(**{OPT_IN: True})
    print(f"[{arm[0]}] refused: non-bool values, force_restart together, positional, incomplete store; "
          f"calls made {rig.calls + partial.calls}")
    assert rig.calls == [] and partial.calls == [], "a refused request evaluated or simulated"


@arms
def test_opt_in_is_keyword_only_and_off_by_default(arm):
    mod = importlib.import_module(arm[1])
    p = inspect.signature(getattr(mod, arm[2]).run).parameters.get(OPT_IN)
    assert p is not None, f"{arm[0]}: run() has no {OPT_IN}"
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is False


def test_tfn_orchestrator_passes_the_opt_in_through(split, monkeypatch):
    """TFNSimulation.run(), the TFN arm's top-level entry, passes the opt-in to each configuration -- False by default."""
    from src.simulation import tfn_simulation as m
    seen = []
    monkeypatch.setattr(m.TFNSimulation, "prepare", lambda self: split)
    monkeypatch.setattr(m, "TFNConfigSimulation", lambda config, seed, world=None, central_optimum_au_per_day=None:
                        types.SimpleNamespace(
        run=lambda **kw: seen.append(kw.get(OPT_IN, "absent")) or {}))
    orch = m.TFNSimulation.__new__(m.TFNSimulation)
    orch.seed = 0
    orch.run(configs=["TFN"])
    orch.run(configs=["TFN"], **{OPT_IN: True})
    print(f"[tfn] orchestrator passed through: {seen}")
    assert seen == [False, True]
