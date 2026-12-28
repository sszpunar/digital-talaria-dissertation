"""
The override mechanism (src/simulation/settings_override.py), each property with a plant that breaks it.

M1  At the defaults nothing moves: applied(Settings()) changes no module attribute, the manifest is unchanged, and a
    training-log generation's files are byte-identical with and without it, in both worlds.
M2  Every constant set to its own default value (the drift table re-derived) leaves the logs byte-identical too.
M3  Each override reaches the quantity it names (its reader returns another value) and nothing else (exactly its
    attribute moves among every module-level value of the modules it could touch, the drift table only for
    NON_RUNNING_SESSION_MIN), and is restored after.
M4  The drift table follows its rule: at the defaults it is the frozen table (T7, through src); under
    NON_RUNNING_SESSION_MIN its two non-running entries follow; only that constant of the registry moves it; and
    overrides without it are refused.
M5  The manifests record the overrides (k and rho among them) and nothing at the defaults; require_training_logs
    refuses a store made under other overrides, or under none when some are in force.
M6  A fresh process installs the settings its environment carries, and nothing when it carries none.
M7  Refusals: an unknown constant, a value of the wrong kind, a second install; restoration after an exception.

STRENGTH_AEROBIC_FRACTION is one registry entry, with its reader
(_strength_physiology); M1 to M7 cover it as they cover every entry. Its own properties are
tests/test_strength_aerobic_fraction.py.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from src.data_gen import plan_catalog as pc
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt
from src.simulation import run_world
from src.simulation import runner_physiology as rp
from src.simulation import settings_override as so
from src.data_gen import log_provenance
from tests import leak_harness as LH

ROOT = Path(__file__).resolve().parents[1]
WATCHED = (am, gt, pc, rp, run_world)
N_LOG_RUNNERS = 6


def _eq(a, b) -> bool:
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:
        return repr(a) == repr(b)


def _snapshot() -> dict:
    """Every module-level value of the watched modules: the object, a deep copy, and whether the value compares
    equal to its own copy (a value that does not, such as __future__'s feature objects, is compared by identity)."""
    out = {}
    for m in WATCHED:
        for k, v in vars(m).items():
            if k.startswith("__") or callable(v) or isinstance(v, types.ModuleType):
                continue
            try:
                c = copy.deepcopy(v)
            except Exception:
                c = None
            out[(m.__name__, k)] = (v, c, c is not None and _eq(v, c))
    return out


def _moved(before: dict, after: dict) -> set:
    moved = set()
    for k in before.keys() | after.keys():
        if k not in before or k not in after:
            moved.add(k)
            continue
        ref, c, comparable = before[k]
        cur = after[k][0]
        if (not _eq(cur, c)) if comparable else (cur is not ref):
            moved.add(k)
    return moved


def _other_value(name: str):
    """A value of the declared sweep other than the default: its far endpoint, or the other category or pair."""
    c = so.REGISTRY[name]
    d = so.default(name)
    if c.kind == "float":
        lo, hi = so.endpoints(name)
        return hi if abs(hi - d) >= abs(lo - d) else lo
    return next(v for v in getattr(sys.modules[c.module], c.sweep) if v != d)


@pytest.fixture(scope="module")
def default_table(test_cohort):
    return so.derive_drift_reference_table(test_cohort)


def _with_table(settings: so.Settings, table: dict) -> so.Settings:
    return dataclasses.replace(settings, drift_reference_min=tuple(sorted(table.items())))


def _log_files(d: str) -> dict:
    return {p.name: p.read_bytes() for p in sorted(Path(d).iterdir()) if p.is_file()}


def _gen(profiles, d, world):
    """The production generator's logs (leak_harness.gen_logs), and the files it wrote, by name."""
    os.makedirs(d)
    return LH.gen_logs(profiles, d, world=world), _log_files(d)


def _same_logs(a, b) -> bool:
    """Every entry equal on every field but log_id (a fresh id per generation; leak_harness.log_diff's rule)."""
    differing, compared = LH.log_diff(a, b)
    return compared > 0 and differing == 0 and set(a) == set(b)


# ---------------------------------------------------------------------------------------------------- the readers
def _reading(**kw):
    return dataclasses.replace(rp.PhysiologyReading.neutral(), **kw)


TAPER_WEEK = next(w for w in range(1, 21) if MARATHON_PHASE_SCHEDULE[w] == "taper")


def _non_running_minutes(profiles):
    return sorted({d["prescribed_duration_min"] for p in profiles for w in range(1, 21)
                   for d in pc.build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                   if d["prescribed_activity_type"] in ("cross_train", "strength_train")})


def _physiology(profiles):
    """Per runner: the drawn gain, and the economy factor and performance read after six weeks of running then
    four without (so the volume term, its fade and its history multiplier all enter)."""
    cohort = rp.PhysiologyCohort()
    out = []
    for p in profiles:
        ph = cohort.of(p)
        for w in range(1, 7):
            for day in (1, 2, 3, 5, 6):
                ph.record(w, day, "easy_run", 4.0, 9.0, 85.0, "full")
        s = ph.state(10, 7, "easy_run")
        out.append((ph.params.heritage_gain_ml, s.economy_factor, s.performance))
    return out


def _k_physiology(profiles):
    """Per runner, K and the economy factor on day 3 of week 8 after six weeks of running and one
    without, where the three declared K conventions give three different K (the last 7 days hold no running, the
    last 28 days some, the block to date all of it)."""
    cohort = rp.PhysiologyCohort()
    out = []
    for p in profiles:
        ph = cohort.of(p)
        for w in range(1, 7):
            for day in (1, 2, 3, 5, 6):
                ph.record(w, day, "easy_run", 4.0, 9.0, 85.0, "full")
        s = ph.state(8, 3, "easy_run")
        out.append((s.running_km_per_week, s.economy_factor, s.performance))
    return out


def _strength_physiology(profiles):
    """Per runner, fitness and performance read after six weeks of easy runs with a strength session
    each week, so the strength aerobic fraction f (a strength session's low-channel dose) enters. The cohort reads f at its construction."""
    cohort = rp.PhysiologyCohort()
    out = []
    for p in profiles:
        ph = cohort.of(p)
        for w in range(1, 7):
            for day in (1, 2, 3, 5):
                ph.record(w, day, "easy_run", 4.0, 9.0, 85.0, "full")
            ph.record(w, 6, "strength_train", 6.0, 0.0, 45.0, "full")
        s = ph.state(10, 7, "easy_run")
        out.append((s.fitness_low, s.fatigue_low, s.performance))
    return out


READERS = {
    "FATIGUE_EXECUTION_GAIN": lambda P: am.fatigue_execution_factor(_reading(fatigue_term=1.0)),
    "SKIP_RATE": lambda P: [am.skip_propensity(p.runner_id) for p in P],
    "MAKEUP_RATE": lambda P: [am.makeup_tendency(p.runner_id) for p in P],
    "OVERRUN_RATE": lambda P: [am.overrun_tendency(p.runner_id) for p in P],
    "TAPER_BADWEEK_FACTOR": lambda P: [am.badweek_threshold(0.9, p.runner_id, TAPER_WEEK) for p in P],
    "RPE_DRIFT_PER_HOUR": lambda P: am.rpe_drift("easy_run", 200.0),
    "NON_RUNNING_SESSION_MIN": _non_running_minutes,
    "VOLUME_ECONOMY_SLOPE": _physiology,
    "VOLUME_ECONOMY_FADE_CONVENTION": _physiology,
    "HERITAGE_GAIN_SCALE": _physiology,
    "VOLUME_ECONOMY_HISTORY_RATIO": _physiology,
    "HERITAGE_GAIN_FLOOR_ML": _physiology,
    "VOLUME_ECONOMY_K_CONVENTION": _k_physiology,
    "STRENGTH_AEROBIC_FRACTION": _strength_physiology,
}
# OVERRUN_SIZE is read inside simulate_adherence only (adherence_model.py, "lo, hi = OVERRUN_SIZE"): its reader is
# the training-log generator itself (test_overrun_size_reaches_the_logs).


def test_the_registry_is_every_named_constant_and_each_has_a_reader():
    assert set(READERS) | {"OVERRUN_SIZE"} == set(so.REGISTRY)
    for name, c in so.REGISTRY.items():
        m = sys.modules[c.module] if c.module in sys.modules else __import__(c.module, fromlist=["x"])
        assert hasattr(m, name) and hasattr(m, c.sweep), name
        assert c.named_by
        if c.kind == "float":
            lo, hi = so.endpoints(name)
            assert lo <= float(getattr(m, name)) <= hi, name
    assert so.Settings().central_optimum_au_per_day == run_world.DEFAULT_C
    assert so.Settings().world == run_world.DEFAULT.value


# ---------------------------------------------------------------------------------------------------- M1, M2
@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_nothing_installed_changes_nothing(test_cohort, tmp_path, world):
    profiles = test_cohort[:N_LOG_RUNNERS]
    plain, plain_files = _gen(profiles, str(tmp_path / "plain"), world)
    before = _snapshot()
    with so.applied(so.Settings(world=world)):
        assert _moved(before, _snapshot()) == set()
        assert run_world.manifest_fields(world) == {"world": world,
                                                    "central_optimum_au_per_day": run_world.DEFAULT_C}
        assert so.manifest_overrides() == {}
        inside, inside_files = _gen(profiles, str(tmp_path / "inside"), world)
    assert _moved(before, _snapshot()) == set()
    assert _same_logs(plain, inside)
    manifest = log_provenance.MANIFEST_NAME
    assert set(inside_files) == set(plain_files) and inside_files[manifest] == plain_files[manifest]


@pytest.mark.parametrize("world", ["turnover", "monotone"])
def test_every_constant_at_its_default_leaves_the_logs_bit_identical(test_cohort, tmp_path, world, default_table):
    profiles = test_cohort[:N_LOG_RUNNERS]
    plain, plain_files = _gen(profiles, str(tmp_path / "plain"), world)
    at_defaults = {n: so.default(n) for n in so.REGISTRY}
    s = so.Settings.of(world, overrides=at_defaults)
    s = _with_table(s, so.derive_drift_reference_table(test_cohort, at_defaults))
    assert dict(s.drift_reference_min) == am.RPE_DRIFT_REFERENCE_MIN
    before = _snapshot()
    with so.applied(s):
        assert _moved(before, _snapshot()) == set()
        inside, inside_files = _gen(profiles, str(tmp_path / "inside"), world)
    assert _same_logs(plain, inside)
    assert set(inside_files) == set(plain_files)


# ---------------------------------------------------------------------------------------------------- M3
@pytest.mark.parametrize("name", sorted(READERS))
def test_each_override_reaches_its_quantity_and_nothing_else(test_cohort, name, default_table):
    profiles = test_cohort[:12]
    value = _other_value(name)
    base = READERS[name](profiles)
    table = so.derive_drift_reference_table(test_cohort[:400], {name: value}) if name == "NON_RUNNING_SESSION_MIN" \
        else default_table
    s = _with_table(so.Settings.of(overrides={name: value}), table)
    before = _snapshot()
    with so.applied(s):
        moved = _moved(before, _snapshot())
        reached = READERS[name](profiles)
    expected = {(so.REGISTRY[name].module, name)}
    if name == "NON_RUNNING_SESSION_MIN":
        expected.add((so.DRIFT_TABLE_MODULE, so.DRIFT_TABLE))
    assert moved == expected
    assert reached != base, f"{name} at {value!r} did not reach its reader"
    assert _moved(before, _snapshot()) == set()
    assert READERS[name](profiles) == base


def test_overrun_size_reaches_the_logs(test_cohort, tmp_path, default_table):
    profiles = test_cohort[:N_LOG_RUNNERS]
    os.makedirs(tmp_path / "a")
    plain = LH.gen_logs(profiles, str(tmp_path / "a"))
    s = _with_table(so.Settings.of(overrides={"OVERRUN_SIZE": (1.0, 1.0)}), default_table)
    before = _snapshot()
    with so.applied(s):
        assert _moved(before, _snapshot()) == {(so.REGISTRY["OVERRUN_SIZE"].module, "OVERRUN_SIZE")}
        os.makedirs(tmp_path / "b")
        big = LH.gen_logs(profiles, str(tmp_path / "b"))
    differing, compared = LH.log_diff(plain, big)
    assert compared > 0 and differing > 0
    assert _moved(before, _snapshot()) == set()


# ---------------------------------------------------------------------------------------------------- M4
def test_the_drift_table_is_the_declared_rule(test_cohort, default_table):
    assert default_table == am.RPE_DRIFT_REFERENCE_MIN
    for minutes in so.endpoints("NON_RUNNING_SESSION_MIN"):
        t = so.derive_drift_reference_table(test_cohort[:400], {"NON_RUNNING_SESSION_MIN": minutes})
        assert t["cross_train"] == t["strength_train"] == minutes
    assert pc.NON_RUNNING_SESSION_MIN == 45.0     # restored after each derivation


def test_only_the_session_minimum_moves_the_drift_table(test_cohort):
    profiles = test_cohort[:200]
    base = so.derive_drift_reference_table(profiles)
    moved = {n for n in so.REGISTRY if so.derive_drift_reference_table(profiles, {n: _other_value(n)}) != base}
    assert moved == {"NON_RUNNING_SESSION_MIN"}


def test_overrides_without_the_table_are_refused():
    with pytest.raises(so.SpecificationGap, match="drift table"):
        so.install(so.Settings.of(overrides={"SKIP_RATE": 0.02}))
    assert so.active() is None and am.SKIP_RATE == 0.005


# ---------------------------------------------------------------------------------------------------- M5
def _store(tmp_path, name, settings=None):
    d = tmp_path / name
    d.mkdir()
    if settings is None:
        log_provenance.write_manifest(str(d), {"world": "turnover", **run_world.manifest_fields("turnover")})
    else:
        with so.applied(settings):
            log_provenance.write_manifest(str(d), {**run_world.manifest_fields(settings.world)})
    return str(d)


def test_manifests_record_k_and_rho_and_stores_are_refused_across_overrides(tmp_path, default_table):
    a = _with_table(so.Settings.of(overrides={"HERITAGE_GAIN_SCALE": 0.5, "VOLUME_ECONOMY_HISTORY_RATIO": 1.0}),
                    default_table)
    b = _with_table(so.Settings.of(overrides={"HERITAGE_GAIN_SCALE": 0.5, "VOLUME_ECONOMY_HISTORY_RATIO": 3.223}),
                    default_table)
    with so.applied(a):
        rec = run_world.manifest_fields("turnover")[so.MANIFEST_KEY]
        assert rec["HERITAGE_GAIN_SCALE"] == 0.5 and rec["VOLUME_ECONOMY_HISTORY_RATIO"] == 1.0
        assert rec[so.DRIFT_TABLE] == am.RPE_DRIFT_REFERENCE_MIN
    store_a, store_0 = _store(tmp_path, "a", a), _store(tmp_path, "zero")
    with so.applied(a):
        run_world.require_training_logs(store_a, "turnover")             # its own overrides: accepted
        with pytest.raises(ValueError, match="overrides"):
            run_world.require_training_logs(store_0, "turnover")         # made at the defaults
        assert not log_provenance.manifest_matches(store_0, {**run_world.manifest_fields("turnover")})
    with so.applied(b):
        with pytest.raises(ValueError, match="overrides"):
            run_world.require_training_logs(store_a, "turnover")         # rho differs
    with pytest.raises(ValueError, match="overrides"):
        run_world.require_training_logs(store_a, "turnover")             # nothing in force
    run_world.require_training_logs(store_0, "turnover")                 # the defaults' store, at the defaults


# ---------------------------------------------------------------------------------------------------- M6
_CHILD = ("import json; from src.simulation import settings_override as so, adherence_model as am, "
          "ground_truth_physiology as gt; s = so.install_from_environment(); "
          "print(json.dumps([s is not None, am.SKIP_RATE, gt.HERITAGE_GAIN_SCALE, am.RPE_DRIFT_REFERENCE_MIN]))")


def test_a_fresh_process_installs_what_its_environment_carries(default_table):
    s = _with_table(so.Settings.of(overrides={"SKIP_RATE": 0.02, "HERITAGE_GAIN_SCALE": 0.25}), default_table)
    s = dataclasses.replace(s, drift_reference_min=tuple(sorted({**default_table, "easy_run": 99.9}.items())))
    env = {k: v for k, v in os.environ.items() if k != so.ENV_NAME}
    env["PYTHONPATH"] = str(ROOT)
    run = lambda e: json.loads(subprocess.run([sys.executable, "-B", "-c", _CHILD], cwd=str(ROOT), env=e,
                                              capture_output=True, text=True, check=True).stdout)
    assert run(env) == [False, 0.005, 1.0, am.RPE_DRIFT_REFERENCE_MIN]
    got = run({**env, **so.to_environment(s)})
    assert got[:3] == [True, 0.02, 0.25] and got[3]["easy_run"] == 99.9
    assert so.Settings.from_json(s.to_json()) == s


# ---------------------------------------------------------------------------------------------------- M7
def test_refusals_and_restoration(default_table):
    with pytest.raises(KeyError):
        so.Settings.of(overrides={"NOT_A_CONSTANT": 1.0})
    with pytest.raises(ValueError):
        so.Settings.of(overrides={"SKIP_RATE": float("nan")})
    with pytest.raises(ValueError):
        so.Settings.of(overrides={"VOLUME_ECONOMY_FADE_CONVENTION": "block_to_date"})
    with pytest.raises(ValueError):
        so.Settings.of(overrides={"OVERRUN_SIZE": (0.5, 0.1)})
    with pytest.raises(so.SpecificationGap):
        so.endpoints("OVERRUN_SIZE")
    s = _with_table(so.Settings.of(overrides={"SKIP_RATE": 0.02}), default_table)
    before = _snapshot()
    with pytest.raises(RuntimeError, match="already installed"):
        with so.applied(s):
            so.install(so.Settings())
    assert so.active() is None and _moved(before, _snapshot()) == set()
    with pytest.raises(ZeroDivisionError):
        with so.applied(s):
            1 / 0
    assert so.active() is None and _moved(before, _snapshot()) == set()


# ---------------------------------------------------------------------------------------------------- M8
def _imports_run_world(path: Path) -> bool:
    import re
    return re.search(r"^\s*from src\.simulation import run_world\b|^\s*from src\.simulation\.run_world import",
                     path.read_text(encoding="utf-8"), re.M) is not None


def test_closures_through_the_mechanism_stay_resolvable():
    """log_provenance.source_closure refuses a dynamic import and reads the closure as None, and a manifest's
    generator_sha256 with it. run_world.py imports the mechanism, so every closure through run_world.py reaches it:
    each must resolve, and hold the mechanism. Only the sweep's cell module, whose target is named at run time, may
    not (replicate_matrix.py, unresolvable by its own dynamic imports and read by no manifest, is excepted)."""
    importers = sorted(p for p in (ROOT / "src").rglob("*.py") if _imports_run_world(p))
    assert len(importers) >= 10
    for p in importers + [ROOT / "src/simulation/run_world.py", ROOT / "src/simulation/settings_override.py",
                          ROOT / "src/simulation/settings_sweep.py"]:
        if p.name == "replicate_matrix.py":
            continue
        closure = log_provenance.source_closure(str(p), str(ROOT))
        assert closure is not None, p
        assert "src/simulation/settings_override.py" in closure, p
    assert log_provenance.source_closure(str(ROOT / "src/simulation/settings_sweep_cell.py"), str(ROOT)) is None
