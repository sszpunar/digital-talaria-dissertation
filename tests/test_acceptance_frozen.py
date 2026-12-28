"""
The frozen measurement's entry, acceptance.run_single_remeasurement, and its runner,
src/evaluation/acceptance_frozen.py. The acceptance test is measured once on the frozen generator, on the registered
cohort (the holdout: the study cohort, profile indices 0 to 2999), reported, not gating.

NOTHING HERE MEASURES A COHORT. Every test that reaches the entry replaces profile_generator.build_profiles and
acceptance._measure_matrix with a sentinel that fails the test if reached, or with a recording stub that returns a
constructed matrix; every runner id is a constructed SimpleNamespace; the code marker is a temporary file. The one
fresh-process run of the runner replaces build_profiles with a sentinel too, so a planted defect in a guard cannot reach
the registered cohort.

The guards held, each with a plant:
  (a) the record's form: a record not in it is refused;
  (b) the code marker: absent, not a code-marker record, not naming every frozen file, untrue of a file on disk,
      or not the one the record names: refused;
  (c) the modules: a process holding a src/models module, a plan-maker, an arm driver, the estimand or a learning
      library is refused; the entry's closure is the declared one;
  (d) the cohort: the calibration cohort, the confirmatory and practice cohorts, a constructed runner, a subset, a
      superset or another order is refused; seeds other than the study cohort's are refused;
  (e) the runner writes only the limb table: one file, created exclusively (spent once), never under the data
      directory, refused if the run leaves a file or moves the data directory; the table holds only the limb table's
      keys.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType, ModuleType, SimpleNamespace

import pytest

from src.data_gen import profile_generator as pg
from src.simulation import runner_physiology as rp

ROOT = Path(__file__).resolve().parents[1]


def acc():
    """The module under test, imported at call time so that a missing name fails each test, not collection."""
    from src.evaluation import acceptance
    return acceptance


def runner_module():
    from src.evaluation import acceptance_frozen
    return acceptance_frozen


# ---------------------------------------------------------------------------
# Constructed inputs
# ---------------------------------------------------------------------------

def ids_profiles(indices):
    return [SimpleNamespace(runner_id=f"r{i:05d}") for i in indices]


def registered_profiles():
    return ids_profiles(range(0, 3000))


def write_marker(path: Path, *, drop=None, tamper=None, kind="code-marker", extra=None) -> str:
    """A code marker naming every frozen file with its sha256 on disk; one file dropped or one hash tampered on
    request. Returns the marker's sha256."""
    a = acc()
    files = {rel: hashlib.sha256((a.REPO_ROOT / rel).read_bytes()).hexdigest() for rel in a.FROZEN_FILES}
    if drop is not None:
        del files[drop]
    if tamper is not None:
        files[tamper] = "0" * 64
    doc = {"marker": kind, "frozen": "constructed by tests/test_acceptance_frozen.py", "files": files}
    if extra:
        doc.update(extra)
    raw = json.dumps(doc, indent=1, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def record(marker_sha: str = "a" * 64, **over):
    a = acc()
    r = {"form": a.AUTHORIZATION_FORM, "measurement": a.AUTHORIZATION_MEASUREMENT, "cohort": a.REGISTERED_COHORT,
         "code_marker_sha256": marker_sha}
    r.update(over)
    return r


def limb(name: str, passes: bool, defined: bool = True):
    a = acc()
    if not defined:
        return a.LimbResult.undefined(name)
    if name == "AT-2 share":
        v = {"share_above": 0.1 if passes else 0.9, "runner_weeks": 10, "above": 1 if passes else 9}
    elif name == "AT-2b":
        x = 0.6 if passes else 0.2
        v = {"low_tail_below": x, "high_tail_above": x, "runner_weeks": 10}
    elif name == "AT-3":
        v = {"runners_at_floor": 0 if passes else 1, "first_floor_day": {} if passes else {"r00001": 12.0},
             "runners": 2}
    else:
        disclosed = {lab: {"t": t, "after_session": aft, "label": "direct", "raised": 1, "lowered": 0, "tied": 1}
                     for lab, t, aft in a.AT4_DISCLOSED_READS}
        v = {"raised": 2 if passes else 0, "lowered": 0, "tied": 0 if passes else 2,
             "share_raised": 1.0 if passes else 0.0, "runners": 2, "read_t": 119.0, "disclosed": disclosed}
    return a.LimbResult.of(name, v)


def member(c: float, world: str, passes: bool = True):
    a = acc()
    turnover = world == "turnover"
    at = {n: limb(n, passes, defined=turnover or n not in a.W_STAR_LIMBS) for n in a.SLOPE_LIMBS}
    by_slope = {s: MappingProxyType(dict(at)) for s in a.SLOPES}
    limbs = {**at, "AT-3": limb("AT-3", passes)}
    return a.MemberResult(c=c, world=world, n_runners=3000, limbs=MappingProxyType({n: limbs[n] for n in a.LIMBS}),
                          by_slope=MappingProxyType(by_slope))


def matrix_and_selection(passing_c=None):
    a = acc()
    m = {(c, w): member(c, w, passes=(passing_c is not None and c >= passing_c)) for c in a.SELECTABLE_C
         for w in a.WORLDS}
    return MappingProxyType(m), a.apply_selection_rule(m)


def frozen_result(passing_c=None, sha="b" * 64):
    a = acc()
    m, s = matrix_and_selection(passing_c)
    return a.FrozenMeasurement(m, s, sha, 3000)


@pytest.fixture
def no_cohort(monkeypatch):
    """The registered cohort is never built and the matrix never measured: each fails the test if reached."""
    a = acc()

    def build(*args, **kwargs):
        raise AssertionError("the registered cohort was built")

    def measure(*args, **kwargs):
        raise AssertionError("the matrix was measured")

    monkeypatch.setattr(a.pg, "build_profiles", build)
    monkeypatch.setattr(a, "_measure_matrix", measure)
    return a


@pytest.fixture
def marker(tmp_path, monkeypatch):
    """A true code marker at a temporary path, installed as the entry's CODE_MARKER. Returns its sha256."""
    a = acc()
    p = tmp_path / "code_marker.json"
    sha = write_marker(p)
    monkeypatch.setattr(a, "CODE_MARKER", p)
    return sha


# ---------------------------------------------------------------------------
# (a) The record's form
# ---------------------------------------------------------------------------

def test_the_authorization_form_is_filed_and_names_the_registered_cohort():
    a = acc()
    assert a.AUTHORIZATION_FORM == "the acceptance test on the frozen generator"
    assert a.AUTHORIZATION_FIELDS == ("form", "measurement", "cohort", "code_marker_sha256")
    assert "reported, not gating" in a.AUTHORIZATION_MEASUREMENT
    assert a.REGISTERED_COHORT == "the study cohort, profile indices 0 to 2999"
    assert (a.REGISTERED_FIRST_INDEX, a.REGISTERED_SIZE) == (0, pg.COHORT_SIZE)
    assert a.REGISTERED_GENERATION_SEED == pg.STUDY_GENERATION_SEED
    assert a.REGISTERED_PHYSIOLOGY_SEED == rp.PHYSIOLOGY_SEED
    assert a.CODE_MARKER == ROOT / "data" / "study_inputs" / "code_marker.json"


@pytest.mark.parametrize("bad", [
    None, {}, {"acceptance": "spent"}, "acceptance", ["form"],
    "drop:code_marker_sha256", "extra", "form", "measurement", "cohort", "sha"])
def test_a_record_not_in_the_authorization_form_is_refused(bad, no_cohort, marker):
    a = no_cohort
    if bad == "drop:code_marker_sha256":
        bad = {k: v for k, v in record(marker).items() if k != "code_marker_sha256"}
    elif bad == "extra":
        bad = {**record(marker), "runners": 3000}
    elif bad == "form":
        bad = record(marker, form="anything")
    elif bad == "measurement":
        bad = record(marker, measurement="the acceptance test, once")
    elif bad == "cohort":
        bad = record(marker, cohort="the calibration cohort")
    elif bad == "sha":
        bad = record("not a sha256")
    with pytest.raises(a.RemeasurementRefused, match="authoriz"):     # refused for the form, not a later guard
        a.run_single_remeasurement(bad)


# ---------------------------------------------------------------------------
# (b) The code marker
# ---------------------------------------------------------------------------

def test_the_entry_refuses_without_a_code_marker(tmp_path, monkeypatch, no_cohort):
    a = no_cohort
    monkeypatch.setattr(a, "CODE_MARKER", tmp_path / "absent.json")
    with pytest.raises(a.RemeasurementRefused, match="no code marker"):
        a.run_single_remeasurement(record())


def test_the_marker_must_name_every_frozen_file(tmp_path, monkeypatch, no_cohort):
    a = no_cohort
    for rel in ("src/simulation/ground_truth_physiology.py", "src/data_gen/plan_catalog.py",
                "src/evaluation/acceptance.py"):
        p = tmp_path / "m.json"
        sha = write_marker(p, drop=rel)
        monkeypatch.setattr(a, "CODE_MARKER", p)
        with pytest.raises(a.RemeasurementRefused, match="does not name the frozen files"):
            a.run_single_remeasurement(record(sha))


def test_the_marker_must_be_true_of_the_files_on_disk(tmp_path, monkeypatch, no_cohort):
    a = no_cohort
    for rel in ("src/simulation/ground_truth_physiology.py", "src/simulation/adherence_model.py"):
        p = tmp_path / "m.json"
        sha = write_marker(p, tamper=rel)
        monkeypatch.setattr(a, "CODE_MARKER", p)
        with pytest.raises(a.RemeasurementRefused, match="not the frozen one"):
            a.run_single_remeasurement(record(sha))


def test_the_marker_must_be_a_code_marker_record(tmp_path, monkeypatch, no_cohort):
    a = no_cohort
    p = tmp_path / "m.json"
    monkeypatch.setattr(a, "CODE_MARKER", p)
    for raw in (b"not json", b"[]", json.dumps({"marker": "code-marker"}).encode()):
        p.write_bytes(raw)
        with pytest.raises(a.RemeasurementRefused):
            a.run_single_remeasurement(record(hashlib.sha256(raw).hexdigest()))
    sha = write_marker(p, kind="calibration")
    with pytest.raises(a.RemeasurementRefused):
        a.run_single_remeasurement(record(sha))
    sha = write_marker(p, extra={"files": {"../outside.py": "0" * 64}})
    with pytest.raises(a.RemeasurementRefused):
        a.run_single_remeasurement(record(sha))


def test_a_true_marker_is_accepted_and_its_sha256_returned(tmp_path):
    a = acc()
    p = tmp_path / "m.json"
    sha = write_marker(p)
    assert a.check_code_marker(p) == sha == hashlib.sha256(p.read_bytes()).hexdigest()


def test_the_record_must_name_the_marker_on_disk(marker, no_cohort):
    a = no_cohort
    with pytest.raises(a.RemeasurementRefused, match="another code marker"):
        a.run_single_remeasurement(record("c" * 64))


def test_the_marker_is_read_and_never_written(marker, no_cohort):
    """The entry reads the marker; nothing in acceptance.py or the runner names a write to it."""
    a = no_cohort
    before = a.CODE_MARKER.read_bytes()
    with pytest.raises(a.RemeasurementRefused):
        a.run_single_remeasurement(record("c" * 64))
    assert a.CODE_MARKER.read_bytes() == before
    for f in ("src/evaluation/acceptance.py", "src/evaluation/acceptance_frozen.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert "CODE_MARKER" not in text or f.endswith("acceptance.py")
        assert "write_bytes" not in text and "write_text" not in text


# ---------------------------------------------------------------------------
# (c) The modules
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("planted", [
    "src.models.xgb.xgb_recommender", "src.models.tfn_recommender", "src.evaluation.estimand",
    "src.simulation.replicate_matrix", "src.simulation.run_world", "src.evaluation.acceptance_calibration",
    "tensorflow", "xgboost", "sklearn.linear_model", "torch"])
def test_a_process_holding_an_arm_or_a_learning_library_is_refused(planted):
    a = acc()
    held = {m: None for m in a.FROZEN_MODULES}
    a.check_entry_modules(held)
    with pytest.raises(a.RemeasurementRefused, match="outside the frozen measurement"):
        a.check_entry_modules({**held, planted: None})


def test_the_entry_refuses_in_a_process_holding_an_arm_module(marker, no_cohort, monkeypatch):
    a = no_cohort
    monkeypatch.setitem(sys.modules, "src.models.planted_module", ModuleType("src.models.planted_module"))
    with pytest.raises(a.RemeasurementRefused, match="outside the frozen measurement"):
        a.run_single_remeasurement(record(marker))


def test_the_entrys_closure_is_the_declared_one_and_holds_no_arm():
    """In a fresh interpreter, importing the runner (and with it the entry) loads exactly FROZEN_MODULES under src,
    no src/models module, plan-maker, arm driver or estimand, and no learning library; FROZEN_FILES are their files."""
    code = ("import sys; import src.evaluation.acceptance_frozen; "
            "print('\\n'.join(sorted(m for m in sys.modules if m == 'src' or m.startswith('src.')))); "
            "print('LIBS', sorted(m for m in sys.modules if m.split('.')[0] in "
            "('tensorflow', 'keras', 'xgboost', 'sklearn', 'torch')))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    lines = out.splitlines()
    assert lines[-1] == "LIBS []"
    a = acc()
    assert sorted(lines[:-1]) == sorted(a.FROZEN_MODULES)
    assert not [m for m in lines[:-1] if m.startswith(("src.models", "src.training", "src.constraints", "src.pilot"))]
    assert all((ROOT / f).is_file() for f in a.FROZEN_FILES) and len(a.FROZEN_FILES) == len(a.FROZEN_MODULES) - 1


# ---------------------------------------------------------------------------
# (d) The cohort
# ---------------------------------------------------------------------------

def test_the_registered_cohort_is_accepted():
    acc().check_registered_cohort(registered_profiles())


@pytest.mark.parametrize("name,profiles,kind", [
    ("calibration", ids_profiles(range(1_200_000, 1_203_000)), "calibration cohort"),
    ("confirmatory", ids_profiles(range(2_000_000, 2_003_000)), "confirmatory cohort"),
    ("practice", ids_profiles(range(3_000_000, 3_000_300)), "practice cohort"),
    ("constructed", [SimpleNamespace(runner_id=f"constructed-{i}") for i in range(3000)], "not generated"),
    ("subset", ids_profiles(range(0, 2999)), None),
    ("superset", ids_profiles(range(0, 3001)), "outside the registered cohort"),
    ("reversed", ids_profiles(range(2999, -1, -1)), None),
    ("one calibration runner", ids_profiles(list(range(0, 2999)) + [1_200_000]), "calibration cohort"),
    ("one confirmatory runner", ids_profiles([2_000_000] + list(range(1, 3000))), "confirmatory cohort"),
])
def test_any_other_cohort_is_refused(name, profiles, kind):
    a = acc()
    with pytest.raises(a.RemeasurementRefused) as e:
        a.check_registered_cohort(profiles)
    if kind is not None:
        assert kind in str(e.value)


def test_the_cohort_is_built_only_at_the_study_cohorts_seeds(monkeypatch):
    a = acc()
    sizes = []
    monkeypatch.setattr(a.pg, "build_profiles", lambda size, *args, **kw: sizes.append(size) or [])
    assert a.registered_cohort_profiles() == [] and sizes == [3000]
    with monkeypatch.context() as m:
        m.setattr(a.pg, "GENERATION_SEED", 42)
        with pytest.raises(a.RemeasurementRefused, match="seeds in force"):
            a.registered_cohort_profiles()
    with monkeypatch.context() as m:
        m.setattr(a.rp, "PHYSIOLOGY_SEED", pg.CONFIRMATORY_SEED)
        with pytest.raises(a.RemeasurementRefused, match="seeds in force"):
            a.registered_cohort_profiles()
    assert sizes == [3000]


@pytest.mark.parametrize("indices", [range(1_200_000, 1_203_000), range(2_000_000, 2_003_000),
                                     range(3_000_000, 3_000_300), range(0, 2999)])
def test_the_entry_refuses_a_cohort_other_than_the_registered_one(indices, marker, no_cohort, monkeypatch):
    """End to end: the cohort builder returns the calibration, confirmatory or practice cohort, or a subset; the entry
    refuses before measuring (the sentinel _measure_matrix is never reached)."""
    a = no_cohort
    monkeypatch.setattr(a, "check_entry_modules", lambda modules=None: None)   # pytest's process holds arm modules
    monkeypatch.setattr(a.pg, "build_profiles", lambda size, *args, **kw: ids_profiles(indices))
    with pytest.raises(a.RemeasurementRefused, match="registered cohort|the study cohort"):
        a.run_single_remeasurement(record(marker))


def test_the_entry_measures_exactly_the_registered_cohort(marker, monkeypatch):
    """End to end with a recording stub for the matrix: the entry hands _measure_matrix the registered runners, in
    order, under its token, and returns the matrix, the rule and the marker's sha256."""
    a = acc()
    seen = {}
    m, s = matrix_and_selection(350.0)

    def stub(profiles, *, _token=None):
        seen["ids"] = [p.runner_id for p in profiles]
        seen["token"] = _token is a._ENTRY
        return m, s

    monkeypatch.setattr(a, "check_entry_modules", lambda modules=None: None)
    monkeypatch.setattr(a.pg, "build_profiles", lambda size, *args, **kw: ids_profiles(range(size)))
    monkeypatch.setattr(a, "_measure_matrix", stub)
    r = a.run_single_remeasurement(record(marker))
    assert seen["ids"] == [f"r{i:05d}" for i in range(3000)] and seen["token"]
    assert r.matrix is m and r.selection is s and r.code_marker_sha256 == marker and r.runners == 3000
    assert (s.verdict, s.c) == ("PASS", 350.0)


# ---------------------------------------------------------------------------
# (e) The limb table, and the runner writes only it
# ---------------------------------------------------------------------------

def test_the_limb_table_holds_every_member_slope_and_the_rule_reported_not_gating():
    a = acc()
    t = a.limb_table(frozen_result(None))
    json.dumps(t)
    assert [x["member"] for x in t["members"]] == [f"C{int(c)}-{w}" for c in a.SELECTABLE_C for w in a.WORLDS]
    for x in t["members"]:
        assert set(x["slopes"]) == {"0.0", "0.001", "0.002"}
        assert set(x["at_study_slope"]["AT-3"]["value"]) == {"runners_at_floor", "runners"}   # no per-runner key
        assert set(x["slope_dependent"]) == ({"AT-2 share", "AT-2b", "AT-4"} if x["world"] == "turnover" else {"AT-4"})
    assert t["selection"] == {"verdict": "FAIL", "c": None, "carried": [300.0, 350.0, 400.0]}
    assert "not gating" in t["reading"] and t["cohort"] == a.REGISTERED_COHORT and t["runners"] == 3000
    a.check_table(t)


@pytest.mark.parametrize("key", ["pace", "arm", "delta", "p_bar", "estimand", "r00001", "first_floor_day"])
def test_the_table_refuses_a_key_outside_the_limb_table(key):
    a = acc()
    t = a.limb_table(frozen_result(300.0))
    t["members"][0][key] = 1.0
    with pytest.raises(ValueError, match="outside the limb table"):
        a.check_table(t)
    with pytest.raises(ValueError):
        a.check_table({"members": [object()]})


@pytest.fixture
def runner_env(tmp_path, monkeypatch):
    """The runner in process with the entry replaced by a constructed result and the module check by a no-op (pytest's
    process holds arm modules); a data directory with one file; an authorization file."""
    a = acc()
    data = tmp_path / "data"
    data.mkdir()
    (data / "kept.txt").write_text("unchanged", encoding="utf-8")
    auth = tmp_path / "authorisation.json"
    auth.write_text(json.dumps(record()), encoding="utf-8")
    calls = []

    def entry(rec):
        calls.append(rec)
        return frozen_result(400.0)

    monkeypatch.setattr(a, "run_single_remeasurement", entry)
    monkeypatch.setattr(a, "check_entry_modules", lambda modules=None: None)
    # The runner also writes the acceptance result to its fixed file; here, a temporary one, never the
    # live result file.
    result = tmp_path / "diagnostics" / "acceptance_result.json"
    result.parent.mkdir()
    monkeypatch.setattr(runner_module(), "FROZEN_ACCEPTANCE_RESULT", str(result))
    return SimpleNamespace(root=tmp_path, data=data, auth=auth, out=tmp_path / "out" / "table.json", calls=calls,
                           result=result)


def tree(root: Path):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_the_runner_writes_only_the_limb_table(runner_env):
    e = runner_env
    e.out.parent.mkdir()
    before = tree(e.root)
    assert runner_module().main(["--authorisation", str(e.auth), "--out", str(e.out), "--data-dir", str(e.data)]) == 0
    # The limb table and the acceptance result, nothing else.
    assert tree(e.root) == sorted(before + [str(e.out.relative_to(e.root)), str(e.result.relative_to(e.root))])
    assert json.loads(e.out.read_text(encoding="utf-8")) == json.loads(json.dumps(acc().limb_table(frozen_result(400.0))))
    got = json.loads(e.result.read_text(encoding="utf-8"))
    assert (got["verdict"], got["c"]) == ("PASS", 400.0)
    assert e.calls == [record()]


def test_the_runner_refuses_an_existing_table_the_measurement_is_spent_once(runner_env):
    e = runner_env
    e.out.parent.mkdir()
    e.out.write_bytes(b"spent")
    with pytest.raises(SystemExit, match="spent once"):
        runner_module().main(["--authorisation", str(e.auth), "--out", str(e.out), "--data-dir", str(e.data)])
    assert e.out.read_bytes() == b"spent" and e.calls == []


def test_the_runner_refuses_a_table_under_the_data_directory(runner_env):
    e = runner_env
    out = e.data / "table.json"
    with pytest.raises(SystemExit, match="data directory"):
        runner_module().main(["--authorisation", str(e.auth), "--out", str(out), "--data-dir", str(e.data)])
    assert not out.exists() and e.calls == []


def test_the_runner_refuses_a_run_that_writes_a_file_or_moves_the_data(runner_env, monkeypatch):
    e = runner_env
    a = acc()
    e.out.parent.mkdir()

    def writes_stray(rec):
        Path("stray.txt").write_text("x", encoding="utf-8")
        return frozen_result(400.0)

    monkeypatch.setattr(a, "run_single_remeasurement", writes_stray)
    with pytest.raises(SystemExit, match="wrote files"):
        runner_module().main(["--authorisation", str(e.auth), "--out", str(e.out), "--data-dir", str(e.data)])
    assert not e.out.exists()

    def moves_data(rec):
        (e.data / "kept.txt").write_text("moved", encoding="utf-8")
        return frozen_result(400.0)

    monkeypatch.setattr(a, "run_single_remeasurement", moves_data)
    with pytest.raises(SystemExit, match="data directory"):
        runner_module().main(["--authorisation", str(e.auth), "--out", str(e.out), "--data-dir", str(e.data)])
    assert not e.out.exists()


def test_the_runner_in_a_fresh_process_refuses_without_the_frozen_generator(tmp_path):
    """The runner, unpatched but for a sentinel cohort builder, in a fresh process, on a record in the required form naming
    a marker that is not on disk: refused before any cohort is built, and no table is written."""
    a = acc()
    auth = tmp_path / "authorisation.json"
    auth.write_text(json.dumps(record("0" * 64)), encoding="utf-8")
    out = tmp_path / "table.json"
    code = ("import sys\n"
            "from src.data_gen import profile_generator as pg\n"
            "def sentinel(*a, **k):\n"
            "    raise SystemExit('SENTINEL: the registered cohort was built')\n"
            "pg.build_profiles = sentinel\n"
            "from src.evaluation import acceptance_frozen as F\n"
            "sys.exit(F.main(sys.argv[1:]))\n")
    r = subprocess.run([sys.executable, "-c", code, "--authorisation", str(auth), "--out", str(out),
                        "--data-dir", str(tmp_path / "data")], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode != 0
    assert "refused:" in r.stderr and "SENTINEL" not in r.stderr
    assert not out.exists()
    assert ("no code marker" in r.stderr) == (not a.CODE_MARKER.exists())
