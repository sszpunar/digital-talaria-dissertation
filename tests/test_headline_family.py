"""headline.py's family selection, marker and interval behavior, and the frozen acceptance
measurement's result file.

Every record here is constructed: no generator, no arm, no study or confirmatory runner's outcome is read, and no
cohort is measured. The acceptance result is built from tests/test_acceptance_frozen.py's constructed matrix; the
registered split is replaced by stand-in ids, except in the one test that derives it (a profile build, no simulation).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

import numpy as np
import pytest

from src.evaluation import acceptance as A
from src.evaluation import acceptance_frozen as AF
from src.evaluation import estimand as E
from src.evaluation import headline as H
from tests.test_acceptance_frozen import frozen_result, record
from tests.test_headline import GAPS, ids, member_paces, stand_in_lists_file, write_member

REPO = Path(__file__).resolve().parents[1]
CODE_FILES = ("src/evaluation/estimand.py", "src/evaluation/headline.py")
STUDY_IDS = tuple(ids("study", 12))          # the stand-in study cohort the files below hold


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def marker_file(tmp_path: Path, names: Iterable[str] = CODE_FILES, *, override: Optional[Mapping] = None,
                name: str = "code_marker.json") -> tuple:
    """A code marker naming every FROZEN_FILES entry and `names`, at their sha256 on disk unless overridden;
    (path, its sha256)."""
    files = {f: _sha(A.REPO_ROOT / f) for f in A.FROZEN_FILES}
    files.update({f: _sha(A.REPO_ROOT / f) for f in names})
    files.update(override or {})
    raw = json.dumps({"marker": A.CODE_MARKER_KIND, "files": files}, indent=1, sort_keys=True).encode("utf-8")
    p = tmp_path / name
    p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def result_doc(passing_c: Optional[float], marker_sha: str) -> Dict:
    """The result record, from the constructed limb table: the verdict, C, both worlds' limb tables and the
    code marker's sha256."""
    table = json.loads(json.dumps(A.limb_table(frozen_result(passing_c, marker_sha))))
    s = table["selection"]
    return {"schema": "talaria-acceptance-result", "schema_version": 1, "verdict": s["verdict"], "c": s["c"],
            "carried": s["carried"], "code_marker_sha256": marker_sha, "reading": A.REPORTED_NOT_GATING,
            "limb_tables": {w: [m for m in table["members"] if m["world"] == w] for w in A.WORLDS}}


def result_file(tmp_path: Path, doc: Mapping, name: str = "acceptance_result.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return p


@pytest.fixture
def six(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    for i, (m, gap) in enumerate(GAPS.items()):
        write_member(d, m, member_paces(100 + i, gap))
    return d


@pytest.fixture
def classes(tmp_path):
    path, sha = stand_in_lists_file(tmp_path)
    return H.class_lists_from_file(path, sha)[0]


# ---------------------------------------------------------------------------
# The acceptance result selects the headline family; the others are a sensitivity table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("c", [300.0, 350.0, 400.0])
def test_pass_at_c_gives_that_cs_two_members_and_the_four_others_as_sensitivity(c):
    family, sensitivity = H.headline_family(result_doc(c, "a" * 64))
    want = tuple(m for m in E.MEMBERS if E.member_world_and_c(m)[1] == c)
    assert family == want and len(family) == 2
    assert sensitivity == tuple(m for m in E.MEMBERS if m not in want) and len(sensitivity) == 4


def test_fail_gives_the_six_and_no_sensitivity_table():
    family, sensitivity = H.headline_family(result_doc(None, "a" * 64))
    assert family == E.MEMBERS and sensitivity == ()


def test_on_pass_the_range_is_across_the_two_and_the_four_are_reported_beside_it(six, classes):
    family, sensitivity = H.headline_family(result_doc(350.0, "a" * 64))
    out = H.headline(six, classes, family=family, study_ids=STUDY_IDS, B=20, require_filed_sizes=False)
    assert [m["member"] for m in out["members"]] == ["C350-turnover", "C350-monotone"]
    assert out["family"] == ["C350-turnover", "C350-monotone"]
    for key in ("delta", "alpha"):
        rng = out["range"][key]
        assert list(rng["members"]) == ["C350-turnover", "C350-monotone"]
        vals = [m[key] for m in out["members"]]
        assert rng["min"] == min(vals) and rng["max"] == max(vals)
    # the stand-in gaps: C350 3.0 and 5.0 s/km, so the range is not the six's (2.0 to 9.0); Delta is s/mi
    assert out["range"]["delta"]["min"] == pytest.approx(3.0 * E.KM_PER_MILE, abs=0.5 * E.KM_PER_MILE)
    assert out["range"]["delta"]["max"] == pytest.approx(5.0 * E.KM_PER_MILE, abs=0.5 * E.KM_PER_MILE)
    sens = out["sensitivity"]
    assert [m["member"] for m in sens["members"]] == list(sensitivity)
    for m in sens["members"]:
        lo, hi = m["delta_interval"]
        assert lo <= m["delta"] <= hi


def test_on_fail_the_range_is_across_the_six(six, classes):
    family, _ = H.headline_family(result_doc(None, "a" * 64))
    out = H.headline(six, classes, family=family, study_ids=STUDY_IDS, B=10, require_filed_sizes=False)
    assert [m["member"] for m in out["members"]] == list(E.MEMBERS)
    assert out["range"]["delta"]["min_member"] == "C300-turnover"
    assert out["range"]["delta"]["max_member"] == "C400-monotone"
    assert out["sensitivity"] is None


def test_the_range_refuses_any_members_but_the_family():
    members = [{"member": m, "delta": 1.0, "delta_interval": [0.0, 2.0]} for m in E.MEMBERS]
    two = ("C350-turnover", "C350-monotone")
    with pytest.raises(H.HeadlineRefused, match="family"):
        H.member_range(members, "delta", two)                       # widened: six given, family two
    with pytest.raises(H.HeadlineRefused, match="family"):
        H.member_range(members[2:3], "delta", two)                  # narrowed: one given
    with pytest.raises(H.HeadlineRefused, match="family"):
        H.member_range(members[0:2], "delta", two)                  # another C's two
    got = H.member_range(members[2:4], "delta", two)
    assert list(got["members"]) == list(two)


def test_an_absent_result_is_refused(tmp_path):
    with pytest.raises(H.HeadlineRefused, match="no acceptance result"):
        H.read_frozen_acceptance_result(tmp_path / "acceptance_result.json", "a" * 64)


def test_a_result_naming_another_marker_is_refused(tmp_path):
    p = result_file(tmp_path, result_doc(350.0, "b" * 64))
    with pytest.raises(H.HeadlineRefused, match="another code marker"):
        H.read_frozen_acceptance_result(p, "a" * 64)
    doc, sha = H.read_frozen_acceptance_result(p, "b" * 64)
    assert doc["verdict"] == "PASS" and doc["c"] == 350.0 and sha == _sha(p)


@pytest.mark.parametrize("edit", ["pass_where_a_world_fails", "pass_above_the_smallest", "fail_where_one_passes",
                                  "a_world_missing", "not_the_schema"])
def test_a_result_not_the_rules_reading_of_its_own_table_is_refused(tmp_path, edit):
    doc = result_doc(350.0, "a" * 64)
    if edit == "pass_where_a_world_fails":
        doc["limb_tables"]["monotone"][1]["passes_in_full"] = False
    elif edit == "pass_above_the_smallest":
        doc["c"], doc["carried"] = 400.0, [400.0]
    elif edit == "fail_where_one_passes":
        doc["verdict"], doc["c"], doc["carried"] = "FAIL", None, list(A.SELECTABLE_C)
    elif edit == "a_world_missing":
        del doc["limb_tables"]["monotone"]
    else:
        doc["schema"] = "talaria-something-else"
    with pytest.raises(H.HeadlineRefused):
        H.read_frozen_acceptance_result(result_file(tmp_path, doc), "a" * 64)


def test_run_reads_the_result_after_the_marker(tmp_path):
    """Without a marker, refused at the marker though no result exists; past a true marker, refused at the absent
    result, before the lists or any race-day file is opened (neither exists)."""
    with pytest.raises(H.HeadlineRefused, match="before the freeze"):
        H.run(tmp_path / "no_race_day", marker=tmp_path / "no_marker.json", lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)
    m, _ = marker_file(tmp_path)
    with pytest.raises(H.HeadlineRefused, match="no acceptance result"):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)


def test_the_entry_reads_the_fixed_file_by_default():
    assert Path(AF.FROZEN_ACCEPTANCE_RESULT) == REPO / "data" / "study_inputs" / "acceptance_result.json"
    assert H.FROZEN_ACCEPTANCE_RESULT == Path(AF.FROZEN_ACCEPTANCE_RESULT)


# The writer: acceptance_frozen.main writes the result after the table (the entry stubbed)

@pytest.fixture
def runner(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "kept.txt").write_text("unchanged", encoding="utf-8")
    auth = tmp_path / "authorisation.json"
    auth.write_text(json.dumps(record()), encoding="utf-8")
    diag = tmp_path / "diagnostics"
    diag.mkdir()
    calls: List = []

    def entry(rec):
        calls.append(rec)
        return frozen_result(350.0, "c" * 64)

    monkeypatch.setattr(A, "run_single_remeasurement", entry)
    monkeypatch.setattr(A, "check_entry_modules", lambda modules=None: None)
    monkeypatch.setattr(AF, "FROZEN_ACCEPTANCE_RESULT", str(diag / "acceptance_result.json"))
    argv = ["--authorisation", str(auth), "--out", str(tmp_path / "table.json"), "--data-dir", str(data)]
    return dict(argv=argv, result=diag / "acceptance_result.json", table=tmp_path / "table.json", calls=calls, diag=diag)


def test_the_runner_writes_the_result_file_in_its_declared_fields(runner):
    assert AF.main(runner["argv"]) == 0
    got = json.loads(runner["result"].read_text(encoding="utf-8"))
    assert got == result_doc(350.0, "c" * 64)
    assert set(got) >= {"verdict", "c", "limb_tables", "code_marker_sha256"}
    assert sorted(os.listdir(runner["diag"])) == ["acceptance_result.json"]          # no temporary name left
    table = json.loads(runner["table"].read_text(encoding="utf-8"))
    assert table["selection"]["verdict"] == got["verdict"] and table["selection"]["c"] == got["c"]
    assert AF.frozen_acceptance_result(table) == got


def test_the_result_is_spent_once(runner):
    runner["result"].write_bytes(b"spent")
    with pytest.raises(SystemExit, match="spent once"):
        AF.main(runner["argv"])
    assert runner["result"].read_bytes() == b"spent" and runner["calls"] == [] and not runner["table"].exists()


def test_the_result_is_written_to_a_temporary_name_and_renamed_when_complete(runner, monkeypatch):
    renames: List = []
    real = os.replace

    def spy(src, dst):
        renames.append((str(src), str(dst), os.path.exists(dst)))
        return real(src, dst)

    monkeypatch.setattr(AF.os, "replace", spy)
    assert AF.main(runner["argv"]) == 0
    assert len(renames) == 1
    src, dst, existed = renames[0]
    assert dst == str(runner["result"]) and src != dst and not existed
    assert os.path.dirname(src) == os.path.dirname(dst)


def test_a_failed_write_leaves_no_result_file(runner, monkeypatch):
    real = json.dump

    def half(obj, fh, **kw):
        fh.write('{"schema": ')
        raise OSError("disk full")

    monkeypatch.setattr(AF.json, "dump", half)
    with pytest.raises(OSError):
        AF.write_frozen_acceptance_result(result_doc(350.0, "c" * 64), str(runner["result"]))
    monkeypatch.setattr(AF.json, "dump", real)
    assert os.listdir(runner["diag"]) == []


# ---------------------------------------------------------------------------
# The marker must name estimand.py and headline.py
# ---------------------------------------------------------------------------

def test_a_marker_naming_only_the_frozen_files_is_refused(tmp_path):
    m, _ = marker_file(tmp_path, names=())
    with pytest.raises(H.HeadlineRefused, match="estimand.py"):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)


@pytest.mark.parametrize("missing", CODE_FILES)
def test_a_marker_missing_either_file_is_refused(tmp_path, missing):
    m, _ = marker_file(tmp_path, names=[f for f in CODE_FILES if f != missing])
    with pytest.raises(H.HeadlineRefused, match=missing.split("/")[-1]):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)


def test_a_marker_naming_both_passes_the_marker(tmp_path):
    """Past the marker: the next refusal is the absent acceptance result."""
    m, _ = marker_file(tmp_path)
    with pytest.raises(H.HeadlineRefused, match="no acceptance result"):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)


def test_a_marker_naming_headline_at_another_sha256_is_refused(tmp_path):
    m, _ = marker_file(tmp_path, override={"src/evaluation/headline.py": "0" * 64})
    with pytest.raises(H.HeadlineRefused, match="before the freeze"):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json",
              frozen_acceptance_result=tmp_path / "no_result.json", study_ids=STUDY_IDS)


def test_the_test_helper_and_the_code_marker_name_both(tmp_path):
    from tests.test_headline import stand_in_marker
    files = json.loads(stand_in_marker(tmp_path).read_text(encoding="utf-8"))["files"]
    assert all(f in files for f in CODE_FILES)
    live = json.loads(A.CODE_MARKER.read_text(encoding="utf-8"))["files"]
    assert all(f in live for f in CODE_FILES)


# ---------------------------------------------------------------------------
# The study runners are the simulation side of build_training_split on the registered profiles
# ---------------------------------------------------------------------------

def test_a_training_split_runner_in_the_study_files_is_refused(six, classes):
    swapped = ("r00030",) + STUDY_IDS[1:]          # the evaluation side; the files hold r00048, a "training" runner
    with pytest.raises(H.HeadlineRefused, match="training"):
        H.headline(six, classes, family=E.MEMBERS, study_ids=swapped, B=5, require_filed_sizes=False)
    rec = E.load_member(six, member="C300-turnover", arms=classes.all_arms())
    with pytest.raises(H.HeadlineRefused, match="r00048"):
        H.check_study_split(rec, swapped)
    H.check_study_split(rec, STUDY_IDS)              # the same set passes
    with pytest.raises(H.HeadlineRefused):
        H.check_study_split(rec, STUDY_IDS + ("r00999",))   # a study runner absent from the files


def test_the_registered_ids_are_the_split_functions_own(monkeypatch):
    """The check calls build_training_split on the registered profiles; it does not copy the ids."""
    from types import SimpleNamespace
    from src.simulation import training_split as TS
    profiles = [SimpleNamespace(runner_id=f"r{i:05d}") for i in range(6)]
    seen = []
    monkeypatch.setattr(A, "registered_cohort_profiles", lambda: profiles)
    monkeypatch.setattr(A, "check_registered_cohort", lambda p: seen.append(len(p)))
    monkeypatch.setattr(TS, "build_training_split", lambda p: (p[:2], p[2:]))
    assert H.registered_study_ids() == ("r00002", "r00003", "r00004", "r00005")
    assert seen == [6]


def test_the_registered_split_gives_the_filed_study_size():
    """One profile build (about 5 s), no simulation: 2,952 study runners, none a training runner."""
    from src.simulation.training_split import build_training_split
    got = H.registered_study_ids()
    training, _ = build_training_split(A.registered_cohort_profiles())
    assert len(got) == len(set(got)) == E.FILED_COHORT_SIZES["study"]
    assert not set(got) & {p.runner_id for p in training}


# ---------------------------------------------------------------------------
# Every interval in the table, and alpha's range, against the estimand's own replicates
# ---------------------------------------------------------------------------

def _close(a, b):
    assert list(a) == [float(x) for x in b], (a, b)


def test_every_interval_is_the_percentile_interval_of_its_own_replicates(six, classes):
    B = 20
    out = H.headline(six, classes, family=E.MEMBERS, study_ids=STUDY_IDS, B=B, require_filed_sizes=False)
    pi = E.percentile_interval
    for got in out["members"]:
        rec = E.load_member(six, member=got["member"], arms=classes.all_arms())
        est = E.estimate_member(rec, classes, require_filed_sizes=False)
        reps = E.bootstrap_member(rec, classes, B=B, require_filed_sizes=False)
        sens = E.floor_sensitivity(rec, classes, B=B, require_filed_sizes=False)
        table = E.per_arm_table(est, reps)
        _close(got["delta_interval"], pi(reps.delta))
        _close(got["alpha_interval"], pi(reps.alpha))
        _close(got["universal_gap_interval"], pi(reps.universal_gap))
        _close(got["universal_split_interval"], pi(reps.universal_split))
        _close(got["without_talaria_delta_interval"], pi(reps.without_talaria_delta))
        assert set(got["substitutions"]) == set(est.substitutions) and got["substitutions"]
        for s, f in got["substitutions"].items():
            _close(f["delta_interval"], pi(reps.substitutions[s].delta))
            _close(f["alpha_interval"], pi(reps.substitutions[s].alpha))
        assert set(got["floor_sensitivity"]) == {str(fl) for fl in sens}
        for fl, fs in sens.items():
            _close(got["floor_sensitivity"][str(fl)]["delta_interval"], fs.delta_interval)
            _close(got["floor_sensitivity"][str(fl)]["alpha_interval"], fs.alpha_interval)
        for arm, r in table.items():
            _close(got["per_arm"][arm]["study_interval"], r.study_interval)
            _close(got["per_arm"][arm]["confirmatory_interval"], r.confirmatory_interval)
        assert got["alpha"] == est.alpha
    rng = out["range"]["alpha"]
    alphas = {m["member"]: m["alpha"] for m in out["members"]}
    assert rng["min"] == min(alphas.values()) and rng["max"] == max(alphas.values())
    assert alphas[rng["min_member"]] == rng["min"] and alphas[rng["max_member"]] == rng["max"]
    for m in out["members"]:
        assert rng["members"][m["member"]] == {"value": m["alpha"], "interval": m["alpha_interval"]}
