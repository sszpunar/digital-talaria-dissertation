"""The estimand's caller, `src/evaluation/headline.py`, on stand-in files.

Every record here is constructed: no generator, no arm, no study or confirmatory runner's outcome is read. The real
class-list file is read only for its lists, which are compared with the lists written out here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import numpy as np
import pytest

from src.data_gen import daniels
from src.evaluation import acceptance as A
from src.evaluation import estimand as E
from src.evaluation import headline as H

# The declared lists, written out here so that a changed file fails.
EXPECTED_LISTS = {
    "fixed": ["type_blind", "logreg", "logreg-interaction", "xgb-fixed"],
    "adaptive": ["TFN", "xgb", "two_tower", "sasrec", "transformer"],
    "universal": ["type_blind"],
    "talaria": ["TFN"],
    "excluded": ["TFN-replicate", "TFN-noB", "TFN-noG", "TFN-noUq", "TFN-noMh", "TFN-noS", "TFN-noA",
                 "TFN-B", "TFN-no-fitness", "TFN-no-constraint", "logreg-interaction-shared", "type_blind-ll"],
    "substitutes": [["type_blind", "type_blind-ll"], ["TFN", "TFN-noG"]],
    "outside_class_lists": ["heuristic", "oracle", "ceiling-open", "ceiling-closed"],
}
KM = 42.195

# A stand-in file's lists: small, and different from the filed ones, so a caller that typed the filed lists by hand
# would not return them.
STAND_IN = {
    "schema": "talaria-class-lists",
    "status": "stand-in for tests",
    "fixed": ["f1", "f2"],
    "adaptive": ["a1", "a2"],
    "universal": ["f1"],
    "talaria": ["a1"],
    "excluded": ["x1"],
    "substitutes": [["a1", "x1"]],
    "outside_class_lists": ["ref"],
    "notes": {},
}


def stand_in_lists_file(tmp_path: Path, doc: Mapping = STAND_IN, *, name: str = "lists.json") -> tuple:
    """A class-list file holding `doc`; (path, sha256)."""
    body = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    sha = hashlib.sha256(body).hexdigest()
    path = tmp_path / name
    path.write_bytes(body)
    return path, sha


# ---------------------------------------------------------------------------
# Constructed records (tests/test_estimand.py's construction)
# ---------------------------------------------------------------------------

def ids(cohort: str, n: int, first: int = None) -> List[str]:
    lo = (48 if cohort == "study" else 2_000_000) if first is None else first
    return [f"r{lo + i:05d}" for i in range(n)]


def perf_for_pace(pace: float, vdot0: float) -> float:
    return daniels.vdot_from_race(KM, pace * KM / 60.0) / vdot0


def write_member(directory: Path, member: str, paces: Mapping[str, Mapping[str, np.ndarray]],
                 first: Mapping[str, int] = None) -> None:
    """paces[arm][cohort]: (5, n) race-day paces in s/km."""
    for arm, by in paces.items():
        for cohort, arr in by.items():
            arr = np.asarray(arr, dtype=float)
            n = arr.shape[1]
            rid = ids(cohort, n, None if first is None else first.get(cohort))
            vs = [32.0 + 15.0 * i / max(1, n - 1) for i in range(n)]
            for k, pair in enumerate(E.SEED_PAIRS):
                perf = [perf_for_pace(float(arr[k, i]), vs[i]) for i in range(n)]
                rows = tuple(E.RunnerRow(runner_id=r, raceday_performance=p, floored_raceday=False,
                                         min_start_of_day_performance=min(p, 1.0), vdot0=v)
                             for r, p, v in zip(rid, perf, vs))
                E.write_runner_file(directory, E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                            rows=rows))


def member_paces(seed: int, gap: float, n_s: int = 12, n_c: int = 14) -> Dict[str, Dict[str, np.ndarray]]:
    """Stand-in paces: the adaptive arms faster than the fixed by about `gap` s/km on both cohorts."""
    g = np.random.default_rng(seed)
    out = {}
    base = {c: g.uniform(330.0, 420.0, size=n) for c, n in (("study", n_s), ("confirmatory", n_c))}
    offset = {"f1": 0.0, "f2": 1.0, "a1": -gap, "a2": -gap + 0.5, "x1": -gap - 3.0}
    for arm, o in offset.items():
        out[arm] = {c: base[c][None, :] + o + g.normal(0.0, 0.3, size=(5, len(base[c]))) for c in base}
    return out


GAPS = {"C300-turnover": 2.0, "C300-monotone": 4.0, "C350-turnover": 3.0,
        "C350-monotone": 5.0, "C400-turnover": 6.0, "C400-monotone": 9.0}


def stand_in_ledger(directory: Path, tmp_path: Path) -> Path:
    """A stand-in run ledger recording every file under `directory` as a finished unit's output."""
    from tests.test_study_wiring import ledger_for
    return ledger_for(directory, directory.parent / "data" / "study_run" / f"ledger_{tmp_path.name}.jsonl")


@pytest.fixture
def six(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    for i, (m, gap) in enumerate(GAPS.items()):
        write_member(d, m, member_paces(100 + i, gap))
    return d


def stand_in_marker(tmp_path: Path) -> Path:
    """A code marker true of the files on disk (every FROZEN_FILES entry at its current sha256).

    It also names estimand.py and headline.py (H.MARKER_MUST_NAME)."""
    files = {f: hashlib.sha256((A.REPO_ROOT / f).read_bytes()).hexdigest()
             for f in tuple(A.FROZEN_FILES) + tuple(H.MARKER_MUST_NAME)}
    p = tmp_path / "code_marker.json"
    p.write_text(json.dumps({"marker": A.CODE_MARKER_KIND, "files": files}), encoding="utf-8")
    return p


def stand_in_acceptance_result(tmp_path: Path, marker: Path) -> Path:
    """An acceptance result naming `marker`, FAIL (no C passes in both worlds), so the family is the six."""
    tables = {w: [{"member": f"C{int(c)}-{w}", "c": c, "world": w, "passes_in_full": False} for c in A.SELECTABLE_C]
              for w in A.WORLDS}
    doc = {"schema": "talaria-acceptance-result", "schema_version": 1, "verdict": "FAIL", "c": None,
           "carried": list(A.SELECTABLE_C), "code_marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
           "reading": A.REPORTED_NOT_GATING, "limb_tables": tables}
    p = tmp_path / "acceptance_result.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


# headline() takes the family the acceptance result selects and the study ids the split gives; these
# tests read the six (FAIL) on the stand-in study cohort.
SIX = dict(family=E.MEMBERS, study_ids=ids("study", 12))


# ---------------------------------------------------------------------------
# (A) The lists are the file's, read as data
# ---------------------------------------------------------------------------

def test_a_the_lists_read_equal_the_declared_lists():
    classes, doc = H.class_lists_from_file()
    filed = EXPECTED_LISTS
    assert hashlib.sha256(H.CLASS_LISTS_FILE.read_bytes()).hexdigest() == H.CLASS_LISTS_SHA256
    assert {k: doc[k] for k in filed} == filed
    assert classes.fixed == tuple(filed["fixed"]) and classes.adaptive == tuple(filed["adaptive"])
    assert classes.universal == tuple(filed["universal"]) and classes.talaria == tuple(filed["talaria"])
    assert classes.excluded == tuple(filed["excluded"])
    assert classes.substitutes == tuple(tuple(p) for p in filed["substitutes"])


def test_a_the_lists_are_whatever_the_file_given_holds(tmp_path):
    """A caller that typed the lists by hand would return the filed lists here, not the stand-in's."""
    path, sha = stand_in_lists_file(tmp_path)
    classes, _ = H.class_lists_from_file(path, sha)
    assert classes.fixed == ("f1", "f2") and classes.adaptive == ("a1", "a2")
    assert classes.universal == ("f1",) and classes.talaria == ("a1",) and classes.excluded == ("x1",)
    assert classes.substitutes == (("a1", "x1"),)


def test_a_lists_whose_bytes_are_not_the_named_sha256_are_refused(tmp_path):
    path, sha = stand_in_lists_file(tmp_path)
    with pytest.raises(H.HeadlineRefused, match="not the filed"):
        H.class_lists_from_file(path, "0" * 64)
    text = path.read_bytes().replace(b'"f2"', b'"f3"')
    path.write_bytes(text)
    with pytest.raises(H.HeadlineRefused, match="not the filed"):
        H.class_lists_from_file(path, sha)


def test_a_a_key_the_caller_does_not_read_is_refused(tmp_path):
    doc = dict(STAND_IN, extra_list=["a2"])
    path, sha = stand_in_lists_file(tmp_path, doc)
    with pytest.raises(H.HeadlineRefused, match="does not read"):
        H.class_lists_from_file(path, sha)


# ---------------------------------------------------------------------------
# (B) The six-member range
# ---------------------------------------------------------------------------

def test_b_the_six_member_range_is_formed(tmp_path, six):
    path, sha = stand_in_lists_file(tmp_path)
    classes, _ = H.class_lists_from_file(path, sha)
    out = H.headline(six, classes, B=40, require_filed_sizes=False, **SIX)
    names = [m["member"] for m in out["members"]]
    assert names == list(E.MEMBERS)
    for m in out["members"]:
        assert m["fixed_best"] == "f1" and m["adaptive_best"] == "a1"
        lo, hi = m["delta_interval"]
        assert lo <= m["delta"] <= hi
        assert m["B"] == 40
        assert set(m["per_arm"]) == {"f1", "f2", "a1", "a2", "x1"}
        assert set(m["floor_sensitivity"]) == {"0.25", "0.75"}
    rng = out["range"]["delta"]
    assert rng["min_member"] == "C300-turnover" and rng["max_member"] == "C400-monotone"
    assert rng["min"] == min(m["delta"] for m in out["members"])
    assert rng["max"] == max(m["delta"] for m in out["members"])
    assert list(rng["members"]) == list(E.MEMBERS)
    for m in out["members"]:
        assert rng["members"][m["member"]]["interval"] == m["delta_interval"]
    assert rng["min"] == pytest.approx(2.0 * E.KM_PER_MILE, abs=0.5 * E.KM_PER_MILE) and rng["max"] == pytest.approx(9.0 * E.KM_PER_MILE, abs=0.5 * E.KM_PER_MILE)


def test_b_each_member_is_its_own_estimate(tmp_path, six):
    """No pooling: a member's figures are the estimand module's on that member alone."""
    path, sha = stand_in_lists_file(tmp_path)
    classes, _ = H.class_lists_from_file(path, sha)
    out = H.headline(six, classes, B=20, require_filed_sizes=False, **SIX)
    rec = E.load_member(six, member="C350-monotone", arms=classes.all_arms())
    est = E.estimate_member(rec, classes, require_filed_sizes=False)
    reps = E.bootstrap_member(rec, classes, B=20, require_filed_sizes=False)
    got = out["members"][E.MEMBERS.index("C350-monotone")]
    assert got["delta"] == est.delta and got["alpha"] == est.alpha
    assert got["delta_interval"] == list(E.percentile_interval(reps.delta))


def test_b_the_range_refuses_anything_but_the_six_members():
    members = [{"member": m, "delta": 1.0, "delta_interval": [0.0, 2.0]} for m in E.MEMBERS]
    with pytest.raises(H.HeadlineRefused, match="headline family"):
        H.member_range(members[:5], "delta", E.MEMBERS)
    with pytest.raises(H.HeadlineRefused, match="headline family"):
        H.member_range(members[:5] + [members[0]], "delta", E.MEMBERS)


def test_b_a_missing_member_is_refused(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    for i, (m, gap) in enumerate(GAPS.items()):
        if m != "C400-monotone":
            write_member(d, m, member_paces(100 + i, gap))
    path, sha = stand_in_lists_file(tmp_path)
    classes, _ = H.class_lists_from_file(path, sha)
    with pytest.raises(E.RecordRefused, match="missing"):
        H.headline(d, classes, B=10, require_filed_sizes=False, **SIX)


# ---------------------------------------------------------------------------
# (C) Refusals: before the freeze, and on a cohort that is not the registered one
# ---------------------------------------------------------------------------

def test_c_refused_before_the_code_marker_exists(tmp_path):
    """Refused at the marker, before the lists or any race-day file is opened (neither exists here)."""
    with pytest.raises(H.HeadlineRefused, match="before the freeze"):
        H.run(tmp_path / "no_race_day", marker=tmp_path / "no_marker.json", lists_file=tmp_path / "no_lists.json")


def test_c_refused_when_a_file_the_marker_names_has_moved(tmp_path):
    m = stand_in_marker(tmp_path)
    doc = json.loads(m.read_text(encoding="utf-8"))
    first = sorted(doc["files"])[0]
    doc["files"][first] = "0" * 64
    m.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(H.HeadlineRefused, match="before the freeze"):
        H.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json")


def test_c_the_live_tree_code_marker_holds():
    """The frozen tree's marker exists and every file it names is on disk at its sha256."""
    assert A.CODE_MARKER.exists()
    A.check_code_marker()


@pytest.mark.parametrize("cohort,first", [("study", 1_200_000), ("study", 2_000_000), ("confirmatory", 48),
                                          ("confirmatory", 2_100_000)])
def test_c_a_runner_outside_the_registered_cohort_is_refused(tmp_path, cohort, first):
    d = tmp_path / "race_day"
    d.mkdir()
    write_member(d, "C300-turnover", member_paces(1, 2.0), first={cohort: first})
    path, sha = stand_in_lists_file(tmp_path)
    classes, _ = H.class_lists_from_file(path, sha)
    rec = E.load_member(d, member="C300-turnover", arms=classes.all_arms())
    with pytest.raises(H.HeadlineRefused, match="registered"):
        H.check_registered_cohorts(rec, require_filed_sizes=False)


def test_c_the_entry_refuses_a_cohort_not_at_its_filed_size(tmp_path, six):
    """Past a true marker and the stand-in lists, the entry requires the filed sizes (2,952 and 3,000): no override."""
    path, sha = stand_in_lists_file(tmp_path)
    with pytest.raises(H.HeadlineRefused, match="filed 2952"):
        m = stand_in_marker(tmp_path)     # with an acceptance result and the stand-in study ids
        H.run(six, marker=m, lists_file=path, lists_sha256=sha, B=5, frozen_acceptance_result=stand_in_acceptance_result(tmp_path, m),
              study_ids=ids("study", 12), ledger=stand_in_ledger(six, tmp_path))   # + ledger


def test_c_the_entry_refuses_a_wrong_cohort_before_any_figure(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    for i, (m, gap) in enumerate(GAPS.items()):
        write_member(d, m, member_paces(100 + i, gap), first={"study": 1_200_000})
    path, sha = stand_in_lists_file(tmp_path)
    with pytest.raises(H.HeadlineRefused, match="registered"):
        m = stand_in_marker(tmp_path)     # with an acceptance result and the stand-in study ids
        H.run(d, marker=m, lists_file=path, lists_sha256=sha, B=5, frozen_acceptance_result=stand_in_acceptance_result(tmp_path, m),
              study_ids=ids("study", 12), ledger=stand_in_ledger(d, tmp_path))   # + ledger


def test_c_the_table_is_written_once_and_never_under_the_data_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(H.HeadlineRefused, match="data directory"):
        H.write_table({"x": 1}, data / "t.json", data_dir=data)
    out = H.write_table({"x": 1}, tmp_path / "t.json", data_dir=data)
    assert json.loads(out.read_text(encoding="utf-8")) == {"x": 1}
    with pytest.raises(H.HeadlineRefused, match="written once"):
        H.write_table({"x": 2}, tmp_path / "t.json", data_dir=data)
