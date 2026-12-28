"""The descriptive outputs' study-run caller, `src/evaluation/descriptive.py`, on stand-in files.

Every record here is constructed: no generator, no arm, no study or confirmatory runner's outcome is read. The real
class-list file is read only for its class lists. Each output the caller writes is compared with its library's own function on
the same files (D1, D2, D3, the panels, headroom), every interval included.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pytest

from src.evaluation import acceptance as A
from src.evaluation import descriptive_measures as DM
from src.evaluation import estimand as E
from src.evaluation import headline as H
from src.evaluation import headroom as HR
from src.evaluation import panels as P
from src.simulation import reference_rungs as RR
from src.evaluation import descriptive as D
from tests import import_closure

STAND_IN = {
    "schema": "talaria-class-lists",
    "status": "stand-in for tests",
    "fixed": ["type_blind", "logreg"],
    "adaptive": ["TFN", "xgb"],
    "universal": ["type_blind"],
    "talaria": ["TFN"],
    "excluded": ["TFN-noB", "TFN-noUq"],
    "substitutes": [],
    "outside_class_lists": ["heuristic", "ceiling-open", "ceiling-closed"],
    "notes": {},
}
ARMS = ("TFN", "TFN-noB", "TFN-noUq", "heuristic", "logreg", "type_blind", "xgb")   # the full-cohort arms
UQ = ("TFN", "TFN-noB")
N_STUDY, N_CONF = RR.SUBSAMPLE_SIZE, 4
STUDY_IDS = tuple(f"r{48 + i:05d}" for i in range(N_STUDY))
CONF_IDS = tuple(f"r{2_000_000 + i}" for i in range(N_CONF))
RULES = (None, "ADHERENCE_CRASH", "UNKNOWN_INPUT")
B = 12


def stand_in_lists_file(tmp_path: Path, doc: Mapping = STAND_IN) -> tuple:
    body = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    sha = hashlib.sha256(body).hexdigest()
    path = tmp_path / "lists.json"
    path.write_bytes(body)
    return path, sha


@functools.lru_cache(maxsize=1)
def static_closure() -> tuple:
    """The study run's static src import closure, as the code marker's list is built. Read from source text, so it is
    the same whatever this process has imported."""
    with contextlib.chdir(A.REPO_ROOT):
        return tuple(sorted(import_closure.closure()))


def stand_in_marker(tmp_path: Path, files=None, *, name: str = "code_marker.json") -> Path:
    """A code marker true of the files on disk: every FROZEN_FILES entry and, unless `files` is given, every src
    file of the study run's static import closure and every src file this process holds, each at its current sha256.

    The static closure is included, so the files `D.run` loads after the stand-in is built are named
    whatever ran first; the files held stay named, so src files other tests loaded into a shared process are too."""
    names = set(A.FROZEN_FILES) | (set(static_closure()) | set(D.loaded_src_files()) if files is None else set(files))
    doc = {f: hashlib.sha256((A.REPO_ROOT / f).read_bytes()).hexdigest() for f in sorted(names)}
    p = tmp_path / name
    p.write_text(json.dumps({"marker": A.CODE_MARKER_KIND, "files": doc}), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Constructed files: race-day, panel and uncertainty files for ARMS, the rungs' study files
# ---------------------------------------------------------------------------

def _ids(cohort: str, study_first: int = None):
    if cohort == "study":
        return STUDY_IDS if study_first is None else tuple(f"r{study_first + i:05d}" for i in range(N_STUDY))
    return CONF_IDS


def write_member(d: Path, member: str, *, seed: int = 0, uq_arms=UQ, study_first: int = None) -> None:
    world, _ = E.member_world_and_c(member)
    rng = np.random.default_rng([seed, E.member_index(member)])
    vd = {}
    for cohort in E.COHORTS:
        ids = _ids(cohort, study_first)
        n = len(ids)
        vdot0 = vd[cohort] = np.round(rng.uniform(35.0, 60.0, n), 3)
        base = np.round(rng.uniform(15.0, 50.0, n), 2)
        w_star = np.round(rng.uniform(20.0, 55.0, n), 3) if world == "turnover" else None
        disrupted = rng.random((5, n, P.WEEKS)) < 0.1
        for arm in ARMS:
            gated = arm in P.P6_ARMS
            for s, pair in enumerate(E.SEED_PAIRS):
                perf = np.where(rng.random(n) < 0.1, 0.0, np.round(rng.uniform(0.3, 1.3, n), 3))
                mins = np.where(rng.random(n) < 0.15, 0.0, np.maximum(perf - 0.2, 0.0))
                rows = tuple(E.RunnerRow(rid, float(perf[r]), bool(perf[r] == 0.0), float(min(mins[r], perf[r])),
                                         float(vdot0[r])) for r, rid in enumerate(ids))
                E.write_runner_file(d, E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair, rows=rows))
                load = np.round(rng.uniform(80.0, 420.0, (n, P.WEEKS)), 1)
                nonrest = rng.integers(4, 7, (n, P.WEEKS))
                high = np.minimum(rng.integers(0, 3, (n, P.WEEKS)), nonrest)
                comp = np.concatenate([np.zeros((n, 1), bool), rng.random((n, P.WEEKS - 1)) < 0.8], axis=1)
                fired = comp & (rng.random((n, P.WEEKS)) < 0.2)
                gate = rng.choice(np.array(RULES, dtype=object), (n, P.WEEKS), p=[0.7, 0.2, 0.1])
                ex = np.round(load * rng.uniform(0.4, 1.1, (n, P.WEEKS)), 1)
                prow = tuple(P.PanelRow(
                    runner_id=rid, vdot0=float(vdot0[r]), weekly_mileage_baseline_mi=float(base[r]),
                    w_star=None if w_star is None else float(w_star[r]),
                    weeks=tuple(P.RunnerWeek(
                        disrupted=bool(disrupted[s, r, w]), prescribed_load=float(load[r, w]),
                        proposal_load=float(load[r, w]), nonrest_sessions=int(nonrest[r, w]),
                        high_intensity_sessions=int(high[r, w]), gate_rule=gate[r, w] if gated else None,
                        crash_computable=bool(comp[r, w]), crash_fired=bool(fired[r, w]),
                        executed_dose=float(ex[r, w])) for w in range(P.WEEKS)))
                    for r, rid in enumerate(ids))
                P.write_panel_file(d, P.PanelFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                  gate_recorded=gated, rows=prow))
                if arm in uq_arms:
                    urows = []
                    for rid in ids:
                        weeks = []
                        for w in range(P.WEEKS):
                            if rng.random() < 0.1:
                                weeks.append(DM.UncertaintyWeek(False, None, None, None, None, None, 0, None, 0))
                                continue
                            k = int(rng.integers(0, 4))
                            ko = int(rng.integers(0, k + 1))
                            weeks.append(DM.UncertaintyWeek(
                                True, "tempo_run", 6, float(np.round(rng.uniform(0.3, 0.9), 6)),
                                float(np.round(rng.uniform(0.0, 0.2), 6)),
                                None if k == 0 else float(np.round(rng.uniform(0.0, 1.0), 6)), k,
                                None if ko == 0 else float(np.round(rng.uniform(0.0, 1.0), 6)), ko))
                        urows.append(DM.UncertaintyRow(runner_id=rid, weeks=tuple(weeks)))
                    DM.write_uncertainty_file(d, DM.UncertaintyFile(arm=arm, member=member, cohort=cohort,
                                                                    seed_pair=pair, rows=tuple(urows)))
    study = _ids("study", study_first)
    for rung in RR.RUNGS:
        for pair in E.SEED_PAIRS:
            rows = tuple(E.RunnerRow(rid, float(p), False, float(min(p, 0.9)), float(v))
                         for rid, p, v in zip(study, np.round(rng.uniform(0.9, 1.2, len(study)), 3), vd["study"]))
            E.write_runner_file(d, E.RunnerFile(arm=rung, member=member, cohort="study", seed_pair=pair, rows=rows))


def make_member(d: Path, member: str, **kw) -> None:
    write_member(d, member, **kw)


def stand_in_ledger(directory: Path, tmp_path: Path) -> Path:
    """A stand-in study ledger recording every file under `directory` as a finished unit's output."""
    from tests.test_study_wiring import ledger_for
    return ledger_for(directory, directory.parent / "data" / "study_run" / f"ledger_{tmp_path.name}.jsonl")


@pytest.fixture(scope="module")
def six(tmp_path_factory):
    d = tmp_path_factory.mktemp("race_day_six")
    for m in E.MEMBERS:
        make_member(d, m)
    return d


def _filed_arms(tmp_path):
    path, sha = stand_in_lists_file(tmp_path)
    classes, doc = H.class_lists_from_file(path, sha)
    return D.full_cohort_arms(classes, doc)


# ---------------------------------------------------------------------------
# (A) Each output is its library's, on the same files
# ---------------------------------------------------------------------------

MEMBER = "C300-turnover"


def test_a_the_arms_are_the_lists_and_the_references_less_the_rungs(tmp_path):
    assert _filed_arms(tmp_path) == ARMS
    classes, doc = H.class_lists_from_file()
    arms = D.full_cohort_arms(classes, doc)
    assert len(arms) == 23 and set(arms) == set(classes.all_arms()) | {"heuristic", "oracle"}
    assert set(D.UQ_ARMS) <= set(arms)
    assert D.headroom_arms(arms) == tuple(a for a in arms if a != RR.FLOOR)
    with pytest.raises(D.DescriptiveRefused, match="rungs"):
        D.full_cohort_arms(classes, dict(doc, outside_class_lists=["heuristic", "oracle"]))


def test_a_every_output_is_its_librarys(tmp_path, six):
    arms = _filed_arms(tmp_path)
    out = D.member_outputs(six, MEMBER, arms, B=B, require_filed_sizes=False, subsample_ids=STUDY_IDS)
    assert set(out) >= {"d1_breakdown_incidence", "d2_gate_firings", "d3_uncertainty_calibration", "panels",
                        "headroom"}
    assert out["arms"] == list(ARMS) and out["uq_arms"] == list(UQ)
    # D1
    d1 = DM.member_breakdown_incidence(six, member=MEMBER, arms=arms)
    for c in E.COHORTS:
        assert set(out["d1_breakdown_incidence"][c]) == set(ARMS)
        for arm, bi in d1[c].items():
            got = out["d1_breakdown_incidence"][c][arm]
            assert got["floored_ever"] == list(bi.floored_ever) and got["n_records"] == list(bi.n_records)
            assert got["total"] == bi.total and got["share"] == bi.share
    assert sum(v["total"] for v in out["d1_breakdown_incidence"]["study"].values()) > 0
    # D2
    d2 = DM.member_gate_firings(six, member=MEMBER, arms=arms)
    for c in E.COHORTS:
        for arm, g in d2[c].items():
            got = out["d2_gate_firings"][c][arm]
            assert got["recorded"] == g.recorded == (arm in P.P6_ARMS)
            assert got["by_rule"] == (None if g.by_rule is None else {k: list(v) for k, v in g.by_rule.items()})
            assert got["routed"] == (None if g.routed is None else list(g.routed))
    # D3
    d3 = DM.member_uncertainty_calibration(six, member=MEMBER, arms=UQ)
    assert len(out["d3_uncertainty_calibration"]) == len(d3) == 2 * len(UQ) * len(E.SEED_PAIRS) * len(DM.VIEWS)
    for f in out["d3_uncertainty_calibration"]:
        cf = d3[(f["cohort"], f["arm"], tuple(f["seed_pair"]), f["view"])]
        assert (f["n_paired"], f["n_unscored"], f["n_unmatched"]) == (cf.n_paired, cf.n_unscored, cf.n_unmatched)
        assert f["spearman"] == cf.spearman and f["coverage"] == cf.coverage
        assert [b["mean_abs_error"] for b in f["bins"]] == [b.mean_abs_error for b in cf.bins]
    # The panels, every interval
    figs = P.panel_figures(P.load_member_panels(six, member=MEMBER, arms=arms), B=B)
    n = 0
    for (c, arm, item), fig in figs.items():
        got = out["panels"][c][arm][item]
        assert got["value"] == fig.value and got["numerator"] == fig.numerator
        assert got["interval"] == (None if fig.interval is None else list(fig.interval))
        n += 1
    assert n == sum(len(v) for c in E.COHORTS for v in out["panels"][c].values())
    assert any(item.startswith("P6") for item in out["panels"]["study"]["TFN"])
    # Headroom, every share and its interval, and G*
    hr = HR.headroom_member(six, member=MEMBER, arms=D.headroom_arms(arms), subsample_ids=STUDY_IDS, B=B)
    got = out["headroom"]
    assert len(got["shares"]) == len(hr.shares) == 2 * (len(ARMS) - 1)
    for s in got["shares"]:
        h = hr.shares[(s["arm"], s["ceiling"])]
        assert s["value"] == h.value and s["interval"] == (None if h.interval is None else list(h.interval))
    assert got["g_star"] == hr.g_star and got["g_star_interval"] == list(hr.g_star_interval)
    json.dumps(out)   # the table is JSON


def test_b_all_six_members_once_each(tmp_path, six):
    arms = _filed_arms(tmp_path)
    out = D.descriptive(six, arms, B=4, require_filed_sizes=False, subsample_ids=STUDY_IDS)
    assert [m["member"] for m in out["members"]] == list(E.MEMBERS)
    assert out["members"][E.MEMBERS.index("C350-monotone")]["panels"]["study"]["TFN"]
    with pytest.raises(D.DescriptiveRefused, match="six filed members"):
        D.descriptive(six, arms, B=4, require_filed_sizes=False, subsample_ids=STUDY_IDS, members=E.MEMBERS[:5])
    with pytest.raises(D.DescriptiveRefused, match="six filed members"):
        D.descriptive(six, arms, B=4, require_filed_sizes=False, subsample_ids=STUDY_IDS,
                      members=E.MEMBERS[:5] + E.MEMBERS[:1])


# ---------------------------------------------------------------------------
# (C) The refusals
# ---------------------------------------------------------------------------

def test_c_refused_before_the_code_marker_exists(tmp_path):
    with pytest.raises(D.DescriptiveRefused, match="before the freeze"):
        D.run(tmp_path / "no_race_day", marker=tmp_path / "no_marker.json", lists_file=tmp_path / "no_lists.json")


def test_c_refused_when_a_file_the_marker_names_has_moved(tmp_path):
    m = stand_in_marker(tmp_path)
    doc = json.loads(m.read_text(encoding="utf-8"))
    doc["files"]["src/evaluation/descriptive.py"] = "0" * 64
    m.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(D.DescriptiveRefused, match="before the freeze"):
        D.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json")


def test_c_refused_when_the_code_held_is_not_named_by_the_marker(tmp_path):
    """A marker naming only the generator's files (true bytes): the caller, the estimand and the libraries are not
    frozen, so it refuses before the lists or any race-day file is opened."""
    m = stand_in_marker(tmp_path, files=())
    with pytest.raises(D.DescriptiveRefused, match="code not frozen"):
        D.run(tmp_path / "no_race_day", marker=m, lists_file=tmp_path / "no_lists.json")
    held = D.loaded_src_files()
    for f in ("src/evaluation/descriptive.py", "src/evaluation/estimand.py", "src/evaluation/headline.py",
              "src/evaluation/panels.py", "src/evaluation/headroom.py", "src/evaluation/descriptive_measures.py"):
        assert f in held
    named = stand_in_marker(tmp_path, files=[f for f in held if f != "src/evaluation/panels.py"], name="m2.json")
    with pytest.raises(D.DescriptiveRefused, match="panels.py"):
        D.run(tmp_path / "no_race_day", marker=named, lists_file=tmp_path / "no_lists.json")


def test_c_the_live_tree_code_marker_holds():
    """The live tree's code marker."""
    # post-freeze guard; the marker exists and every file it names is on disk at its sha256.
    assert A.CODE_MARKER.exists()
    A.check_code_marker()


def test_c_the_entry_refuses_a_cohort_not_at_its_filed_size(tmp_path, six):
    path, sha = stand_in_lists_file(tmp_path)
    with pytest.raises(D.DescriptiveRefused, match="filed 2952"):
        D.run(six, marker=stand_in_marker(tmp_path), lists_file=path, lists_sha256=sha, B=2,
              ledger=stand_in_ledger(six, tmp_path))


def test_c_a_runner_outside_the_registered_cohort_is_refused(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    make_member(d, MEMBER, study_first=1_200_000)
    with pytest.raises(D.DescriptiveRefused, match="registered"):
        D.member_outputs(d, MEMBER, _filed_arms(tmp_path), B=2, require_filed_sizes=False,
                         subsample_ids=_ids("study", 1_200_000))
    path, sha = stand_in_lists_file(tmp_path)
    with pytest.raises(D.DescriptiveRefused, match="registered"):
        D.run(d, marker=stand_in_marker(tmp_path), lists_file=path, lists_sha256=sha, B=2,
              ledger=stand_in_ledger(d, tmp_path))


@pytest.mark.parametrize("uq_arms,match", [(("TFN",), "keep the record"),
                                           (("TFN", "TFN-noB", "xgb"), "keep the record")])
def test_c_the_uncertainty_files_must_be_exactly_the_registered_arms(tmp_path, uq_arms, match):
    d = tmp_path / "race_day"
    d.mkdir()
    make_member(d, MEMBER, uq_arms=uq_arms)
    with pytest.raises(D.DescriptiveRefused, match=match):
        D.member_outputs(d, MEMBER, _filed_arms(tmp_path), B=2, require_filed_sizes=False, subsample_ids=STUDY_IDS)


def test_c_an_arm_with_some_uncertainty_files_only_is_refused(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    make_member(d, MEMBER)
    gone = d / DM.uncertainty_file_name("TFN-noB", MEMBER, "confirmatory", E.SEED_PAIRS[3])
    gone.unlink()
    with pytest.raises(D.DescriptiveRefused, match="some cohorts or seed pairs only"):
        D.member_outputs(d, MEMBER, _filed_arms(tmp_path), B=2, require_filed_sizes=False, subsample_ids=STUDY_IDS)


def test_c_an_uncertainty_file_of_other_runners_is_refused(tmp_path):
    d = tmp_path / "race_day"
    d.mkdir()
    make_member(d, MEMBER)
    pair = E.SEED_PAIRS[1]
    uf = DM.read_uncertainty_file(d / DM.uncertainty_file_name("TFN", MEMBER, "confirmatory", pair), member=MEMBER,
                                  cohort="confirmatory")
    rows = uf.rows[:-1] + (DM.UncertaintyRow(runner_id="r2002999", weeks=uf.rows[-1].weeks),)
    DM.write_uncertainty_file(d, DM.UncertaintyFile(arm="TFN", member=MEMBER, cohort="confirmatory", seed_pair=pair,
                                                    rows=rows))
    with pytest.raises(D.DescriptiveRefused, match="other runners"):
        D.member_outputs(d, MEMBER, _filed_arms(tmp_path), B=2, require_filed_sizes=False, subsample_ids=STUDY_IDS)
