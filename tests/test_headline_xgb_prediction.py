"""The signed xgb prediction's quantity in the headline analysis, `src/evaluation/headline.py`, on stand-in files.

The prediction: per member, D_X = P-bar(xgb) - P-bar(TFN) on the
confirmatory cohort, its interval for D_X with the pair fixed, and the outcome confirmed (the whole 95% interval
below 0), wrong (the whole interval above 0) or undecided; the count in each outcome across the six members.

Every record here is constructed (tests/test_headline.py's construction, imported): no generator, arm or real runner is read.
"""

from __future__ import annotations

import json
from typing import Dict

import numpy as np
import pytest

from src.evaluation import estimand as E
from src.evaluation import headline as H
from tests.test_headline import (STAND_IN, ids, stand_in_lists_file, stand_in_marker, stand_in_acceptance_result,
                                     write_member)

# Stand-in lists holding the pair's labels, "xgb" and "TFN", both adaptive.
PX = dict(STAND_IN, status="stand-in for tests", adaptive=["TFN", "xgb"], talaria=["TFN"],
          substitutes=[["TFN", "x1"]])
N_S, N_C = 12, 14
B = 200


def paces(seed: int, kind: str) -> Dict[str, Dict[str, np.ndarray]]:
    """(5, n) race-day paces in s/km per arm and cohort. The runners' base paces spread over 330 to 420 s/km, so each
    arm's own interval is wide; `xgb` is built from TFN's paces runner by runner, so the paired difference is not.
    kind: "confirmed" (xgb 0.8 to 1.2 s/km faster than TFN in every cell), "wrong" (as much slower), "straddle"
    (+3 and -3 s/km on alternate runners: mean difference 0)."""
    g = np.random.default_rng(seed)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for cohort, n in (("study", N_S), ("confirmatory", N_C)):
        base = g.uniform(330.0, 420.0, size=n)[None, :]
        arms = {a: base + o + g.normal(0.0, 0.3, size=(5, n))
                for a, o in (("f1", 0.0), ("f2", 1.0), ("TFN", -3.0), ("x1", -6.0))}
        if kind == "confirmed":
            arms["xgb"] = arms["TFN"] - 1.0 + g.uniform(-0.2, 0.2, size=(5, n))
        elif kind == "wrong":
            arms["xgb"] = arms["TFN"] + 1.0 + g.uniform(-0.2, 0.2, size=(5, n))
        elif kind == "straddle":
            arms["xgb"] = arms["TFN"] + np.where(np.arange(n) % 2 == 0, 3.0, -3.0)[None, :]
        else:
            raise ValueError(kind)
        for a, arr in arms.items():
            out.setdefault(a, {})[cohort] = arr
    return out


def classes_px(tmp_path):
    path, sha = stand_in_lists_file(tmp_path, PX, name="lists_px.json")
    return H.class_lists_from_file(path, sha)[0]


def one_member(tmp_path, kind: str, member: str = "C350-monotone", seed: int = 7):
    d = tmp_path / f"race_day_{kind}"
    d.mkdir()
    write_member(d, member, paces(seed, kind))
    classes = classes_px(tmp_path)
    rec = E.load_member(d, member=member, arms=classes.all_arms())
    return rec, classes, H.member_figures(rec, classes, B=B, require_filed_sizes=False)


# ---------------------------------------------------------------------------
# The three outcomes
# ---------------------------------------------------------------------------

def test_confirmed_when_xgb_is_faster_in_every_resample(tmp_path):
    rec, classes, fig = one_member(tmp_path, "confirmed")
    px = fig["xgb_prediction"]
    reps = E.bootstrap_member(rec, classes, B=B, require_filed_sizes=False)
    diff = (reps.confirmatory_means[:, reps.arms.index("xgb")] - reps.confirmatory_means[:, reps.arms.index("TFN")])
    assert (diff < 0).all()                       # xgb faster in every resample
    assert px["d_x"] < 0 and px["d_x_interval"][1] < 0
    assert px["outcome"] == "confirmed"
    assert px["xgb_arm"] == "xgb" and px["tfn_arm"] == "TFN" and px["descriptive"] is True
    assert px["d_x"] == pytest.approx(-1.0 * E.KM_PER_MILE, abs=0.1 * E.KM_PER_MILE)   # s/mi


def test_wrong_when_tfn_is_faster_in_every_resample(tmp_path):
    _, _, fig = one_member(tmp_path, "wrong")
    px = fig["xgb_prediction"]
    assert px["d_x"] > 0 and px["d_x_interval"][0] > 0
    assert px["outcome"] == "wrong"


def test_undecided_when_the_interval_straddles_zero(tmp_path):
    _, _, fig = one_member(tmp_path, "straddle")
    px = fig["xgb_prediction"]
    lo, hi = px["d_x_interval"]
    assert lo < 0 < hi
    assert px["outcome"] == "undecided"


@pytest.mark.parametrize("interval,want", [((-2.0, -1.0), "confirmed"), ((1.0, 2.0), "wrong"),
                                           ((-1.0, 1.0), "undecided"), ((-1.0, 0.0), "undecided"),
                                           ((0.0, 1.0), "undecided"), ((0.0, 0.0), "undecided")])
def test_the_filed_rule_on_the_interval(interval, want):
    """Confirmed only when the whole interval is below 0, wrong only when the whole interval is above 0."""
    assert H.xgb_prediction_outcome(interval) == want


# ---------------------------------------------------------------------------
# The point and the interval
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["confirmed", "wrong", "straddle"])
def test_the_point_is_the_two_confirmatory_means_difference(tmp_path, kind):
    rec, classes, fig = one_member(tmp_path, kind)
    arm = fig["per_arm"]
    assert fig["xgb_prediction"]["d_x"] == arm["xgb"]["confirmatory_mean"] - arm["TFN"]["confirmatory_mean"]
    est = E.estimate_member(rec, classes, require_filed_sizes=False)
    assert fig["xgb_prediction"]["d_x"] == est.confirmatory_means["xgb"] - est.confirmatory_means["TFN"]


def test_the_interval_is_the_paired_resamples_not_the_two_marginal_intervals(tmp_path):
    """The two arms' own confirmatory intervals overlap (the runners' spread), yet the paired interval of their
    difference, from the same resamples, excludes zero."""
    rec, classes, fig = one_member(tmp_path, "confirmed")
    xi, ti = fig["per_arm"]["xgb"]["confirmatory_interval"], fig["per_arm"]["TFN"]["confirmatory_interval"]
    assert xi[0] <= ti[1] and ti[0] <= xi[1]                     # the marginal intervals overlap
    lo, hi = fig["xgb_prediction"]["d_x_interval"]
    assert hi < 0                                                 # the paired interval excludes zero
    assert lo > xi[0] - ti[1] and hi < xi[1] - ti[0]              # far narrower than any marginal combination
    reps = E.bootstrap_member(rec, classes, B=B, require_filed_sizes=False)
    paired = (reps.confirmatory_means[:, reps.arms.index("xgb")] - reps.confirmatory_means[:, reps.arms.index("TFN")])
    assert fig["xgb_prediction"]["d_x_interval"] == list(E.percentile_interval(paired))
    assert fig["xgb_prediction"]["B"] == B == fig["B"]


def test_the_pair_is_fixed_not_reselected(tmp_path):
    """x1 (excluded) and f1, f2 never enter D_X: the pair is xgb and TFN whatever selection picks."""
    _, _, fig = one_member(tmp_path, "wrong")
    assert fig["adaptive_best"] == "TFN"                          # TFN is A here; D_X is still xgb against TFN
    assert (fig["xgb_prediction"]["xgb_arm"], fig["xgb_prediction"]["tfn_arm"]) == H.XGB_PREDICTION_ARMS == ("xgb", "TFN")


# ---------------------------------------------------------------------------
# The count across all six members, whatever the headline family
# ---------------------------------------------------------------------------

KINDS = {"C300-turnover": "confirmed", "C300-monotone": "confirmed", "C350-turnover": "wrong",
         "C350-monotone": "straddle", "C400-turnover": "straddle", "C400-monotone": "straddle"}


@pytest.mark.parametrize("family", [E.MEMBERS, ("C300-turnover", "C300-monotone")])
def test_the_count_is_across_the_six_members(tmp_path, family):
    d = tmp_path / "race_day"
    d.mkdir()
    for i, (m, kind) in enumerate(KINDS.items()):
        write_member(d, m, paces(200 + i, kind))
    classes = classes_px(tmp_path)
    out = H.headline(d, classes, family=family, study_ids=ids("study", N_S), B=60, require_filed_sizes=False)
    px = out["xgb_prediction"]
    want = {"confirmed": "confirmed", "wrong": "wrong", "straddle": "undecided"}
    assert px["members"] == {m: want[k] for m, k in KINDS.items()}
    assert px["counts"] == {"confirmed": 2, "wrong": 1, "undecided": 3}
    assert sum(px["counts"].values()) == 6
    every = out["members"] + (out["sensitivity"]["members"] if out["sensitivity"] else [])
    assert sorted(m["member"] for m in every) == sorted(E.MEMBERS)
    for m in every:
        assert px["members"][m["member"]] == m["xgb_prediction"]["outcome"]
    # descriptive: the estimand's figures and range do not read it
    assert set(out["range"]) == {"delta", "alpha"}


def test_the_summary_refuses_anything_but_the_six_in_order():
    members = [{"member": m, "xgb_prediction": {"outcome": "undecided"}} for m in E.MEMBERS]
    assert H.xgb_prediction_summary(members)["counts"] == {"confirmed": 0, "wrong": 0, "undecided": 6}
    with pytest.raises(H.HeadlineRefused, match="six filed members"):
        H.xgb_prediction_summary(members[:2])
    with pytest.raises(H.HeadlineRefused, match="six filed members"):
        H.xgb_prediction_summary(members[::-1])


def test_lists_without_the_pair_give_no_figure(tmp_path):
    """tests/test_headline.py's stand-in lists name neither xgb nor TFN: the figure is None, never a substitute pair."""
    d = tmp_path / "race_day"
    d.mkdir()
    write_member(d, "C300-turnover", {a: v for a, v in paces(3, "confirmed").items() if a in ("f1", "f2", "x1")}
                 | {"a1": paces(3, "confirmed")["TFN"], "a2": paces(3, "confirmed")["xgb"]})
    path, sha = stand_in_lists_file(tmp_path)
    classes = H.class_lists_from_file(path, sha)[0]
    rec = E.load_member(d, member="C300-turnover", arms=classes.all_arms())
    assert H.member_figures(rec, classes, B=20, require_filed_sizes=False)["xgb_prediction"] is None


# ---------------------------------------------------------------------------
# The entry refuses lists that do not name both arms
# ---------------------------------------------------------------------------

def _entry_past_its_guards(tmp_path, monkeypatch, filing_doc, kinds):
    """`run` with the code marker, acceptance and ledger guards stood in, on stand-in lists and
    members; `headline` is called with require_filed_sizes=False so the small stand-in cohorts pass."""
    d = tmp_path / "data" / "race_day"
    d.mkdir(parents=True)
    for i, (m, kind) in enumerate(kinds.items()):
        if filing_doc is PX:
            write_member(d, m, paces(300 + i, kind))
        else:
            p = paces(300 + i, kind)
            write_member(d, m, {"f1": p["f1"], "f2": p["f2"], "x1": p["x1"], "a1": p["TFN"], "a2": p["xgb"]})
    path, sha = stand_in_lists_file(tmp_path, filing_doc, name="lists_entry.json")
    real = H.headline
    monkeypatch.setattr(H.A, "check_code_marker", lambda marker: "0" * 64)
    monkeypatch.setattr(H, "check_marker_names_code", lambda marker, sha: None)
    monkeypatch.setattr(H, "read_frozen_acceptance_result", lambda p, s: ({"verdict": "FAIL", "c": None}, "0" * 64))
    monkeypatch.setattr(H, "check_ledgered", lambda race_day_dir, ledger: 0)
    monkeypatch.setattr(H, "headline", lambda *a, **k: real(*a, **dict(k, require_filed_sizes=False)))
    return H.run(d, lists_file=path, lists_sha256=sha, study_ids=ids("study", N_S), B=20)


def test_the_entry_refuses_lists_without_xgb_or_tfn(tmp_path, monkeypatch):
    """tests/test_headline.py's lists name neither arm: the entry refuses the table rather than write it without D_X."""
    with pytest.raises(H.HeadlineRefused, match="the XGBoost prediction's D_X"):
        _entry_past_its_guards(tmp_path, monkeypatch, STAND_IN, KINDS)


def test_the_entry_writes_the_count_on_lists_naming_both(tmp_path, monkeypatch):
    table = _entry_past_its_guards(tmp_path, monkeypatch, PX, KINDS)
    assert table["schema_version"] == H.TABLE_SCHEMA_VERSION == 3
    assert table["xgb_prediction"]["counts"] == {"confirmed": 2, "wrong": 1, "undecided": 3}
    json.dumps(table)                                             # the table writes as JSON


def test_the_filed_lists_name_both_arms():
    classes, _ = H.class_lists_from_file()
    assert set(H.XGB_PREDICTION_ARMS) <= set(classes.all_arms())
    assert "xgb" in classes.adaptive and "TFN" in classes.adaptive
