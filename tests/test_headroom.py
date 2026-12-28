"""
`src/evaluation/headroom.py` on constructed files. The headroom share per member and per ceiling,
both labeled; G* = P(rung 2) - P(rung 3) with its interval; nothing clipped; descriptive, with the caveat. The
files are constructed; no figure is kept. Header: tests/test_reference_rungs.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import estimand as E
from src.simulation import reference_rungs as RR

from src.evaluation import headroom as HR

SUB = tuple(f"r{i:05d}" for i in range(100, 400))                    # a constructed 300-runner subsample


FULL = tuple(f"r{i:05d}" for i in range(90, 410))                    # an arm's full-cohort file holds more runners


H_MEMBER = "C350-monotone"


def _perf(label, k, rid):
    """A constructed race-day performance per (label, seed pair index, runner), some floored."""
    base = {"type_blind": 0.80, "ceiling-open": 0.95, "ceiling-closed": 0.97, "xgb": 0.85, "TFN": 0.70}[label]
    i = int(rid[1:])
    v = base + 0.01 * ((i * 7 + k * 3) % 11) - 0.05
    return 0.0 if (label == "xgb" and i % 97 == 0) else v


def _vdot(rid):
    return 40.0 + (int(rid[1:]) % 13)


def _write_headroom_member(d, labels=("type_blind", "ceiling-open", "ceiling-closed", "xgb", "TFN"), drop=None):
    for label in labels:
        ids = SUB if label in RR.RUNGS else FULL
        for k, pair in enumerate(E.SEED_PAIRS):
            if (label, k) == drop:
                continue
            rows = tuple(E.RunnerRow(rid, _perf(label, k, rid), _perf(label, k, rid) == 0.0,
                                     min(_perf(label, k, rid), 0.9), _vdot(rid)) for rid in ids)
            E.write_runner_file(d, E.RunnerFile(arm=label, member=H_MEMBER, cohort="study", seed_pair=pair,
                                                rows=rows))


def _pace(label):
    """[pair, runner] pace on SUB, typed from estimand.race_day_pace, with the floor 0.5."""
    return np.array([[E.race_day_pace(_perf(label, k, rid), _vdot(rid)) for rid in SUB] for k in range(5)])


def test_the_share_and_g_star_on_constructed_files(tmp_path):
    _write_headroom_member(tmp_path)
    out = HR.headroom_member(tmp_path, member=H_MEMBER, arms=("xgb", "TFN"), subsample_ids=SUB, B=200)
    mean = {lab: float(_pace(lab).mean()) for lab in ("type_blind", "ceiling-open", "ceiling-closed", "xgb", "TFN")}
    assert out.means == pytest.approx(mean, rel=1e-12)
    for arm in ("xgb", "TFN"):
        for ceiling in RR.RUNGS:
            want = (mean[arm] - mean["type_blind"]) / (mean[ceiling] - mean["type_blind"])
            assert out.shares[(arm, ceiling)].value == pytest.approx(want, rel=1e-12)
            assert out.shares[(arm, ceiling)].descriptive is True and out.shares[(arm, ceiling)].caveat == HR.CAVEAT
    # lower pace is better: a ceiling and an arm faster than the floor give a positive share
    assert mean["ceiling-open"] < mean["type_blind"] and mean["xgb"] < mean["type_blind"]
    assert out.shares[("xgb", "ceiling-open")].value > 0
    # nothing clipped: TFN slower than the floor gives a negative share, reported as computed
    assert mean["TFN"] > mean["type_blind"] and out.shares[("TFN", "ceiling-closed")].value < 0
    assert out.g_star == pytest.approx(mean["ceiling-open"] - mean["ceiling-closed"], rel=1e-12)
    # The interval's draws on the subsample: five seed pairs, then the 300 runners, each with replacement, from
    # default_rng([9312, member index]); the same draws for every label (typed from estimand.bootstrap_member)
    rng = np.random.default_rng([9312, E.member_index(H_MEMBER)])
    po, pc = _pace("ceiling-open"), _pace("ceiling-closed")
    reps = []
    for _ in range(200):
        s = np.bincount(rng.integers(0, 5, size=5), minlength=5).astype(float)
        r = np.bincount(rng.integers(0, 300, size=300), minlength=300).astype(float)
        w = np.outer(s, r) / (s.sum() * r.sum())
        reps.append(float((po * w).sum() - (pc * w).sum()))
    lo, hi = np.percentile(reps, 2.5, method="linear"), np.percentile(reps, 97.5, method="linear")
    assert out.g_star_interval == pytest.approx((lo, hi), rel=1e-9)
    assert out.g_star_about_zero == (lo <= 0.0 <= hi)
    assert out.shares[("xgb", "ceiling-open")].interval is not None


def test_a_denominator_of_zero_leaves_the_share_undefined_not_clipped():
    assert HR.share(310.0, 300.0, 300.0) is None
    assert HR.share(290.0, 300.0, 280.0) == pytest.approx(0.5)
    assert HR.share(260.0, 300.0, 280.0) == pytest.approx(2.0)                 # above 1: as computed
    assert HR.share(310.0, 300.0, 280.0) == pytest.approx(-0.5)                # below 0: as computed


@pytest.mark.parametrize("drop", [("type_blind", 2), ("ceiling-open", 0), ("ceiling-closed", 4)])
def test_a_member_missing_the_floors_or_a_rungs_file_is_refused(drop, tmp_path):
    _write_headroom_member(tmp_path, drop=drop)
    with pytest.raises(E.RecordRefused):
        HR.headroom_member(tmp_path, member=H_MEMBER, arms=("xgb",), subsample_ids=SUB, B=10)


def test_arms_rows_are_their_full_cohort_files_on_the_300_ids_only(tmp_path):
    _write_headroom_member(tmp_path)
    rec = HR.load_headroom(tmp_path, member=H_MEMBER, arms=("xgb",), subsample_ids=SUB)
    assert rec.runner_ids == SUB and rec.labels[:3] == ("type_blind", "ceiling-open", "ceiling-closed")
    assert np.array_equal(rec.pace[rec.labels.index("xgb")], _pace("xgb"))
    with pytest.raises(E.RecordRefused):                                     # the subsample is 300 runners
        HR.load_headroom(tmp_path, member=H_MEMBER, arms=("xgb",), subsample_ids=SUB[:-1])
    with pytest.raises(E.RecordRefused):                                     # an arm file missing a subsample runner
        HR.load_headroom(tmp_path, member=H_MEMBER, arms=("xgb",), subsample_ids=SUB[1:] + ("r00500",))


def test_a_rung_file_of_other_runners_is_refused(tmp_path):
    _write_headroom_member(tmp_path)
    rows = tuple(E.RunnerRow(rid, 0.9, False, 0.9, _vdot(rid)) for rid in FULL)
    E.write_runner_file(tmp_path, E.RunnerFile(arm="ceiling-closed", member=H_MEMBER, cohort="study",
                                               seed_pair=E.SEED_PAIRS[1], rows=rows))
    with pytest.raises(E.RecordRefused):
        HR.headroom_member(tmp_path, member=H_MEMBER, arms=("xgb",), subsample_ids=SUB, B=10)
