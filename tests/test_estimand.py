"""The estimand module, tested on constructed records. The seed pairs are resampled, as specified.
Every record here is constructed: no generator, no arm, no estimand value of the study is read.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pytest

from src.data_gen import daniels
from src.evaluation import estimand as E

KM = 42.195
MEMBER0 = "C300-turnover"
MEMBER1 = "C300-monotone"


# ---------------------------------------------------------------------------
# Constructed records
# ---------------------------------------------------------------------------

def study_ids(n: int) -> List[str]:
    return [f"r{48 + i:05d}" for i in range(n)]


def confirmatory_ids(n: int) -> List[str]:
    return [f"r{2_000_000 + i:05d}" for i in range(n)]


def perf_for_pace(pace_s_per_km: float, vdot0: float) -> float:
    """The race-day performance at which the race-day pace equals pace_s_per_km (the inverse, through daniels)."""
    return daniels.vdot_from_race(KM, pace_s_per_km * KM / 60.0) / vdot0


def default_vdots(cohort: str, n: int) -> List[float]:
    """The constructed runners' VDOT0, one per runner in index order (a field of the file)."""
    if cohort == "study":
        return [32.0 + 15.0 * i / max(1, n - 1) for i in range(n)]
    return [31.0 + 16.0 * i / max(1, n - 1) for i in range(n)]


def write_member(directory: Path, member: str, perf: Mapping[str, Mapping[str, np.ndarray]],
                 min_sod: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None,
                 vdots: Optional[Mapping[str, Sequence[float]]] = None) -> None:
    """perf[arm][cohort] is an array (5 seed pairs, n runners) of race-day performance; vdots[cohort] the runners'
    VDOT0."""
    for arm, by_cohort in perf.items():
        for cohort, arr in by_cohort.items():
            arr = np.asarray(arr, dtype=float)
            ids = study_ids(arr.shape[1]) if cohort == "study" else confirmatory_ids(arr.shape[1])
            vs = list(vdots[cohort]) if vdots is not None else default_vdots(cohort, arr.shape[1])
            for k, pair in enumerate(E.SEED_PAIRS):
                mins = (np.minimum(arr[k], 1.0) if min_sod is None
                        else np.asarray(min_sod[arm][cohort], dtype=float)[k])
                rows = tuple(E.RunnerRow(runner_id=rid, raceday_performance=float(p),
                                         floored_raceday=bool(p == 0.0),
                                         min_start_of_day_performance=float(m), vdot0=float(v))
                             for rid, p, m, v in zip(ids, arr[k], mins, vs))
                E.write_runner_file(directory, E.RunnerFile(arm=arm, member=member, cohort=cohort,
                                                            seed_pair=pair, rows=rows))


def vdot_map(n_study: int, n_conf: int, vdots: Optional[Sequence[float]] = None) -> Dict[str, float]:
    ids = study_ids(n_study) + confirmatory_ids(n_conf)
    if vdots is None:
        vdots = [30.0 + 20.0 * i / max(1, len(ids) - 1) for i in range(len(ids))]
    return dict(zip(ids, vdots))


def perf_from_paces(paces: np.ndarray, vdots: Sequence[float]) -> np.ndarray:
    out = np.empty_like(paces, dtype=float)
    for k in range(paces.shape[0]):
        for i in range(paces.shape[1]):
            out[k, i] = perf_for_pace(float(paces[k, i]), vdots[i])
    return out


def build(tmp_path: Path, paces: Mapping[str, Mapping[str, np.ndarray]], member: str = MEMBER0,
          vdot_study: Optional[Sequence[float]] = None, vdot_conf: Optional[Sequence[float]] = None):
    """Write a member's files whose race-day paces are `paces[arm][cohort]` (5 x n, s/km); return (records, vdot0)."""
    some = next(iter(paces.values()))
    n_s, n_c = some["study"].shape[1], some["confirmatory"].shape[1]
    vs = list(vdot_study) if vdot_study is not None else default_vdots("study", n_s)
    vc = list(vdot_conf) if vdot_conf is not None else default_vdots("confirmatory", n_c)
    perf = {arm: {"study": perf_from_paces(np.asarray(p["study"], float), vs),
                  "confirmatory": perf_from_paces(np.asarray(p["confirmatory"], float), vc)}
            for arm, p in paces.items()}
    write_member(tmp_path, member, perf, vdots={"study": vs, "confirmatory": vc})
    vdot0 = dict(zip(study_ids(n_s), vs))
    vdot0.update(zip(confirmatory_ids(n_c), vc))
    records = E.load_member(tmp_path, member=member, arms=sorted(paces))
    return records, vdot0


def base_paces(n: int, seed: int, lo: float = 330.0, hi: float = 420.0) -> np.ndarray:
    """A (5, n) array of paces with spread across runners and some across seed pairs."""
    g = np.random.default_rng(seed)
    runner = g.uniform(lo, hi, size=n)
    return runner[None, :] + g.normal(0.0, 2.0, size=(5, n))


# ---------------------------------------------------------------------------
# Declared constants
# ---------------------------------------------------------------------------

def test_filed_constants():
    assert E.RACE_DISTANCE_KM == 42.195
    assert E.PACE_FLOOR == 0.5
    assert E.FLOOR_SENSITIVITY == (0.25, 0.75)
    assert E.BOOTSTRAP_B == 2000
    assert E.BOOTSTRAP_ROOT == 9312
    assert E.INTERVAL_PERCENTILES == (2.5, 97.5)
    assert E.SEED_PAIRS == ((42, 42), (1042, 43), (2042, 44), (3042, 45), (4042, 46))
    assert E.MEMBERS == ("C300-turnover", "C300-monotone", "C350-turnover",
                         "C350-monotone", "C400-turnover", "C400-monotone")
    assert [E.member_index(m) for m in E.MEMBERS] == [0, 1, 2, 3, 4, 5]
    assert E.FILED_COHORT_SIZES == {"study": 2952, "confirmatory": 3000}


# ---------------------------------------------------------------------------
# The pace
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vdot0", [20.56, 33.3, 47.38, 60.0])
def test_pace_at_performance_one_equals_intake_pace(vdot0):
    expected = 60.0 * daniels.race_time_from_vdot(KM, vdot0) / E.RACE_DISTANCE_MI   # s/mi
    assert E.race_day_pace(1.0, vdot0) == expected
    assert E.intake_pace(vdot0) == expected
    # The read's speed is the intake race speed: km/h x (s/mi) = 3600 x 1.609344.
    assert E.intake_race_speed_kmh(vdot0) * E.intake_pace(vdot0) == pytest.approx(3600.0 * E.KM_PER_MILE, rel=1e-12)


def test_pace_monotone_in_performance():
    vdot0 = 41.0
    perfs = np.linspace(0.5, 1.6, 45)
    paces = [E.race_day_pace(float(p), vdot0) for p in perfs]
    assert all(a > b for a, b in zip(paces, paces[1:]))


def test_floor_at_zero_and_below_half():
    vdot0 = 38.0
    at_floor = E.race_day_pace(0.5, vdot0)
    assert at_floor == 60.0 * daniels.race_time_from_vdot(KM, vdot0 * 0.5) / E.RACE_DISTANCE_MI
    for p in (0.0, 1e-9, 0.1, 0.25, 0.4999999):
        assert E.race_day_pace(p, vdot0) == at_floor
    assert E.race_day_pace(0.5000001, vdot0) < at_floor
    # The declared sensitivity floors move the floor and nothing else.
    for floor in E.FLOOR_SENSITIVITY:
        f = E.race_day_pace(floor, vdot0, floor=floor)
        assert E.race_day_pace(0.0, vdot0, floor=floor) == f
        assert E.race_day_pace(floor + 0.01, vdot0, floor=floor) < f


# ---------------------------------------------------------------------------
# The per-runner file (its format is defined in the module)
# ---------------------------------------------------------------------------

def _one_file(member=MEMBER0, cohort="study", arm="f1", pair=(42, 42), perfs=(0.9, 1.1)):
    ids = study_ids(len(perfs)) if cohort == "study" else confirmatory_ids(len(perfs))
    rows = tuple(E.RunnerRow(rid, float(p), bool(p == 0.0), float(min(p, 1.0)), 40.0 + i)
                 for i, (rid, p) in enumerate(zip(ids, perfs)))
    return E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair, rows=rows)


def test_file_round_trip_is_exact(tmp_path):
    rf = _one_file(perfs=(0.0, 0.123456789012345, 1.0, 1.0000000000000002))
    path = E.write_runner_file(tmp_path, rf)
    assert path.name == E.runner_file_name("f1", MEMBER0, "study", (42, 42))
    back = E.read_runner_file(path, member=MEMBER0, cohort="study")
    assert back == rf


def test_file_from_another_member_is_refused(tmp_path):
    path = E.write_runner_file(tmp_path, _one_file(member=MEMBER1))
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(path, member=MEMBER0, cohort="study")
    # Renamed to look like member 0's file: the header still refuses it.
    fake = tmp_path / E.runner_file_name("f1", MEMBER0, "study", (42, 42))
    path.rename(fake)
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(fake, member=MEMBER0, cohort="study")
    with pytest.raises(E.RecordRefused):
        E.load_member(tmp_path, member=MEMBER0, arms=["f1"])


def test_file_from_another_cohort_is_refused(tmp_path):
    path = E.write_runner_file(tmp_path, _one_file(cohort="confirmatory"))
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(path, member=MEMBER0, cohort="study")
    fake = tmp_path / E.runner_file_name("f1", MEMBER0, "study", (42, 42))
    path.rename(fake)
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(fake, member=MEMBER0, cohort="study")


def test_reader_refuses_malformed_records(tmp_path):
    # floored_raceday must be "race-day performance exactly 0.0".
    import json
    path = E.write_runner_file(tmp_path, _one_file(perfs=(0.3, 1.1)))
    doc = json.loads(path.read_bytes())
    doc["runners"][0][2] = True
    path.write_bytes(json.dumps(doc).encode("utf-8"))
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(path, member=MEMBER0, cohort="study")
    bad = E.RunnerFile(arm="f1", member=MEMBER0, cohort="study", seed_pair=(42, 42),
                       rows=(E.RunnerRow("r00048", 0.3, True, 0.3, 40.0),))
    with pytest.raises(E.RecordRefused):   # the writer refuses it too
        E.write_runner_file(tmp_path, bad)
    with pytest.raises(E.RecordRefused):   # a seed pair that is not declared
        E.write_runner_file(tmp_path, _one_file(pair=(42, 43)))
    with pytest.raises(E.RecordRefused):   # a member that is not declared
        E.write_runner_file(tmp_path, _one_file(member="C325-turnover"))
    with pytest.raises(E.RecordRefused):   # a cohort the estimand does not read
        E.write_runner_file(tmp_path, _one_file(cohort="practice"))


def test_load_member_refuses_a_missing_seed_pair(tmp_path):
    n = 4
    p = {"f1": {"study": base_paces(n, 1), "confirmatory": base_paces(n, 2)}}
    build(tmp_path, p)
    (tmp_path / E.runner_file_name("f1", MEMBER0, "confirmatory", (3042, 45))).unlink()
    with pytest.raises(E.RecordRefused):
        E.load_member(tmp_path, member=MEMBER0, arms=["f1"])


# ---------------------------------------------------------------------------
# The floored counts and the less-race-ready count
# ---------------------------------------------------------------------------

def test_floored_counts(tmp_path):
    perf = np.tile(np.array([0.0, 0.0, 0.3, 0.9, 1.0, 1.2]), (5, 1))
    mins = np.tile(np.array([0.0, 0.0, 0.3, 0.0, 0.8, 1.0]), (5, 1))
    perf[4] = [0.0, 0.7, 0.7, 0.7, 1.0, 1.0]
    mins[4] = [0.0, 0.7, 0.7, 0.7, 1.0, 1.0]
    write_member(tmp_path, MEMBER0, {"f1": {"study": perf, "confirmatory": perf}},
                 min_sod={"f1": {"study": mins, "confirmatory": mins}})
    rec = E.load_member(tmp_path, member=MEMBER0, arms=["f1"])
    counts = E.floor_counts(rec.study)["f1"]
    assert counts.n_records == (6, 6, 6, 6, 6)
    assert counts.floored_raceday == (2, 2, 2, 2, 1)
    assert counts.floored_ever == (3, 3, 3, 3, 1)
    assert counts.between_zero_and_floor == (1, 1, 1, 1, 0)
    assert counts.less_race_ready == (4, 4, 4, 4, 4)
    assert counts.total("floored_raceday") == 9
    assert counts.total("floored_ever") == 13


# ---------------------------------------------------------------------------
# P-bar, selection, Delta and alpha
# ---------------------------------------------------------------------------

def test_delta_and_alpha_recovered_when_adaptive_is_faster_by_a_known_amount(tmp_path):
    n_s, n_c, d = 12, 15, 7.25
    fs, fc = base_paces(n_s, 11), base_paces(n_c, 12)
    paces = {"fixed_x": {"study": fs, "confirmatory": fc},
             "adapt_y": {"study": fs - d, "confirmatory": fc - d}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("adapt_y",))
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    assert (est.fixed_best, est.adaptive_best) == ("fixed_x", "adapt_y")
    assert est.delta == pytest.approx(d * E.KM_PER_MILE, abs=1e-6)   # the stand-in paces are s/km; Delta is s/mi
    assert est.alpha == pytest.approx(fc.mean() / (fc.mean() - d), rel=1e-9)
    # P-bar is the mean over runners and the five seed pairs of per-runner pace.
    assert est.confirmatory_means["fixed_x"] == pytest.approx(fc.mean() * E.KM_PER_MILE, abs=1e-6)
    assert est.study_means["adapt_y"] == pytest.approx((fs - d).mean() * E.KM_PER_MILE, abs=1e-6)


def test_selection_is_on_the_study_cohort(tmp_path):
    n = 10
    f = base_paces(n, 21)
    a = base_paces(n, 22)
    paces = {"fixed_x": {"study": f, "confirmatory": f},
             "a1": {"study": a - 4.0, "confirmatory": a},           # best on the study cohort
             "a2": {"study": a, "confirmatory": a - 4.0}}           # best on the confirmatory cohort
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1", "a2"))
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    assert est.adaptive_best == "a1"
    assert est.delta == pytest.approx((f.mean() - a.mean()) * E.KM_PER_MILE, abs=1e-6)


def test_excluded_arm_never_selected(tmp_path):
    n = 10
    f = base_paces(n, 31)
    paces = {"fixed_x": {"study": f, "confirmatory": f},
             "type_blind_ll": {"study": f - 30, "confirmatory": f - 30},
             "a1": {"study": f - 5, "confirmatory": f - 5},
             "TFN-noG": {"study": f - 40, "confirmatory": f - 40}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x", "type_blind_ll"), adaptive=("a1", "TFN-noG"),
                       excluded=("type_blind_ll", "TFN-noG"))
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    assert (est.fixed_best, est.adaptive_best) == ("fixed_x", "a1")
    # Excluded arms are still tabulated, descriptively.
    assert set(est.confirmatory_means) == {"fixed_x", "type_blind_ll", "a1", "TFN-noG"}
    reps = E.bootstrap_member(rec, cls, B=200, require_filed_sizes=False)
    assert set(reps.fixed_best) == {"fixed_x"} and set(reps.adaptive_best) == {"a1"}
    with pytest.raises(E.RecordRefused):
        E.ClassLists(fixed=("type_blind_ll",), adaptive=("a1",), excluded=("type_blind_ll",)).candidates("fixed")


def test_exact_ties_go_to_the_alphabetically_first_label():
    assert E.select_lowest({"b_arm": 1.0, "a_arm": 1.0, "c": 2.0}, ["b_arm", "a_arm", "c"]) == "a_arm"
    assert E.select_lowest({"b": 1.0, "a": 1.5}, ["a", "b"]) == "b"
    # Plain code-point order.
    assert E.select_lowest({"TFN": 1.0, "logreg": 1.0}, ["logreg", "TFN"]) == "TFN"


def test_filed_cohort_sizes_are_required_by_default(tmp_path):
    n = 4
    p = {"fixed_x": {"study": base_paces(n, 1), "confirmatory": base_paces(n, 2)},
         "a1": {"study": base_paces(n, 3), "confirmatory": base_paces(n, 4)}}
    rec, vdot0 = build(tmp_path, p)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1",))
    with pytest.raises(E.RecordRefused):
        E.estimate_member(rec, cls)
    with pytest.raises(E.RecordRefused):
        E.bootstrap_member(rec, cls, B=5)


# ---------------------------------------------------------------------------
# The interval
# ---------------------------------------------------------------------------

def _two_arm(tmp_path, n_s=20, n_c=25, d=6.0, member=MEMBER0):
    fs, fc = base_paces(n_s, 41), base_paces(n_c, 42)
    paces = {"fixed_x": {"study": fs, "confirmatory": fc},
             "adapt_y": {"study": fs - d, "confirmatory": fc - d}}
    rec, vdot0 = build(tmp_path, paces, member=member)
    return rec, vdot0, E.ClassLists(fixed=("fixed_x",), adaptive=("adapt_y",))


def test_bootstrap_reproducible_from_its_seed(tmp_path):
    rec, vdot0, cls = _two_arm(tmp_path)
    r1 = E.bootstrap_member(rec, cls, require_filed_sizes=False)
    r2 = E.bootstrap_member(rec, cls, require_filed_sizes=False)
    assert r1.B == E.BOOTSTRAP_B == 2000
    assert np.array_equal(r1.seed_draws, r2.seed_draws)
    assert np.array_equal(r1.delta, r2.delta) and np.array_equal(r1.alpha, r2.alpha)
    # The stream is default_rng([9312, member index]); its first draw is step (1)'s five seed pairs.
    rng = np.random.default_rng([E.BOOTSTRAP_ROOT, E.member_index(MEMBER0)])
    assert np.array_equal(r1.seed_draws[0], rng.integers(0, 5, size=5))


def test_resampling_is_paired_across_arms(tmp_path):
    # Every runner's adaptive pace is its fixed pace minus d, at every seed pair, with a wide spread across
    # runners. Paired resampling gives Delta_b = d in every resample; unpaired resampling would not.
    rec, vdot0, cls = _two_arm(tmp_path, d=6.0)
    reps = E.bootstrap_member(rec, cls, B=500, require_filed_sizes=False)
    assert np.allclose(reps.delta, 6.0 * E.KM_PER_MILE, atol=1e-6)


def test_seed_pairs_are_resampled(tmp_path):
    # The seed pairs are resampled (step (1)). The per-runner gap is d_k at seed pair k, the same for
    # every runner, so Delta_b is the mean of d over the drawn seed pairs. Held as strata, it would be constant.
    n_s, n_c = 16, 18
    d = np.array([2.0, 3.0, 5.0, 8.0, 13.0])
    fs, fc = base_paces(n_s, 51), base_paces(n_c, 52)
    paces = {"fixed_x": {"study": fs, "confirmatory": fc},
             "adapt_y": {"study": fs - d[:, None], "confirmatory": fc - d[:, None]}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("adapt_y",))
    reps = E.bootstrap_member(rec, cls, B=400, require_filed_sizes=False)
    assert np.allclose(reps.delta, d[reps.seed_draws].mean(axis=1) * E.KM_PER_MILE, atol=1e-6)
    assert np.unique(np.round(reps.delta, 6)).size > 10
    assert any(len(set(row)) < 5 for row in reps.seed_draws.tolist())   # drawn with replacement


def test_reselection_changes_the_pair_on_a_resample_where_the_order_flips(tmp_path):
    n_s, n_c = 40, 30
    f = base_paces(n_s, 61)
    a1 = f - 3.0
    gap = np.where(np.arange(n_s) < 5, -10.0, 3.0)          # a2 faster on runners 0-4 only
    a2 = a1 + gap[None, :]
    fc = base_paces(n_c, 62)
    paces = {"fixed_x": {"study": f, "confirmatory": fc},
             "a1": {"study": a1, "confirmatory": fc - 1.0},
             "a2": {"study": a2, "confirmatory": fc - 2.0}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1", "a2"))
    pace = E.pace_table(rec.study)
    seeds = np.arange(5)
    full = E.arm_means(pace, E.counts(seeds, 5), E.counts(np.arange(n_s), n_s))
    assert E.select_pair(dict(zip(rec.study.arms, full)), cls) == ("fixed_x", "a1")
    flipped = E.arm_means(pace, E.counts(seeds, 5), E.counts(np.repeat(np.arange(5), 8), n_s))
    assert E.select_pair(dict(zip(rec.study.arms, flipped)), cls) == ("fixed_x", "a2")
    # Inside the bootstrap: both pairs occur, and each Delta_b is the re-selected pair's, on that resample.
    reps = E.bootstrap_member(rec, cls, require_filed_sizes=False, keep_draws=True)
    assert set(reps.adaptive_best) == {"a1", "a2"}
    cpace = E.pace_table(rec.confirmatory)
    idx = {a: i for i, a in enumerate(rec.confirmatory.arms)}
    for b in range(reps.B):
        m = E.arm_means(cpace, E.counts(reps.seed_draws[b], 5), E.counts(reps.confirmatory_draws[b], n_c))
        assert reps.delta[b] == pytest.approx(m[idx["fixed_x"]] - m[idx[reps.adaptive_best[b]]], abs=1e-9)


def test_interval_percentile_method():
    # numpy's linear method.
    vals = np.linspace(0.0, 1.0, 2001)
    assert E.percentile_interval(vals) == E.percentile_interval(vals, method="linear")
    lo, hi = E.percentile_interval(vals, method="linear")
    assert (lo, hi) == (np.percentile(vals, 2.5, method="linear"), np.percentile(vals, 97.5, method="linear"))


# ---------------------------------------------------------------------------
# Every quantity per member, never pooled
# ---------------------------------------------------------------------------

def test_no_pooling_across_members(tmp_path):
    both, only0 = tmp_path / "both", tmp_path / "only0"
    both.mkdir()
    only0.mkdir()
    rec0, vdot0, cls = _two_arm(only0, d=6.0, member=MEMBER0)
    _two_arm(both, d=6.0, member=MEMBER0)
    fs, fc = base_paces(20, 99), base_paces(25, 98)
    build(both, {"fixed_x": {"study": fs, "confirmatory": fc},
                 "adapt_y": {"study": fs + 9.0, "confirmatory": fc + 9.0}}, member=MEMBER1)
    rec0b = E.load_member(both, member=MEMBER0, arms=["adapt_y", "fixed_x"])
    e_only = E.estimate_member(rec0, cls, require_filed_sizes=False)
    e_both = E.estimate_member(rec0b, cls, require_filed_sizes=False)
    assert e_only.delta == e_both.delta and e_only.confirmatory_means == e_both.confirmatory_means
    rec1 = E.load_member(both, member=MEMBER1, arms=["adapt_y", "fixed_x"])
    e1 = E.estimate_member(rec1, cls, require_filed_sizes=False)
    assert e1.delta == pytest.approx(-9.0 * E.KM_PER_MILE, abs=1e-6) and e_both.delta == pytest.approx(6.0 * E.KM_PER_MILE, abs=1e-6)
    b0 = E.bootstrap_member(rec0b, cls, B=50, require_filed_sizes=False)
    b1 = E.bootstrap_member(rec1, cls, B=50, require_filed_sizes=False)
    assert (b0.member_index, b1.member_index) == (0, 1)
    assert not np.array_equal(b0.seed_draws, b1.seed_draws)
    with pytest.raises(E.RecordRefused):
        E.load_member(both, member="pooled", arms=["fixed_x"])


# ---------------------------------------------------------------------------
# The descriptive figures built here
# ---------------------------------------------------------------------------

def test_universal_gap_split_and_without_talaria(tmp_path):
    n_s, n_c = 12, 14
    f = base_paces(n_s, 71)
    fc = base_paces(n_c, 72)
    paces = {"type_blind": {"study": f + 4.0, "confirmatory": fc + 4.0},
             "f1": {"study": f, "confirmatory": fc},
             "TFN": {"study": f - 6.0, "confirmatory": fc - 6.0},
             "a1": {"study": f - 2.0, "confirmatory": fc - 2.0}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("f1", "type_blind"), adaptive=("TFN", "a1"), universal=("type_blind",),
                       talaria=("TFN",))
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    assert (est.fixed_best, est.adaptive_best, est.universal_best) == ("f1", "TFN", "type_blind")
    assert est.delta == pytest.approx(6.0 * E.KM_PER_MILE, abs=1e-6)
    assert est.universal_gap == pytest.approx(10.0 * E.KM_PER_MILE, abs=1e-6)            # P_U - P_A
    assert est.universal_split == pytest.approx(4.0 * E.KM_PER_MILE, abs=1e-6)           # P_U - P_F
    assert est.universal_gap == pytest.approx(est.universal_split + est.delta, abs=1e-9)
    assert est.without_talaria_adaptive_best == "a1"
    assert est.without_talaria_delta == pytest.approx(2.0 * E.KM_PER_MILE, abs=1e-6)
    reps = E.bootstrap_member(rec, cls, B=100, require_filed_sizes=False)
    assert np.allclose(reps.universal_gap, 10.0 * E.KM_PER_MILE, atol=1e-6)
    assert np.allclose(reps.without_talaria_delta, 2.0 * E.KM_PER_MILE, atol=1e-6)
    assert set(reps.without_talaria_adaptive_best) == {"a1"}


# ---------------------------------------------------------------------------
# The specified values, each tested
# ---------------------------------------------------------------------------

def test_item6_floored_counts_per_seed_pair_plus_their_sum_over_the_five(tmp_path):
    # The floored counts are per seed pair, plus their sum over the five. A runner floored at
    # two seed pairs counts twice in the sum; a count of runners floored under any seed pair is not built.
    perf = np.ones((5, 4))
    mins = np.ones((5, 4))
    perf[0, 0] = perf[1, 0] = perf[3, 2] = 0.0           # runner 0 floored at race day at seed pairs 0 and 1
    mins[0, 0] = mins[1, 0] = mins[3, 2] = mins[4, 1] = 0.0
    perf[2, 3] = 0.3                                      # 0 < performance < 0.5 at seed pair 2
    mins[2, 3] = 0.3
    write_member(tmp_path, MEMBER0, {"f1": {"study": perf, "confirmatory": perf}},
                 min_sod={"f1": {"study": mins, "confirmatory": mins}})
    rec = E.load_member(tmp_path, member=MEMBER0, arms=["f1"])
    c = E.floor_counts(rec.study)["f1"]
    assert c.floored_raceday == (1, 1, 0, 1, 0)
    assert c.floored_ever == (1, 1, 0, 1, 1)
    assert c.between_zero_and_floor == (0, 0, 1, 0, 0)
    assert c.total("floored_raceday") == 3                # the sum over the five, not 2 runners "ever"
    assert c.total("floored_ever") == 4
    assert c.total("between_zero_and_floor") == 1
    assert c.total("n_records") == 20


def test_item9_one_study_runner_draw_per_resample_applied_at_every_drawn_seed_pair(tmp_path):
    # Runners are drawn once per resample and applied at every drawn seed pair.
    # The stream is (1) five seed pairs, (2) n study runners, (4) n confirmatory runners, per resample,
    # from default_rng([9312, member index]); a per-seed-pair runner draw would consume a different stream.
    n_s, n_c, B = 9, 11, 40
    g = np.random.default_rng(81)
    fs = base_paces(n_s, 82) + g.normal(0.0, 6.0, size=(5, n_s))     # runner x seed-pair interaction
    fc = base_paces(n_c, 83) + g.normal(0.0, 6.0, size=(5, n_c))
    paces = {"fixed_x": {"study": fs, "confirmatory": fc},
             "a1": {"study": fs - 2.0 + g.normal(0.0, 4.0, size=(5, n_s)), "confirmatory": fc - 2.0},
             "a2": {"study": fs - 2.0 + g.normal(0.0, 4.0, size=(5, n_s)), "confirmatory": fc - 3.0}}
    rec, vdot0 = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1", "a2"))
    reps = E.bootstrap_member(rec, cls, B=B, require_filed_sizes=False, keep_draws=True)
    rng = np.random.default_rng([E.BOOTSTRAP_ROOT, E.member_index(MEMBER0)])
    space, cpace = E.pace_table(rec.study), E.pace_table(rec.confirmatory)
    for b in range(B):
        s = rng.integers(0, 5, size=5)
        r = rng.integers(0, n_s, size=n_s)
        c = rng.integers(0, n_c, size=n_c)
        assert np.array_equal(reps.seed_draws[b], s)
        assert np.array_equal(reps.study_draws[b], r)
        assert np.array_equal(reps.confirmatory_draws[b], c)
        # The one runner draw is applied at every drawn seed pair: the study mean is over the crossed cells.
        crossed = {a: float(np.mean(space[i][s][:, r])) for i, a in enumerate(rec.study.arms)}
        F, A = E.select_pair(crossed, cls)
        assert (reps.fixed_best[b], reps.adaptive_best[b]) == (F, A)
        cm = {a: float(np.mean(cpace[i][s][:, c])) for i, a in enumerate(rec.confirmatory.arms)}
        assert reps.delta[b] == pytest.approx(cm[F] - cm[A], abs=1e-9)


# ---------------------------------------------------------------------------
# The percentile method, tie order, VDOT0, substitutes, floor sensitivity, per-arm table and manifests
# ---------------------------------------------------------------------------

def test_item1_the_interval_is_numpys_default_linear_percentile():
    # The percentile method is numpy's default, method="linear" (Hyndman and Fan type 7), declared.
    assert E.PERCENTILE_METHOD == "linear"
    vals = np.random.default_rng(7).normal(size=2000)
    lo, hi = E.percentile_interval(vals)
    assert (lo, hi) == (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))   # numpy's default
    assert (lo, hi) == (float(np.percentile(vals, 2.5, method="linear")),
                        float(np.percentile(vals, 97.5, method="linear")))
    assert (lo, hi) != E.percentile_interval(vals, method="nearest")        # the method is not idle at B = 2,000


def test_item2_exact_ties_go_to_the_first_label_in_code_point_order():
    # Plain code-point order of the arm labels (Python's `sorted` on the label strings).
    assert E.select_lowest({"TFN": 1.0, "logreg": 1.0}, ["logreg", "TFN"]) == "TFN"          # "T" (0x54) < "l"
    assert E.select_lowest({"b": 1.0, "B": 1.0, "a": 1.0}, ["b", "a", "B"]) == "B"
    assert E.select_lowest({"xgb_fixed": 2.0, "xgb-fixed": 2.0}, ["xgb_fixed", "xgb-fixed"]) == "xgb-fixed"
    labels = ["two_tower", "TFN-noG", "logreg", "TFN", "xgb-fixed", "heuristic", "logreg-interaction"]
    assert E.select_lowest(dict.fromkeys(labels, 3.0), labels) == sorted(labels)[0] == "TFN"
    assert E.select_lowest({"TFN": 1.0, "logreg": 0.5}, ["TFN", "logreg"]) == "logreg"     # lowest first


def test_item3_vdot0_is_the_fifth_field_and_the_module_reads_only_its_files(tmp_path):
    # VDOT0 is a fifth field, `vdot0`, written per runner by the drivers from
    # `runner_vdot(profile)`, so the module reads only its files. The cross-check against the profiles is the
    # drivers' test (tests/test_race_day_file.py).
    import inspect
    assert E.RUNNER_FIELDS == ("runner_id", "raceday_performance", "floored_raceday",
                               "min_start_of_day_performance", "vdot0")
    for fn in (E.estimate_member, E.bootstrap_member, E.pace_table):
        assert "vdot0" not in inspect.signature(fn).parameters
    n_s, n_c = 6, 7
    vs = [33.0 + 2.5 * i for i in range(n_s)]
    vc = [30.0 + 3.0 * i for i in range(n_c)]
    paces = {"fixed_x": {"study": base_paces(n_s, 91), "confirmatory": base_paces(n_c, 92)},
             "adapt_y": {"study": base_paces(n_s, 93), "confirmatory": base_paces(n_c, 94)}}
    rec, _ = build(tmp_path, paces, vdot_study=vs, vdot_conf=vc)
    assert rec.study.vdot0.tolist() == vs and rec.confirmatory.vdot0.tolist() == vc
    pt = E.pace_table(rec.study)
    for a in range(2):
        for k in range(5):
            for i in range(n_s):
                assert pt[a, k, i] == E.race_day_pace(float(rec.study.performance[a, k, i]), vs[i])
    # A runner's vdot0 is one value in every file of the member, or the records are refused.
    import dataclasses
    path = tmp_path / E.runner_file_name("adapt_y", MEMBER0, "study", (2042, 44))
    rf = E.read_runner_file(path, member=MEMBER0, cohort="study")
    rows = list(rf.rows)
    rows[2] = dataclasses.replace(rows[2], vdot0=rows[2].vdot0 + 0.5)
    E.write_runner_file(tmp_path, dataclasses.replace(rf, rows=tuple(rows)))   # valid alone, with its manifest
    with pytest.raises(E.RecordRefused):
        E.load_member(tmp_path, member=MEMBER0, arms=["adapt_y", "fixed_x"])
    for bad in (0.0, -1.0, float("nan")):
        rf = E.RunnerFile(arm="f1", member=MEMBER0, cohort="study", seed_pair=(42, 42),
                          rows=(E.RunnerRow("r00048", 0.9, False, 0.9, bad),))
        with pytest.raises(E.RecordRefused):
            E.write_runner_file(tmp_path / "bad", rf)


def _substitution_record(tmp_path, n_s=30, n_c=20):
    f = base_paces(n_s, 101)
    fc = base_paces(n_c, 102)
    flip = np.where(np.arange(n_s) < 4, -14.0, 3.0)        # TFN-noG beats a1 on runners 0-3 only
    paces = {"type_blind": {"study": f - 6.0, "confirmatory": fc - 6.0},
             "f1": {"study": f, "confirmatory": fc},
             "type_blind-ll": {"study": f - 1.0, "confirmatory": fc - 1.0},
             "TFN": {"study": f - 10.0, "confirmatory": fc - 10.0},
             "a1": {"study": f - 8.0, "confirmatory": fc - 8.0},
             "TFN-noG": {"study": f - 8.0 + flip[None, :], "confirmatory": fc - 7.0}}
    rec, _ = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("type_blind", "f1"), adaptive=("TFN", "a1"),
                       excluded=("type_blind-ll", "TFN-noG"),
                       substitutes=(("type_blind", "type_blind-ll"), ("TFN", "TFN-noG")))
    return rec, cls


def test_item4_the_substitute_replaces_its_arm_inside_its_class(tmp_path):
    # The like-for-like `type_blind` figure and the TFN-noG figure: the substitute
    # replaces its arm inside its class, and selection is re-run in each resample, by the same machinery as the
    # headline. The class lists, the substitutes included, are data.
    rec, cls = _substitution_record(tmp_path)
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    assert (est.fixed_best, est.adaptive_best) == ("type_blind", "TFN")          # the headline is unchanged
    assert est.delta == pytest.approx(4.0 * E.KM_PER_MILE, abs=1e-6)
    ll, nog = est.substitutions["type_blind-ll"], est.substitutions["TFN-noG"]
    assert (ll.original, ll.fixed_best, ll.adaptive_best) == ("type_blind", "type_blind-ll", "TFN")
    assert ll.delta == pytest.approx(9.0 * E.KM_PER_MILE, abs=1e-6) and ll.original_selected
    assert ll.alpha == pytest.approx(est.confirmatory_means["type_blind-ll"] / est.confirmatory_means["TFN"])
    # TFN-noG takes TFN's place; a1, not the substitute, is then the adaptive best on the study cohort.
    assert (nog.original, nog.fixed_best, nog.adaptive_best) == ("TFN", "type_blind", "a1")
    assert nog.delta == pytest.approx(2.0 * E.KM_PER_MILE, abs=1e-6) and nog.original_selected
    # Re-selected in every resample, on that resample, by the headline's machinery.
    reps = E.bootstrap_member(rec, cls, B=300, require_filed_sizes=False, keep_draws=True)
    space, cpace = E.pace_table(rec.study), E.pace_table(rec.confirmatory)
    sub_cls = cls.with_substitute("TFN", "TFN-noG")
    assert sub_cls.adaptive == ("TFN-noG", "a1") and "TFN-noG" not in sub_cls.excluded
    picked = set()
    for b in range(reps.B):
        s, r, c = reps.seed_draws[b], reps.study_draws[b], reps.confirmatory_draws[b]
        sm = dict(zip(rec.study.arms, E.arm_means(space, E.counts(s, 5), E.counts(r, 30))))
        cm = dict(zip(rec.study.arms, E.arm_means(cpace, E.counts(s, 5), E.counts(c, 20))))
        F2, A2 = E.select_pair(sm, sub_cls)
        rb = reps.substitutions["TFN-noG"]
        assert (rb.fixed_best[b], rb.adaptive_best[b]) == (F2, A2)
        assert rb.delta[b] == pytest.approx(cm[F2] - cm[A2], abs=1e-9)
        assert rb.alpha[b] == pytest.approx(cm[F2] / cm[A2], rel=1e-12)
        assert rb.original_selected[b] == (reps.adaptive_best[b] == "TFN")
        picked.add(A2)
    assert picked == {"a1", "TFN-noG"}                                       # the order flips on some resamples
    assert np.allclose(reps.substitutions["type_blind-ll"].delta, 9.0 * E.KM_PER_MILE, atol=1e-6)
    with pytest.raises(E.RecordRefused):        # a substitute for an arm in neither class
        E.ClassLists(fixed=("f1",), adaptive=("a1",), substitutes=(("TFN", "TFN-noG"),))


def test_item5_floor_sensitivity_reruns_selection_and_the_interval_at_each_floor(tmp_path):
    # The floor sensitivity at 0.25 and 0.75: selection and the interval are re-run in full at
    # each floor.
    n_s, n_c = 20, 20
    perf = {"fixed_x": {"study": np.full((5, n_s), 0.9), "confirmatory": np.full((5, n_c), 0.9)},
            "a1": {"study": np.full((5, n_s), 1.15), "confirmatory": np.full((5, n_c), 1.15)},
            "a2": {"study": np.full((5, n_s), 1.0), "confirmatory": np.full((5, n_c), 1.0)}}
    perf["a1"]["study"][:, :2] = 0.0               # two floored runners in a1, on the study cohort
    perf["a1"]["confirmatory"][:, :2] = 0.0
    write_member(tmp_path, MEMBER0, perf)
    rec = E.load_member(tmp_path, member=MEMBER0, arms=["a1", "a2", "fixed_x"])
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1", "a2"))
    out = E.floor_sensitivity(rec, cls, B=60, require_filed_sizes=False)
    assert tuple(out) == E.FLOOR_SENSITIVITY == (0.25, 0.75)
    for floor, fs in out.items():
        est = E.estimate_member(rec, cls, floor=floor, require_filed_sizes=False)
        reps = E.bootstrap_member(rec, cls, B=60, floor=floor, require_filed_sizes=False)
        assert fs.floor == floor and fs.estimate == est
        assert np.array_equal(fs.replicates.delta, reps.delta)
        assert list(fs.replicates.adaptive_best) == list(reps.adaptive_best)
        assert fs.delta_interval == E.percentile_interval(reps.delta)
        assert fs.alpha_interval == E.percentile_interval(reps.alpha)
    # At 0.25 the floored runners cost a1 its place; at 0.75 they do not: selection was re-run.
    assert out[0.25].estimate.adaptive_best == "a2" and out[0.75].estimate.adaptive_best == "a1"
    assert E.estimate_member(rec, cls, require_filed_sizes=False).adaptive_best == "a1"


def test_item7_the_per_arm_table(tmp_path):
    # Each arm's P-bar on the study and confirmatory cohorts, each with its interval from the same
    # resamples, plus its floored counts; all descriptive.
    n_s, n_c = 15, 12
    paces = {"fixed_x": {"study": base_paces(n_s, 111), "confirmatory": base_paces(n_c, 112)},
             "a1": {"study": base_paces(n_s, 113), "confirmatory": base_paces(n_c, 114)},
             "a2": {"study": base_paces(n_s, 115), "confirmatory": base_paces(n_c, 116)}}
    rec, _ = build(tmp_path, paces)
    cls = E.ClassLists(fixed=("fixed_x",), adaptive=("a1", "a2"))
    est = E.estimate_member(rec, cls, require_filed_sizes=False)
    reps = E.bootstrap_member(rec, cls, B=120, require_filed_sizes=False, keep_draws=True)
    table = E.per_arm_table(est, reps)
    assert list(table) == list(rec.study.arms)
    space, cpace = E.pace_table(rec.study), E.pace_table(rec.confirmatory)
    for i, arm in enumerate(rec.study.arms):
        row = table[arm]
        assert row.study_mean == est.study_means[arm] and row.confirmatory_mean == est.confirmatory_means[arm]
        sm = [E.arm_means(space, E.counts(reps.seed_draws[b], 5), E.counts(reps.study_draws[b], n_s))[i]
              for b in range(reps.B)]
        cm = [E.arm_means(cpace, E.counts(reps.seed_draws[b], 5), E.counts(reps.confirmatory_draws[b], n_c))[i]
              for b in range(reps.B)]
        assert np.allclose(reps.study_means[:, i], sm, atol=1e-9)
        assert row.study_interval == E.percentile_interval(reps.study_means[:, i])
        assert row.confirmatory_interval == E.percentile_interval(reps.confirmatory_means[:, i])
        assert np.allclose(reps.confirmatory_means[:, i], cm, atol=1e-9)
        assert row.floor_counts_study == est.floor_counts["study"][arm]
        assert row.floor_counts_confirmatory == est.floor_counts["confirmatory"][arm]
    other = E.bootstrap_member(rec, cls, B=120, floor=0.75, require_filed_sizes=False)
    with pytest.raises(E.RecordRefused):        # an estimate and resamples at different floors
        E.per_arm_table(est, other)


def test_item8_the_file_name_and_its_manifest(tmp_path):
    # JSON and the naming `<arm>__<member>__<cohort>__t<t>_r<r>.json`; the manifest
    # follows the pattern of the training-log manifests (what they carry and what they refuse).
    import json
    rf = _one_file(perfs=(0.9, 1.1, 0.0))
    prov = {"profiles_sha256": "p" * 64, "generator_sha256": "g" * 64, "generator_sources": {"src/x.py": "h" * 64},
            "python": "3.11.9", "numpy": "2.4.4"}
    path = E.write_runner_file(tmp_path, rf, provenance=prov)
    assert path.name == "f1__C300-turnover__study__t42_r42.json"
    mpath = E.manifest_path(path)
    assert mpath.name == "f1__C300-turnover__study__t42_r42.manifest"
    m = json.loads(mpath.read_bytes())
    assert {k: m[k] for k in ("arm", "member", "member_index", "world", "central_optimum_au_per_day", "cohort",
                              "training_seed", "replicate_seed")} == \
        {"arm": "f1", "member": MEMBER0, "member_index": 0, "world": "turnover", "central_optimum_au_per_day": 300.0,
         "cohort": "study", "training_seed": 42, "replicate_seed": 42}
    assert m["runner_ids"] == ["r00048", "r00049", "r00050"] and m["runners"] == 3
    assert m["file_sha256"] == __import__("hashlib").sha256(path.read_bytes()).hexdigest()
    assert all(m[k] == v for k, v in prov.items())
    assert E.read_runner_file(path, member=MEMBER0, cohort="study") == rf
    assert E.member_of("monotone", 350.0) == "C350-monotone" and E.member_of("turnover", 325.0) is None
    # Refused: no manifest; another member's, cohort's or seed pair's manifest; a file its manifest does not hash.
    saved = mpath.read_bytes()
    mpath.unlink()
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(path, member=MEMBER0, cohort="study")
    for other in (_one_file(member=MEMBER1, perfs=(0.9, 1.1, 0.0)),
                  _one_file(cohort="confirmatory", perfs=(0.9, 1.1, 0.0)),
                  _one_file(pair=(1042, 43), perfs=(0.9, 1.1, 0.0))):
        sub = tmp_path / f"other_{other.member}_{other.cohort}_{other.seed_pair[0]}"
        sub.mkdir()
        mpath.write_bytes(E.manifest_path(E.write_runner_file(sub, other, provenance=prov)).read_bytes())
        with pytest.raises(E.RecordRefused):
            E.read_runner_file(path, member=MEMBER0, cohort="study")
    mpath.write_bytes(saved)
    E.read_runner_file(path, member=MEMBER0, cohort="study")
    doc = json.loads(path.read_bytes())
    doc["runners"][0][1] = 0.95
    path.write_bytes(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
    with pytest.raises(E.RecordRefused):
        E.read_runner_file(path, member=MEMBER0, cohort="study")
    with pytest.raises(E.RecordRefused):        # provenance cannot overwrite a key field
        E.write_runner_file(tmp_path / "x", rf, provenance={"member": MEMBER1})
