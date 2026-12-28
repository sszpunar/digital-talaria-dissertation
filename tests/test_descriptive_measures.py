"""
Three descriptive outputs of the study run, tests first.

(A) Breakdown incidence per arm, on stand-in race-day files.
(B) Safety-gate firings by rule, on stand-in race-day and panel files.
(C) The uncertainty file: its rows from a log and `uq_log`, written, read and refused.
(D) The uncertainty analysis (statistics (i) to (iii)) on stand-in data, in both views.
(E) The uncertainty record in TFN's select_plan: write-only. With the record on and off, every pick and every RNG state is
    identical, on a short run of select_plan and on a TFN driver's 20-week run (whose race-day, panel and log files
    are byte-identical too); the record holds the result of the one predict call that scored the pick; a routed week
    is recorded as None; no record where the wrapper does not act.

Nothing here reads a study output or computes a between-arm figure on the study's runs: every file is constructed, and
the TFN runs use two declared test-cohort runners, a stand-in scorer trained one epoch on random targets, and a stubbed
runner context.
"""

import dataclasses
import json
import os
import random
import types
import zlib

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest
from scipy import stats

from src.evaluation import descriptive_measures as DM
from src.evaluation import estimand as E
from src.evaluation import panels as P

MEMBER_D1 = "C350-monotone"
ARMS_D1 = ("TFN", "xgb")


# ---------------------------------------------------------------------------
# (A) Breakdown incidence per arm
# ---------------------------------------------------------------------------

def _write_race_member(directory, member, seed=11):
    rng = np.random.default_rng(seed)
    truth = {}
    for cohort, n in (("study", 5), ("confirmatory", 4)):
        ids = tuple(f"r{cohort[0]}{i:03d}" for i in range(n))
        A, S = len(ARMS_D1), len(E.SEED_PAIRS)
        perf = np.round(rng.uniform(0.3, 1.3, (A, S, n)), 3)
        mins = np.where(rng.random((A, S, n)) < 0.3, 0.0, np.round(rng.uniform(1e-9, 0.2, (A, S, n)), 9))
        mins[0, 0, 0] = 1e-9                                       # a near miss: not floored
        mins[1, 2, 1] = 0.0                                        # floored
        vdot0 = np.round(rng.uniform(35.0, 60.0, n), 3)
        for a, arm in enumerate(ARMS_D1):
            for s, pair in enumerate(E.SEED_PAIRS):
                rows = tuple(E.RunnerRow(runner_id=rid, raceday_performance=float(perf[a, s, r]),
                                         floored_raceday=False, min_start_of_day_performance=float(mins[a, s, r]),
                                         vdot0=float(vdot0[r])) for r, rid in enumerate(ids))
                E.write_runner_file(directory, E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                            rows=rows))
        truth[cohort] = mins
    return truth


def test_breakdown_incidence_is_floored_ever_per_arm_and_seed_pair(tmp_path):
    truth = _write_race_member(tmp_path, MEMBER_D1)
    out = DM.member_breakdown_incidence(tmp_path, member=MEMBER_D1, arms=ARMS_D1)
    assert set(out) == set(E.COHORTS)
    for cohort, mins in truth.items():
        for a, arm in enumerate(ARMS_D1):
            want = tuple(int(sum(1 for r in range(mins.shape[2]) if mins[a, s, r] == 0.0))
                         for s in range(len(E.SEED_PAIRS)))
            got = out[cohort][arm]
            assert got.floored_ever == want
            assert got.n_records == (mins.shape[2],) * len(E.SEED_PAIRS)
            assert got.total == sum(want)
            assert got.share == sum(want) / (mins.shape[2] * len(E.SEED_PAIRS))


def test_is_estimand_floor_counts_floored_ever(tmp_path):
    _write_race_member(tmp_path, MEMBER_D1)
    records = E.load_member(tmp_path, member=MEMBER_D1, arms=ARMS_D1)
    fc = E.floor_counts(records.study)
    out = DM.breakdown_incidence(records.study)
    assert {a: v.floored_ever for a, v in out.items()} == {a: v.floored_ever for a, v in fc.items()}


# ---------------------------------------------------------------------------
# (B) Safety-gate firings by rule
# ---------------------------------------------------------------------------

def test_gate_firings_count_each_rule_per_arm_and_seed_pair(tmp_path):
    from tests.test_panels import ARMS, _write_member
    member = "C300-turnover"
    truth = _write_member(tmp_path, member)
    out = DM.member_gate_firings(tmp_path, member=member, arms=ARMS)
    arms = tuple(sorted(ARMS))
    for cohort, t in truth.items():
        for arm in arms:
            a = ARMS.index(arm)
            got = out[cohort][arm]
            n_weeks = t["gate"].shape[2] * t["gate"].shape[3]
            assert got.weeks == (n_weeks,) * len(E.SEED_PAIRS)
            if arm not in P.P6_ARMS:
                assert got.recorded is False and got.by_rule is None and got.routed is None
                with pytest.raises(E.RecordRefused, match="not recorded, not 0"):
                    got.total("ADHERENCE_CRASH")
                continue
            rules = sorted({r for r in t["gate"][a].ravel() if r is not None})
            assert got.recorded is True and sorted(got.by_rule) == rules
            for rule in rules:
                want = tuple(int((t["gate"][a, s] == rule).sum()) for s in range(len(E.SEED_PAIRS)))
                assert got.by_rule[rule] == want
                assert got.total(rule) == sum(want)
            assert got.routed == tuple(int(sum(1 for r in t["gate"][a, s].ravel() if r is not None))
                                       for s in range(len(E.SEED_PAIRS)))


# ---------------------------------------------------------------------------
# (C) The uncertainty file
# ---------------------------------------------------------------------------

def _entry(rid, w, d, proposed, status="full", score=0.5):
    return types.SimpleNamespace(runner_id=rid, week_number=w, day_number=d, proposed_activity_type=proposed,
                                 prescribed_activity_type=proposed, adherence_status=status, adherence_score=score)


def _logs(rid, picks, rng):
    """140 entries; on each week's days 1 to 5 the proposed activity is the pick's, else another; days 6 and 7 rest
    and strength. Scores and statuses drawn."""
    out = []
    for w in range(1, P.WEEKS + 1):
        pick = picks.get(w)
        for d in range(1, P.DAYS + 1):
            if d == 7:
                act = "rest"
            elif d == 6:
                act = "strength"
            else:
                act = pick.activity if (pick is not None and d <= 3) else "easy_run"
            status = "skipped" if rng.random() < 0.2 else "full"
            out.append(_entry(rid, w, d, act, status, float(np.round(rng.uniform(0.0, 1.0), 4))))
    rng.shuffle(out)                                               # the row builder sorts
    return out


def _pick(m, s, act="tempo_run", rpe=6):
    from src.models.tfn.tfn_recommender import PickUncertainty
    return PickUncertainty(mean_score=m, std_score=s, activity=act, rpe=rpe)


def test_uncertainty_weeks_from_a_log_and_the_record():
    rng = np.random.default_rng(5)
    picks = {w: _pick(0.6, 0.05, "tempo_run" if w % 2 else "interval_run") for w in range(1, P.WEEKS + 1)}
    picks[4] = None                                                # a routed week
    logs = _logs("r00001", {w: p for w, p in picks.items() if p is not None}, rng)
    weeks = DM.uncertainty_weeks(logs, runner_id="r00001", uq_log={("r00001", w): p for w, p in picks.items()})
    by = {}
    for e in logs:
        by.setdefault(e.week_number, []).append(e)
    for w, wk in enumerate(weeks, start=1):
        if picks[w] is None:
            assert wk == DM.UncertaintyWeek(False, None, None, None, None, None, 0, None, 0)
            continue
        sessions = sorted((e for e in by[w] if e.proposed_activity_type == picks[w].activity),
                          key=lambda e: e.day_number)                # summed in day order, as the builder sums
        seen = [e for e in sessions if e.adherence_status not in ("skipped", "disrupted")]
        assert (wk.pick_activity, wk.pick_rpe, wk.mean_score, wk.std_score) == (picks[w].activity, 6, 0.6, 0.05)
        assert wk.pick_sessions == len(sessions) == 3
        assert wk.realized_adherence == sum(e.adherence_score for e in sessions) / len(sessions)
        assert wk.pick_sessions_observed == len(seen)
        assert wk.realized_adherence_observed == (None if not seen else
                                                  sum(e.adherence_score for e in seen) / len(seen))


def test_uncertainty_weeks_match_the_proposal_not_the_corrected_plan():
    """The pick's sessions are those whose proposed activity is the pick's: a session the constraint corrected to
    another activity is still the pick's, and one corrected to the pick's activity is not."""
    rng = np.random.default_rng(1)
    picks = {w: _pick(0.5, 0.1) for w in range(1, P.WEEKS + 1)}
    logs = _logs("r00002", picks, rng)
    first = sorted((e for e in logs if e.week_number == 1), key=lambda e: e.day_number)
    first[0].prescribed_activity_type = "easy_run"                 # corrected away from the pick
    first[3].prescribed_activity_type = "tempo_run"                # corrected onto the pick's activity
    weeks = DM.uncertainty_weeks(logs, runner_id="r00002", uq_log={("r00002", w): p for w, p in picks.items()})
    assert weeks[0].pick_sessions == 3
    assert weeks[0].realized_adherence == sum(e.adherence_score for e in first[:3]) / 3


def test_uncertainty_weeks_refusals():
    rng = np.random.default_rng(2)
    picks = {w: _pick(0.5, 0.1) for w in range(1, P.WEEKS + 1)}
    logs = _logs("r00003", picks, rng)
    uq = {("r00003", w): p for w, p in picks.items()}
    with pytest.raises(E.RecordRefused, match="no entry for this week"):
        DM.uncertainty_weeks(logs, runner_id="r00003", uq_log={k: v for k, v in uq.items() if k[1] != 7})
    with pytest.raises(E.RecordRefused, match="not one per day"):
        DM.uncertainty_weeks(logs[1:], runner_id="r00003", uq_log=uq)
    with pytest.raises(E.RecordRefused, match="another runner"):
        DM.uncertainty_weeks(logs, runner_id="r00004", uq_log=uq)
    logs[0].proposed_activity_type = None
    with pytest.raises(E.RecordRefused, match="no proposed_"):
        DM.uncertainty_weeks(logs, runner_id="r00003", uq_log=uq)


def _stand_in_file(arm="TFN", member="C300-turnover", cohort="study", pair=(42, 42), n=4, seed=9):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        weeks = []
        for w in range(1, P.WEEKS + 1):
            if rng.random() < 0.1:
                weeks.append(DM.UncertaintyWeek(False, None, None, None, None, None, 0, None, 0))
                continue
            m = float(np.round(rng.uniform(0.3, 0.9), 6))
            s = float(np.round(rng.uniform(0.0, 0.2), 6))
            k = int(rng.integers(0, 4))
            ko = int(rng.integers(0, k + 1))
            a = None if k == 0 else float(np.round(rng.uniform(0.0, 1.0), 6))
            ao = None if ko == 0 else float(np.round(rng.uniform(0.0, 1.0), 6))
            weeks.append(DM.UncertaintyWeek(True, "tempo_run", 6, m, s, a, k, ao, ko))
        rows.append(DM.UncertaintyRow(runner_id=f"r{i:05d}", weeks=tuple(weeks)))
    return DM.UncertaintyFile(arm=arm, member=member, cohort=cohort, seed_pair=pair, rows=tuple(rows))


def test_uncertainty_file_round_trip_and_name(tmp_path):
    uf = _stand_in_file()
    path = DM.write_uncertainty_file(tmp_path, uf, provenance={"generator_sha256": "x"})
    assert path.name == P.panel_file_name("TFN", "C300-turnover", "study", (42, 42))[:-len(".panels.json")] + \
        ".uncertainty.json"
    back = DM.read_uncertainty_file(path, member="C300-turnover", cohort="study", arm="TFN", seed_pair=(42, 42))
    assert back == uf
    manifest = json.loads(E.manifest_path(path).read_text(encoding="utf-8"))
    assert manifest["generator_sha256"] == "x" and manifest["file_schema"] == DM.UNCERTAINTY_SCHEMA_NAME


def test_uncertainty_file_refusals(tmp_path):
    uf = _stand_in_file()
    path = DM.write_uncertainty_file(tmp_path, uf)
    with pytest.raises(E.RecordRefused, match="member"):
        DM.read_uncertainty_file(path, member="C350-turnover", cohort="study")
    with pytest.raises(E.RecordRefused, match="cohort"):
        DM.read_uncertainty_file(path, member="C300-turnover", cohort="confirmatory")
    with pytest.raises(E.RecordRefused, match="arm"):
        DM.read_uncertainty_file(path, member="C300-turnover", cohort="study", arm="TFN-noG")
    mpath = E.manifest_path(path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["file_sha256"] = "0" * 64
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(E.RecordRefused, match="file_sha256"):
        DM.read_uncertainty_file(path, member="C300-turnover", cohort="study")
    with pytest.raises(E.RecordRefused, match="manifest's key fields"):
        DM.write_uncertainty_file(tmp_path, uf, provenance={"arm": "x"})
    bad = dataclasses.replace(uf, rows=(dataclasses.replace(uf.rows[0], weeks=uf.rows[0].weeks[:19]),))
    with pytest.raises(E.RecordRefused, match="not 20"):
        DM.write_uncertainty_file(tmp_path, bad)
    wk = DM.UncertaintyWeek(True, "tempo_run", 6, 0.5, 0.1, None, 2, None, 0)   # sessions but no realized value
    bad = dataclasses.replace(uf, rows=(dataclasses.replace(uf.rows[0], weeks=(wk,) * 20),))
    with pytest.raises(E.RecordRefused, match="realised_adherence"):
        DM.write_uncertainty_file(tmp_path, bad)
    wk = DM.UncertaintyWeek(False, None, None, 0.5, None, None, 0, None, 0)     # unscored with a mean
    bad = dataclasses.replace(uf, rows=(dataclasses.replace(uf.rows[0], weeks=(wk,) * 20),))
    with pytest.raises(E.RecordRefused, match="mean_score"):
        DM.write_uncertainty_file(tmp_path, bad)


# ---------------------------------------------------------------------------
# (D) The analysis
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("view", DM.VIEWS)
def test_calibration_statistics_by_loops(view):
    uf = _stand_in_file(n=6, seed=21)
    fig = DM.uncertainty_calibration(uf, view)
    field = "realized_adherence" if view == "all" else "realized_adherence_observed"
    m, s, a = [], [], []
    unscored = unmatched = 0
    for row in sorted(uf.rows, key=lambda r: r.runner_id):
        for wk in row.weeks:
            if not wk.scored:
                unscored += 1
            elif getattr(wk, field) is None:
                unmatched += 1
            else:
                m.append(wk.mean_score)
                s.append(wk.std_score)
                a.append(getattr(wk, field))
    err = [abs(x - y) for x, y in zip(a, m)]
    assert (fig.n_weeks, fig.n_unscored, fig.n_unmatched, fig.n_paired) == (120, unscored, unmatched, len(m))
    assert fig.n_unscored > 0 and fig.n_unmatched > 0 and fig.n_paired > 10
    assert fig.spearman == pytest.approx(stats.spearmanr(s, err).statistic, abs=1e-12)
    assert fig.coverage == sum(1 for e, x in zip(err, s) if e <= 1.96 * x) / len(err)
    assert sum(b.n for b in fig.bins) == len(m) and len(fig.bins) == DM.N_BINS
    order = sorted(range(len(s)), key=lambda i: s[i])               # stable, as argsort(kind="stable")
    sizes = [len(g) for g in np.array_split(np.arange(len(s)), DM.N_BINS)]
    start = 0
    for b, k in zip(fig.bins, sizes):
        idx = order[start:start + k]
        start += k
        assert b.n == k
        assert (b.s_lo, b.s_hi) == (min(s[i] for i in idx), max(s[i] for i in idx))
        assert b.mean_s == pytest.approx(np.mean([s[i] for i in idx]), abs=1e-15)
        assert b.mean_abs_error == pytest.approx(np.mean([err[i] for i in idx]), abs=1e-15)


def test_coverage_counts_the_interval_edge_as_inside():
    wk = lambda m, s, a: DM.UncertaintyWeek(True, "tempo_run", 6, m, s, a, 1, a, 1)   # noqa: E731
    edge = 1.96 * 0.25                                             # |a - m| exactly Z_95 x s
    weeks = (wk(0.0, 0.25, edge),) + (wk(0.5, 0.0, 0.5),) * 19      # and s = 0 with a = m
    uf = DM.UncertaintyFile(arm="TFN", member="C300-turnover", cohort="study", seed_pair=(42, 42),
                            rows=(DM.UncertaintyRow("r00001", weeks),))
    fig = DM.uncertainty_calibration(uf)
    assert abs(edge - 0.0) == DM.Z_95 * 0.25
    assert fig.coverage == 1.0
    nudged = (wk(0.0, 0.25, float(np.nextafter(edge, 1.0))),) + weeks[1:]
    assert DM.uncertainty_calibration(dataclasses.replace(uf, rows=(DM.UncertaintyRow("r00001", nudged),))
                                      ).coverage == 19 / 20


def test_spearman_none_when_undefined():
    assert DM.spearman([0.1, 0.2], [0.3, 0.1]) is None
    assert DM.spearman([0.1, 0.1, 0.1], [0.3, 0.1, 0.2]) is None
    assert DM.spearman([0.1, 0.2, 0.3], [0.3, 0.3, 0.3]) is None
    assert DM.spearman([0.1, 0.2, 0.3], [0.1, 0.3, 0.2]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        DM.uncertainty_calibration(_stand_in_file(), "both")


def test_member_calibration_reads_every_file_in_both_views(tmp_path):
    for cohort in E.COHORTS:
        for k, pair in enumerate(E.SEED_PAIRS):
            DM.write_uncertainty_file(tmp_path, _stand_in_file(cohort=cohort, pair=pair, seed=k + 3))
    out = DM.member_uncertainty_calibration(tmp_path, member="C300-turnover", arms=["TFN"])
    assert sorted(out) == sorted((c, "TFN", p, v) for c in E.COHORTS for p in E.SEED_PAIRS for v in DM.VIEWS)
    with pytest.raises(E.RecordRefused, match="missing"):
        DM.member_uncertainty_calibration(tmp_path, member="C300-turnover", arms=["TFN", "TFN-noG"])


# ---------------------------------------------------------------------------
# (E) The record in select_plan: write-only
# ---------------------------------------------------------------------------

def _rng_states(rec):
    return (json.dumps(rec.uq_wrapper._rng.bit_generator.state, sort_keys=True, default=str),
            tuple(np.asarray(x).tobytes() if isinstance(x, np.ndarray) else x for x in np.random.get_state()),
            random.getstate())


@pytest.fixture(scope="module")
def stand_in_scorer(test_cohort):
    """A CrossAttentionScorer trained one epoch on random targets, on the catalog's own plan features (so the
    candidates' scores differ), and random contexts. A stand-in: no study output is read."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.models.tfn import cross_attention_scorer as cas
    from tests import leak_harness as LH
    feats = [cas._plan_features(c) for p in test_cohort[:4] for w in range(1, P.WEEKS + 1)
             for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
             if c["prescribed_activity_type"] != "rest"]
    rng = np.random.default_rng(17)
    n = 400
    Pf = np.array([feats[i] for i in rng.integers(0, len(feats), n)], dtype=np.float32)
    R = rng.normal(size=(n, cas.RUNNER_CONTEXT_DIM)).astype(np.float32)
    y = rng.uniform(size=n).astype(np.float32)
    g = np.repeat([f"r{i:02d}" for i in range(40)], n // 40)
    with LH.quiet():
        s = cas.CrossAttentionScorer(random_seed=0)
    with LH.patched(cas, "MAX_EPOCHS", 1), LH.quiet():
        s.train(R, Pf, y, groups=g)
    return s


def _context(profile, log_history, read_day):
    from src.models.tfn import cross_attention_scorer as cas
    seed = zlib.crc32(f"{profile.runner_id}|{read_day}|{len(log_history)}".encode())
    return np.random.default_rng(seed).normal(size=cas.RUNNER_CONTEXT_DIM).astype(np.float32)


def _recommender(scorer, config, *, gate=None, uq_seed=42):
    """A trained TFNRecommender as select_plan reads it: the stand-in scorer, the real MC-dropout wrapper, the runner
    context stubbed, and the study's gate (or a given one, or none)."""
    from src.models.tfn import cross_attention_scorer as cas
    from src.models.tfn import tfn_recommender as tr
    from src.models.tfn.uncertainty import MCDropoutWrapper
    rec = object.__new__(tr.TFNRecommender)
    engine, detector = gate if gate is not None else tr.build_safety_gate(False)
    banister = types.SimpleNamespace(compute_state=lambda *a, **k: types.SimpleNamespace(readiness=0.3))
    rec.__dict__.update(_trained=True, config=config, load_ratio_rules_act=False, banister_encoder=banister,
                        anomaly_detector=detector if config.use_safety else None,
                        contraindication_engine=engine if config.use_safety else None, scorer=scorer,
                        uq_wrapper=(MCDropoutWrapper(scorer, n_passes=50, random_seed=uq_seed,
                                                     dropout_rate=cas.DROPOUT_RATE)
                                    if config.use_uncertainty else None))
    rec._build_runner_context = _context
    return rec


def _short_run(rec, profiles, weeks=6):
    """select_plan on each runner's catalog pool (rest withheld, as the harness withholds it) for `weeks` weeks;
    the picks as returned, copied at return."""
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    picks = []
    for w in range(1, weeks + 1):
        for p in profiles:
            pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                    if c["prescribed_activity_type"] != "rest"]
            out = rec.select_plan(profile=p, candidates=pool, log_history=[], prev_adherence=1.0, wearable=None)
            picks.append((p.runner_id, w, pool.index(out), dict(out)))
    return picks


@pytest.fixture
def tfn_no_safety():
    from src.models.tfn.tfn_recommender import TFNConfig
    return TFNConfig.tfn_no_safety()


def test_e_record_on_and_off_select_and_draw_identically(stand_in_scorer, test_cohort, tfn_no_safety, monkeypatch):
    from src.models.tfn import tfn_recommender as tr
    profiles = list(test_cohort[:3])
    np.random.seed(123)
    random.seed(123)
    on = _recommender(stand_in_scorer, tfn_no_safety)
    picks_on = _short_run(on, profiles)
    states_on = _rng_states(on)
    np.random.seed(123)
    random.seed(123)
    with monkeypatch.context() as mp:
        mp.setattr(tr, "record_uncertainty", lambda *a, **k: None)
        off = _recommender(stand_in_scorer, tfn_no_safety)
        picks_off = _short_run(off, profiles)
        states_off = _rng_states(off)
    assert picks_on == picks_off
    assert states_on == states_off
    assert "uq_log" in vars(on) and "uq_log" not in vars(off)
    assert len({k for _, _, k, _ in picks_on}) > 1                # the picks differ across runner-weeks
    assert sorted(on.uq_log) == sorted((p.runner_id, w) for p in profiles for w in range(1, 7))


def test_e_record_holds_the_one_call_that_scored_the_pick(stand_in_scorer, test_cohort, tfn_no_safety, monkeypatch):
    """Every predict call is spied: the record of each runner-week is the result of the call that scored the pick,
    and the calls are exactly one per distinct scored (activity, RPE) action of the week, none added."""
    from src.models.tfn.uncertainty import MCDropoutWrapper
    calls = []
    real = MCDropoutWrapper.predict_with_uncertainty

    def spy(self, ctx, feat):
        out = real(self, ctx, feat)
        calls.append(out)
        return out

    monkeypatch.setattr(MCDropoutWrapper, "predict_with_uncertainty", spy)
    rec = _recommender(stand_in_scorer, tfn_no_safety)
    from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE
    from src.data_gen.plan_catalog import build_plan_catalog
    for w in range(1, 5):
        for p in test_cohort[:2]:
            pool = [c for c in build_plan_catalog(w, MARATHON_PHASE_SCHEDULE[w], p)
                    if c["prescribed_activity_type"] != "rest"]
            start = len(calls)
            out = rec.select_plan(profile=p, candidates=pool, log_history=[], prev_adherence=1.0, wearable=None)
            mine = calls[start:]
            actions = list(dict.fromkeys((c["prescribed_activity_type"], c["prescribed_rpe_target"]) for c in pool))
            assert len(mine) == len(actions)
            k = actions.index((out["prescribed_activity_type"], out["prescribed_rpe_target"]))
            entry = rec.uq_log[(p.runner_id, w)]
            assert (entry.mean_score, entry.std_score) == (mine[k].mean_score, mine[k].std_score)
            assert (entry.activity, entry.rpe) == (out["prescribed_activity_type"], out["prescribed_rpe_target"])
            assert mine[k].mean_score == max(r.mean_score for r in mine)


def test_e_a_routed_week_is_recorded_as_none(stand_in_scorer, test_cohort):
    """A gate that routes every odd week: the record is None there, and the routed pick is the gate's."""
    from src.models.tfn.tfn_recommender import TFNConfig
    engine = types.SimpleNamespace(evaluate=lambda checkin: types.SimpleNamespace(cleared=True))
    detector = types.SimpleNamespace(detect=lambda **k: types.SimpleNamespace(
        requires_rest=bool(k["current_week"] % 2), anomaly_type="ADHERENCE_CRASH"))
    rec = _recommender(stand_in_scorer, TFNConfig.tfn(), gate=(engine, detector))
    _short_run(rec, test_cohort[:2], weeks=4)
    for p in test_cohort[:2]:
        for w in range(1, 5):
            assert (rec.uq_log[(p.runner_id, w)] is None) == bool(w % 2)
            assert rec.gate_log[(p.runner_id, w)] == ("ADHERENCE_CRASH" if w % 2 else None)


def test_e_the_record_never_raises_where_selection_does_not(tmp_path):
    """Existing tests stub the wrapper with a result carrying only
    `mean_score`, which select_plan reads. The record copies what it is given, a missing field as None, and raises
    nothing; the file check refuses such an entry by name."""
    from src.models.tfn import tfn_recommender as tr
    rec = types.SimpleNamespace(config=types.SimpleNamespace(use_uncertainty=True), uq_wrapper=object())
    tr.record_uncertainty(rec, "r00001", 2, types.SimpleNamespace(mean_score=0.4),
                          {"prescribed_activity_type": "tempo_run"})
    assert rec.uq_log[("r00001", 2)] == (0.4, None, "tempo_run", None)
    rng = np.random.default_rng(4)
    picks = {w: _pick(0.5, 0.1) for w in range(1, P.WEEKS + 1)}
    logs = _logs("r00001", picks, rng)
    uq = {("r00001", w): p for w, p in picks.items()}
    uq[("r00001", 2)] = rec.uq_log[("r00001", 2)]
    weeks = DM.uncertainty_weeks(logs, runner_id="r00001", uq_log=uq)
    uf = DM.UncertaintyFile(arm="TFN", member="C300-turnover", cohort="study", seed_pair=(42, 42),
                            rows=(DM.UncertaintyRow("r00001", weeks),))
    with pytest.raises(E.RecordRefused, match="week 2: malformed .*std_score"):
        DM.write_uncertainty_file(tmp_path, uf)
    assert not any(tmp_path.iterdir())


def test_e_no_record_where_the_wrapper_does_not_act(stand_in_scorer, test_cohort):
    from src.models.tfn.tfn_recommender import TFNConfig
    for config in (TFNConfig.tfn_no_uncertainty(), dataclasses.replace(TFNConfig.tfn_no_safety(),
                                                                       use_uncertainty=False)):
        rec = _recommender(stand_in_scorer, config)
        _short_run(rec, test_cohort[:2], weeks=2)
        assert "uq_log" not in vars(rec)


# The TFN driver's 20-week run, with the record on and off
from tests.test_race_day_file import MEMBER, build, run, runners, store_digest   # noqa: E402,F401


def _driver_run(name, stand_in_scorer, runners, tmp, monkeypatch, record):
    from src.models.tfn import tfn_recommender as tr
    monkeypatch.chdir(tmp)
    if not record:
        monkeypatch.setattr(tr, "record_uncertainty", lambda *a, **k: None)
    _, sim = build(name, 42, monkeypatch)
    rec = _recommender(stand_in_scorer, sim.config if hasattr(sim, "config") else tr.TFNConfig.tfn())
    picks = []
    real = rec.select_plan

    def spy(*a, **k):
        out = real(*a, **k)
        picks.append((k["profile"].runner_id, out.get("week_number"), dict(out)))
        return out

    rec.select_plan = spy
    sim.recommender = sim._recommender = rec
    np.random.seed(7)
    random.seed(7)
    run(name, sim, runners, 42)
    directory = tmp / "data" / "race_day"
    files = {f.name: f.read_bytes() for f in sorted(directory.iterdir())}
    out = dict(picks=picks, states=_rng_states(rec), files=files, store=store_digest(sim), sim=sim, rec=rec)
    monkeypatch.undo()
    return out


@pytest.mark.parametrize("name", ["TFN", "TFN-noG"])
def test_e_a_driver_run_is_byte_identical_with_the_record_on_and_off(name, stand_in_scorer, runners, tmp_path,
                                                                     monkeypatch):
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    on = _driver_run(name, stand_in_scorer, runners, tmp_path / "on", monkeypatch, record=True)
    off = _driver_run(name, stand_in_scorer, runners, tmp_path / "off", monkeypatch, record=False)
    assert on["picks"] == off["picks"] and len(on["picks"]) == len(runners) * P.WEEKS
    assert on["states"] == off["states"]
    assert on["store"] == off["store"]
    uq_name = DM.uncertainty_file_name(name, MEMBER, "study", (42, 42))
    assert set(on["files"]) - set(off["files"]) == {uq_name, uq_name[:-len(".json")] + ".manifest"}
    for fname, data in off["files"].items():
        assert on["files"][fname] == data, fname                  # race-day and panel files, and their manifests
    assert on["sim"].uncertainty_file.endswith(uq_name) and off["sim"].uncertainty_file is None
    uf = DM.read_uncertainty_file(tmp_path / "on" / "data" / "race_day" / uq_name, member=MEMBER, cohort="study",
                                  arm=name, seed_pair=(42, 42))
    rec = on["rec"]
    for row in uf.rows:
        for w, wk in enumerate(row.weeks, start=1):
            entry = rec.uq_log[(row.runner_id, w)]
            if entry is None:
                assert not wk.scored and rec.gate_log[(row.runner_id, w)] is not None
            else:
                assert (wk.mean_score, wk.std_score, wk.pick_activity, wk.pick_rpe) == tuple(entry)
    # A refused record writes none of the three files: one week's entry removed, written again elsewhere
    from src.simulation import race_day_record as RDR
    del rec.uq_log[(runners[0].runner_id, 3)]
    again = tmp_path / "again"
    monkeypatch.chdir(tmp_path / "on")                              # the run's stores are relative to its folder
    with pytest.raises(E.RecordRefused, match="no entry for this week"):
        RDR.write(on["sim"], name, runners, 42, training_seed=42, directory=str(again))
    assert not again.exists() or not any(again.iterdir())
