"""TFN's Banister state decays to the planning day.

`compute_state(history, as_of_day)` decays to the read day before it rounds, at its callers. Without that the state
stops at the last entry, so a gap at the end of the window is not decayed. Three properties:
1. A gap at the end of the window gives the same state as explicit decay to the planning day.
2. A history without a gap at its end is unchanged bit for bit (read at its last entry's day, or with no read day),
   against the recursion as it was without the read day, copied below.
3. Every TFN caller passes the planning day: each of the five call sites (TFNRecommender's runner context, its gate
   and its TFN-B readiness heuristic; TFNNoPhysioRecommender's runner context and its gate) is driven, and each passes
   parity_features.day_index of the pool's read day. A source check pins that there are no other call sites in the
   two TFN files.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from src.data_gen import parity_features as pf
from src.data_gen.performance_log import MARATHON_PHASE_SCHEDULE, PerformanceLog
from src.models.tfn import banister_encoder as be
from src.models.tfn.banister_encoder import BanisterEncoder, BanisterState, _compute_trimp, _elapsed_day

import tests.tfn.test_tfn as T

pa_profile = T.pa_profile        # module-scoped fixtures, reused
profiles = T.profiles
ROOT = Path(__file__).resolve().parents[2]
TFN_FILES = ("src/models/tfn/tfn_recommender.py", "src/simulation/tfn_no_physio_simulation.py")


def _log(week: int, day: int, dist: float = 6.0, activity: str = "easy_run") -> PerformanceLog:
    return PerformanceLog(
        runner_id="20-F-PA-01", week_number=week, day_number=day,
        training_phase=MARATHON_PHASE_SCHEDULE.get(week, "base"), prescribed_activity_type=activity,
        prescribed_distance_mi=dist, prescribed_duration_min=dist * 10, prescribed_rpe_target=5,
        prescribed_weekly_volume_mi=dist * 6, weekly_volume_at_entry_mi=0.0, actual_distance_mi=dist,
        actual_duration_min=dist * 10, actual_rpe_reported=5, adherence_status="full", adherence_score=1.0,
        progressive_overload_compliant=True, periodization_compliant=True, ten_percent_rule_compliant=True,
    )


def _rest(week: int, day: int) -> PerformanceLog:
    entry = _log(week, day, dist=0.0, activity="rest")
    assert _compute_trimp(entry) == 0.0
    return entry


def _before_as_of_day(encoder: BanisterEncoder, history) -> BanisterState:
    """compute_state without the read day, copied: the decay stops at the last entry."""
    if not history:
        return BanisterState(fitness=0.0, fatigue=0.0, readiness=0.0)
    fitness = fatigue = 0.0
    prev_day = None
    for log in sorted(history, key=lambda e: (e.week_number, e.day_number)):
        trimp = _compute_trimp(log)
        day = _elapsed_day(log)
        gap = 0 if prev_day is None else day - prev_day
        fitness = fitness * (encoder._decay_f ** gap) + trimp
        fatigue = fatigue * (encoder._decay_g ** gap) + trimp
        prev_day = day
    readiness = encoder._k_f * fitness - encoder._k_g * fatigue
    return BanisterState(fitness=round(fitness, 6), fatigue=round(fatigue, 6), readiness=round(readiness, 6))


def _gapped():
    """Weeks 1-2 dense, week 3 days 1-4 run, days 5-7 missed: read at week 4 day 1 (a 4-day tail)."""
    return [_log(w, d, 4.0 + d) for w in (1, 2) for d in range(1, 8)] + [_log(3, d, 6.0) for d in range(1, 5)]


READ = pf.day_index(4, 1)


# ------------------------------------------------------------------ 1. a gap at the end of the window
def test_1_an_end_gap_equals_explicit_decay_to_the_planning_day():
    enc = BanisterEncoder()
    gapped = _gapped()
    last = _elapsed_day(gapped[-1])
    assert READ - last == 4
    # Explicit decay: a zero-load entry on the planning day decays the state by the same 4 days and adds nothing.
    explicit = enc.compute_state(gapped + [_rest(4, 1)])
    assert enc.compute_state(gapped, as_of_day=READ) == explicit
    # The same days filled with zero-load entries, each decaying one day: equal up to the 6-decimal rounding.
    dense = enc.compute_state(gapped + [_rest(3, d) for d in (5, 6, 7)], as_of_day=READ)
    got = enc.compute_state(gapped, as_of_day=READ)
    assert abs(got.fitness - dense.fitness) <= 1e-5 and abs(got.fatigue - dense.fatigue) <= 1e-5
    # Without the planning day the end gap is not decayed.
    assert enc.compute_state(gapped) != explicit
    # A read day on or before the last entry (a caller passing entries dated on or after the read day, as
    # tests/test_parity_wiring.py does on purpose) leaves the state as read at the last entry, as before.
    assert enc.compute_state(gapped, as_of_day=last - 1) == enc.compute_state(gapped) == _before_as_of_day(enc, gapped)


# ------------------------------------------------------------------ 2. no gap at the end: unchanged bit for bit
HISTORIES = {
    "empty": [],
    "dense four weeks": [_log(w, d, 3.0 + 0.5 * d) for w in range(1, 5) for d in range(1, 8)],
    "interior gaps": [_log(1, 1), _log(1, 4), _log(2, 2), _log(3, 7)],
    "same-day entries": [_log(1, 1, 6.0), _log(1, 1, 6.0), _log(1, 2, 3.0)],
    "rest days inside": [_log(1, 1), _rest(1, 2), _log(1, 3), _rest(1, 4)],
}


@pytest.mark.parametrize("name", list(HISTORIES))
def test_2_a_history_without_an_end_gap_is_unchanged_bit_for_bit(name):
    enc = BanisterEncoder()
    h = HISTORIES[name]
    before = _before_as_of_day(enc, h)
    assert enc.compute_state(h) == before
    if h:
        last = max(_elapsed_day(x) for x in h)
        assert enc.compute_state(h, as_of_day=last) == before
    else:
        assert enc.compute_state(h, as_of_day=READ) == before


# ------------------------------------------------------------------ 3. every TFN caller passes the planning day
def _spy(monkeypatch):
    seen = []
    original = BanisterEncoder.compute_state

    def spy(self, log_history, *args, **kwargs):
        frame = inspect.stack()[1]
        as_of = kwargs.get("as_of_day", args[0] if args else None)
        seen.append((Path(frame.filename).name, frame.function, frame.lineno, as_of))
        return original(self, log_history, *args, **kwargs)

    monkeypatch.setattr(BanisterEncoder, "compute_state", spy)
    return seen


def _pool(week):
    return [dict(T.easy_plan, week_number=week), dict(T.interval_plan, week_number=week)]


def test_3_every_tfn_caller_passes_the_planning_day(pa_profile, monkeypatch):
    from src.models.tfn.contraindication_engine import ContraindicationEngine
    from src.models.tfn.tfn_recommender import PROFILE_FEATURE_DIM, TFNConfig, TFNRecommender
    from tests.tfn import graph_fixture as gf
    from src.simulation.tfn_no_physio_simulation import TFNNoPhysioRecommender

    seen = _spy(monkeypatch)
    history = [T._make_log(pa_profile, week=w, day=d) for w in range(1, 10) for d in range(1, 8)]
    pool = _pool(10)
    want = pf.day_index(*pf.pool_read_day(pool))
    assert want == pf.day_index(10, 1) == 63
    wear = T._make_wearable(pa_profile, acwr=1.20)
    for config in (TFNConfig.tfn(), TFNConfig.tfn_b()):
        rec = TFNRecommender(config=config, random_seed=42)
        rec._trained, rec.contraindication_engine = True, ContraindicationEngine()
        rec.anomaly_detector = T._ClearDetector()
        rec._profile_features = {pa_profile.runner_id: np.zeros(PROFILE_FEATURE_DIM, np.float32)}
        gf.zero_graph(rec.graph_encoder, [pa_profile.runner_id])
        monkeypatch.setattr(rec.scorer, "score", lambda ctx, plan: float(plan[0]))
        rec.select_plan(pa_profile, pool, history, 1.0, wearable=wear)
    rec = TFNNoPhysioRecommender(random_seed=42)
    rec._trained, rec._contraindication_engine = True, ContraindicationEngine()
    rec._anomaly_detector = T._ClearDetector()
    rec._profile_features = {pa_profile.runner_id: np.zeros(PROFILE_FEATURE_DIM, np.float32)}
    gf.zero_graph(rec._graph_encoder, [pa_profile.runner_id])
    monkeypatch.setattr(rec._scorer, "score", lambda ctx, plan: float(plan[0]))
    rec.select_plan(pa_profile, pool, history, 1.0, wearable=wear)

    sites = {(f, fn, ln) for f, fn, ln, _ in seen}
    assert len(sites) == 5, sorted(sites)   # all five call sites were driven
    assert {(f, fn) for f, fn, _ in sites} == {
        ("tfn_recommender.py", "_build_runner_context"), ("tfn_recommender.py", "select_plan"),
        ("tfn_no_physio_simulation.py", "_build_runner_context"), ("tfn_no_physio_simulation.py", "select_plan")}
    wrong = [s for s in seen if s[3] != want]
    assert not wrong, wrong


def test_3b_no_other_compute_state_call_in_the_tfn_files():
    """Source check: the five sites above are the only compute_state calls in the two TFN files, and each passes
    as_of_day=pf.day_index(*read_day), with read_day the pool's read day or _build_runner_context's argument."""
    n = 0
    for rel in TFN_FILES:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                     and c.func.attr == "compute_state"]
            for c in calls:
                n += 1
                kw = {k.arg: ast.unparse(k.value) for k in c.keywords}
                assert kw.get("as_of_day") == "pf.day_index(*read_day)", (rel, fn.name, c.lineno, kw)
                args = [a.arg for a in fn.args.args]
                assigned = [ast.unparse(a.value) for a in ast.walk(fn) if isinstance(a, ast.Assign)
                            and any(isinstance(t, ast.Name) and t.id == "read_day" for t in a.targets)]
                assert "read_day" in args or assigned == ["pf.pool_read_day(candidates)"], (rel, fn.name, assigned)
    assert n == 5, n
