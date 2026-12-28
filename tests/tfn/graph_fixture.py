"""
graph_fixture.py
----------------
A small, hand-built training world for the graph block's tests.

Profiles are the declared test cohort's (tests/conftest.py); the logs are
built here, not by the generator, so a digest pinned on them moves only with
the profiles and the TFN code. No figure from this fixture is a result.

    POOL_SIZE runners train (and fill the graph pool); EVAL_SIZE further
    runners are evaluation runners, attached to the pool and never in it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from typing import Dict, List, Sequence

import numpy as np

from src.data_gen.log_store import LogStore
from src.data_gen.performance_log import PerformanceLog, MARATHON_PHASE_SCHEDULE

POOL_SIZE  = 15
EVAL_SIZE  = 4
WEEKS      = 8
SELECT_WEEK = WEEKS + 1

# Day templates, rotated per runner: every non-rest type a template can hold, with rest on one day
_DAY_TYPES = ("easy_run", "tempo_run", "long_run", "interval", "recovery_run", "fartlek", "rest")

# The candidates every selection is offered: (activity, RPE target)
CANDIDATES = (("easy_run", 4), ("tempo_run", 7), ("long_run", 5), ("interval", 8),
              ("recovery_run", 3), ("fartlek", 6))


def zero_graph(encoder, runner_ids=None):
    """A stand-in for a trained graph block that gives every runner the zero embedding, for tests whose subject is
    not the graph. encode() refuses an
    untrained block. runner_ids registers those runners; None keeps fit()'s registration, so a
    runner the graph was not fitted on still raises."""
    if runner_ids is not None:
        encoder._runner_index = {r: i for i, r in enumerate(runner_ids)}
    encoder.encode = lambda runner_id: np.zeros(encoder.out_dim, np.float32)
    return encoder


def small_graph(random_seed=42, k=1):
    """The graph block with k neighbors: the same code path, for a fixture whose pool has fewer than
    K_NEIGHBORS + 1 runners (fit() refuses a pool of k or fewer)."""
    from src.models.tfn.graph_encoder import GraphEncoder
    return GraphEncoder(k_neighbors=k, random_seed=random_seed)


def make_log(runner_id: str, week: int, day: int, activity: str, rpe_p: int,
             adherence: float, dist: float = 4.0, rpe_a: int = 5) -> PerformanceLog:
    """A log whose plan was executed uncorrected (proposed == prescribed), as tests/tfn/test_tfn.py's."""
    phase = MARATHON_PHASE_SCHEDULE.get(week, "base")
    return PerformanceLog(
        runner_id=runner_id,
        week_number=week, day_number=day, training_phase=phase,
        prescribed_activity_type=activity,
        prescribed_distance_mi=dist, prescribed_duration_min=dist * 10,
        prescribed_rpe_target=rpe_p, prescribed_weekly_volume_mi=dist * 6,
        proposed_activity_type=activity, proposed_distance_mi=dist, proposed_duration_min=dist * 10,
        proposed_rpe_target=rpe_p, proposed_weekly_volume_mi=dist * 6,
        weekly_volume_at_entry_mi=0.0,
        actual_distance_mi=dist * adherence,
        actual_duration_min=dist * 10 * adherence,
        actual_rpe_reported=rpe_a,
        adherence_status="full" if adherence >= 0.85 else "partial",
        adherence_score=float(adherence),
        progressive_overload_compliant=True,
        periodization_compliant=True,
        ten_percent_rule_compliant=True,
    )


def runner_logs(index: int, runner_id: str, weeks: Sequence[int] = range(1, WEEKS + 1),
                effects: bool = False) -> List[PerformanceLog]:
    """Runner index's hand-built logs: its own rotation of the day types, adherence from its own stream.
    With effects, each runner also has its own response to each activity (a second stream), so the
    response table's between-runner variance tau2 is positive; without, the logs T9 is pinned on."""
    rng = np.random.RandomState(1000 + index)
    eff = (np.random.RandomState(5000 + index).normal(0.0, 0.15, len(_DAY_TYPES)) if effects
           else np.zeros(len(_DAY_TYPES)))
    logs = []
    for w in weeks:
        for d in range(1, 8):
            activity = _DAY_TYPES[(index + d) % len(_DAY_TYPES)]
            rpe_p = 3 + (index + d + w) % 6
            adherence = 1.0 if activity == "rest" else float(np.round(rng.uniform(0.35, 1.0), 6))
            if effects and activity != "rest":
                adherence = float(np.clip(adherence + eff[_DAY_TYPES.index(activity)], 0.05, 1.0))
            logs.append(make_log(runner_id, w, d, activity, rpe_p, adherence, rpe_a=3 + (index + w) % 6))
    return logs


def split(cohort: Sequence) -> Dict[str, list]:
    """The fixture's runners: the pool (who train) and the evaluation runners."""
    pool = list(cohort[:POOL_SIZE])
    evaluation = list(cohort[POOL_SIZE:POOL_SIZE + EVAL_SIZE])
    return {"pool": pool, "eval": evaluation, "all": pool + evaluation}


def write_logs(log_dir: str, pool: Sequence, adherence_override: Dict[str, float] = None,
               effects: bool = False) -> Dict[str, List[PerformanceLog]]:
    """Write every pool runner's logs to log_dir; adherence_override[runner_id] replaces each non-rest score."""
    store = LogStore(log_dir=log_dir)
    out = {}
    with store.buffered():
        for i, p in enumerate(pool):
            logs = runner_logs(i, p.runner_id, effects=effects)
            if adherence_override and p.runner_id in adherence_override:
                v = adherence_override[p.runner_id]
                logs = [make_log(l.runner_id, l.week_number, l.day_number, l.prescribed_activity_type,
                                 l.prescribed_rpe_target, 1.0 if l.prescribed_activity_type == "rest" else v,
                                 rpe_a=l.actual_rpe_reported) for l in logs]
            for log in logs:
                store.append(log)
            out[p.runner_id] = logs
    return out


def candidates(week: int = SELECT_WEEK) -> List[dict]:
    """The week's candidate plans."""
    phase = MARATHON_PHASE_SCHEDULE.get(week, "base")
    return [{"prescribed_activity_type": a, "prescribed_rpe_target": r, "week_number": week,
             "training_phase": phase, "prescribed_weekly_volume_mi": 24.0,
             "prescribed_distance_mi": 4.0, "prescribed_duration_min": 40.0, "day_number": 1}
            for a, r in CANDIDATES]


def history_for(index: int, runner_id: str) -> List[PerformanceLog]:
    """A selection's log history: the runner's own first two weeks (evaluation runners have no training logs)."""
    return runner_logs(index, runner_id, weeks=(1, 2))


def quiet(fn, *a, **k):
    """fn(*a, **k) with its stdout swallowed."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def digest(*arrays) -> str:
    """sha256 over each array's dtype, shape and bytes, in order."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def scorer_state_digest(scorer) -> str:
    """The trained scorer's weights and standardization, by sorted name."""
    from src.models.tfn.cross_attention_scorer import STANDARDIZATION_NAMES
    names = (scorer._all_weight_names() if hasattr(scorer, "_all_weight_names")
             else ["W_Q", "b_Q", "W_K", "b_K", "W_V", "b_V", "W_h", "b_h", "W_o", "b_o"])
    return digest(*[getattr(scorer, n) for n in sorted(names)],
                  *[getattr(scorer, n) for n in STANDARDIZATION_NAMES])


def selection_digest(rec, runners: Sequence, indices: Sequence[int]) -> str:
    """What rec selects, and (with a scorer) every candidate's score, for each runner."""
    from src.models.tfn.cross_attention_scorer import _plan_features
    cands = candidates()
    out = []
    for i, p in zip(indices, runners):
        hist = history_for(i, p.runner_id)
        pick = quiet(rec.select_plan, p, cands, hist, 1.0)
        out.append(np.array([cands.index(pick)], dtype=np.int64))
        if rec.config.use_scorer:
            from src.data_gen import parity_features as pf
            ctx = rec._build_runner_context(p, hist, pf.pool_read_day(cands))
            out.append(ctx)
            out.append(np.array([rec.scorer.score(ctx, _plan_features(c)) for c in cands], dtype=np.float64))
    return digest(*out)


def scorer_forward_digest(cls) -> str:
    """cls(seed 3) on fixed float32 inputs: the batch forward, its cache and the backward's gradients."""
    from src.models.tfn.cross_attention_scorer import RUNNER_CONTEXT_DIM, PLAN_DIM
    s = cls(random_seed=3)
    rng = np.random.RandomState(11)
    R = rng.randn(8, RUNNER_CONTEXT_DIM).astype(np.float32)
    P = rng.randn(8, PLAN_DIM).astype(np.float32)
    y = rng.uniform(0, 1, 8).astype(np.float32)
    scores, cache = s._batch_forward(R, P)
    grads = s._backward(scores, y, cache, R, P)
    single, c1 = s._forward(R[0], P[0])
    parts = [scores, cache["Z"], cache["H"], cache["logits"]]
    parts += [grads[k] for k in sorted(grads)]
    parts += [np.array([single]), c1["Z"], c1["H"]]
    return digest(*parts)
