"""
The observable parity features.

Every one of the six architectures receives the same physiological features,
derived from the LOG ONLY. None receives true state. TFN additionally keeps
its own Banister estimator.

Leak discipline: this module reads observable log fields and the zone cut in
``training_load``. It imports nothing from ``src.simulation``; that property
is tested by importing this module in a clean interpreter
(tests/test_parity_features.py).

The nine features, as of the START of day ``d`` (entries dated before d)
----------------------------------------------------------------------------
Day index: d = 7 (week - 1) + (day - 1). The observable load of an entry is
Foster session-RPE load on REPORTED RPE (``training_load.executed_load``):
what the runner logged, drift included.

1. ``load_7d``                 trailing 7-day observable load, AU.
2. ``load_28d``                trailing 28-day observable load, AU.
3. ``days_since_rest``         days since the last day with no executed load
                               (rest, skipped, disrupted or no entry).
4. ``days_since_high``         days since the last executed session whose
                               PRESCRIBED RPE is high intensity (the zone cut).
5. ``volume_trend``            mean daily running miles over the last 7 days
                               against the same over the last 28 days.
6. ``missed_14d``              days in the last 14 with no entry. A missed
                               session (skipped or disrupted) is a gap in the
                               log a plan-maker reads (``observed``), so this
                               counts the sessions missed in the window.
7. ``high_share_28d``          high-intensity share of the last 28 days'
                               observable load.
8. ``pace_change_14d``         median log logged pace (actual_duration_min /
                               actual_distance_mi) of executed E-zone runs
                               (easy, long and recovery runs; status full or
                               partial; distance > 0) in the last 14 days,
                               minus the same over the runner's first 14
                               logged days (day index < 14). 0.0 if either set
                               is empty. E-zone runs share one prescribed pace,
                               so the difference is a performance ratio,
                               independent of session mix, and invariant to
                               scaling every logged pace by any k > 0: no pace
                               constant reaches it.
9. ``no_pace_info_14d``        1.0 when ``pace_change_14d`` carries no pace
                               information: either of its two sets of
                               executed E-zone runs is empty, or the two sets
                               are the same runs (weeks 2 and 3: at a read
                               day of 14 or less both windows are the days
                               before it); 0.0 otherwise. It reads the runs'
                               days only, never their pace, so no pace value
                               or constant reaches it.

The adherence group
----------------------------------------------------------------------------
After the nine, ``ADHERENCE_LAGS_D`` columns: the daily lags of the logged
``adherence_score``, one column per day from d - ADHERENCE_LAGS_D (first) to
d - 1 (last), on a day with a non-rest entry in the view, else 0.0 (rest, no
entry, or before the log). The depth is 28 days, not 84: the group carries new
information and a longer window than any of the nine (28 days at most) at once,
so it is split, the information first at the nine's own depth. The other 56
days are added below. Only days before d are read.

The rest of L, so that P = L
----------------------------------------------------------------------------
After the adherence group, every group of the sufficiency test's L not already
in P, each whole and each exactly as L's block of the same name, on the view.
P = L, so the parity set carries every column of L's information. Only days
before d are read; each lag group is oldest day first, 0.0 before day 0.
1. ``adherence_lags_early`` (56): the daily adherence_score, as the group
   above, on days d - 84 (first) to d - 29 (last), completing the group's 84
   days.
2. ``load_lags`` (84): the daily observable load (``load``), days d - 84 to
   d - 1.
3. ``high_lags`` (84): the daily high-intensity load (``high_load``), days
   d - 84 to d - 1.
4. ``miles_lags`` (28): the daily running miles (``running_mi``), days
   d - 28 to d - 1.
5. ``missed_lags`` (84): 1.0 on a day with no entry (``missed``), days
   d - 84 to d - 1.
6. ``ewma`` (22): for each time constant in ``EWMA_TAUS_D``, the load and
   then the high load of days before d, each weighted exp(-(d - i) / tau).
7. ``busso`` (9): for each tau3 in ``BUSSO_TAU3_D``, r = the load
   exponentially accumulated with decay exp(-1 / tau3); then, for each tau in
   ``BUSSO_TAUS_D``, the sum over days before d of load * r weighted
   exp(-(d - i) / tau).
8. ``share_lags`` (84): on a day with a non-rest entry whose prescribed
   duration is positive, actual_duration_min / prescribed_duration_min, else
   0.0 (``share``), days d - 84 to d - 1.

The plan-makers' view
----------------------------------------------------------------------------
Every plan-maker reads ``observed(entries)``: the log without its missed
sessions, as a watch log shows them (no entry that day). Rest entries are
kept. The simulator's store keeps every row, so the evaluator, the oracle and
the 140-entry checks read the full record. The features are read on the view:
with ``missed_14d`` as days with no entry, the view's features equal the full
record's when missed_14d counted skipped and disrupted entries, because a missed row carries no
load and no miles, rest days keep their entries and every other day has
exactly one.

Declared readings:
* Before the log starts the runner is read as having rested and done no
  high-intensity work, which matches the ground truth's initial condition
  (no pre-block training). ``days_since_*`` are capped at ``DAYS_SINCE_CAP``.
* Over fewer than 28 days of history the volume trend compares daily means
  over the days that exist, so it starts at 1 rather than at 4.
* "Volume" is running miles; cross-training and strength carry catalog
  distances that are not running volume.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass, fields
from typing import Iterable, List, Mapping, Protocol, Sequence, Tuple

import numpy as np

from src.data_gen.training_load import ZONE_OF_ACTIVITY, executed_load, is_high_intensity, is_running

DAYS_SINCE_CAP = 28
MISSED_STATUSES = frozenset({"skipped", "disrupted"})
PACE_WINDOW_D = 14   # both windows of pace_change_14d, in days
ADHERENCE_LAGS_D = 28   # the adherence group's depth, in days
ADHERENCE_EARLY_LAGS_D = 56   # adherence_lags_early, days before d
LOAD_LAGS_D = 84   # load_lags, days before d
HIGH_LAGS_D = 84   # high_lags, days before d
MILES_LAGS_D = 28   # miles_lags, days before d
MISSED_LAGS_D = 84   # missed_lags, days before d
SHARE_LAGS_D = 84   # share_lags, days before d
EWMA_TAUS_D = (1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 60)   # ewma's time constants
BUSSO_TAU3_D = (1.3, 2.3, 3.3)   # busso's accumulation constants
BUSSO_TAUS_D = (7, 14, 28)   # busso's weighting constants


class LogEntry(Protocol):
    """The observable fields a parity feature may read."""

    week_number: int
    day_number: int
    prescribed_activity_type: str
    prescribed_rpe_target: int
    actual_distance_mi: float
    actual_duration_min: float
    actual_rpe_reported: int
    adherence_status: str
    adherence_score: float   # read by the adherence group
    prescribed_duration_min: float   # read by share_lags, with actual_duration_min


@dataclass(frozen=True)
class ParityFeatures:
    """The nine observable features for one runner at the start of one day, then the adherence group,
    oldest day first."""

    load_7d: float
    load_28d: float
    days_since_rest: float
    days_since_high: float
    volume_trend: float
    missed_14d: float
    high_share_28d: float
    pace_change_14d: float
    no_pace_info_14d: float
    adherence_lags: Tuple[float, ...]   # ADHERENCE_LAGS_D values, oldest day first
    adherence_lags_early: Tuple[float, ...]   # 56 values, oldest day first
    load_lags: Tuple[float, ...]   # 84 values, oldest day first
    high_lags: Tuple[float, ...]   # 84 values, oldest day first
    miles_lags: Tuple[float, ...]   # 28 values, oldest day first
    missed_lags: Tuple[float, ...]   # 84 values, oldest day first
    ewma: Tuple[float, ...]   # 22 values, in L's column order
    busso: Tuple[float, ...]   # 9 values, in L's column order
    share_lags: Tuple[float, ...]   # 84 values, oldest day first

    def as_array(self) -> np.ndarray:
        if len(self.adherence_lags) != ADHERENCE_LAGS_D:
            raise ValueError(f"adherence_lags must have {ADHERENCE_LAGS_D} values; got {len(self.adherence_lags)}")
        for name, width in GROUP_WIDTHS[1:]:
            if len(getattr(self, name)) != width:
                raise ValueError(f"{name} must have {width} values; got {len(getattr(self, name))}")
        return np.array([getattr(self, n) for n in NINE_NAMES]
                        + [v for name, _ in GROUP_WIDTHS for v in getattr(self, name)], dtype=float)


GROUP_WIDTHS: Tuple[Tuple[str, int], ...] = (("adherence_lags", ADHERENCE_LAGS_D),
                                             ("adherence_lags_early", ADHERENCE_EARLY_LAGS_D),
                                             ("load_lags", LOAD_LAGS_D),
                                             ("high_lags", HIGH_LAGS_D),
                                             ("miles_lags", MILES_LAGS_D),
                                             ("missed_lags", MISSED_LAGS_D),
                                             ("ewma", 2 * len(EWMA_TAUS_D)),
                                             ("busso", len(BUSSO_TAU3_D) * len(BUSSO_TAUS_D)),
                                             ("share_lags", SHARE_LAGS_D))
NINE_NAMES: List[str] = [f.name for f in fields(ParityFeatures) if f.name not in dict(GROUP_WIDTHS)]
ADHERENCE_LAG_NAMES: List[str] = [f"adherence_lag_{k}d" for k in range(ADHERENCE_LAGS_D, 0, -1)]
ADHERENCE_LAGS_EARLY_NAMES: List[str] = [f"adherence_lag_{k}d" for k in
                                         range(ADHERENCE_LAGS_D + ADHERENCE_EARLY_LAGS_D, ADHERENCE_LAGS_D, -1)]
LOAD_LAGS_NAMES: List[str] = [f"load_lag_{k}d" for k in range(LOAD_LAGS_D, 0, -1)]
HIGH_LAGS_NAMES: List[str] = [f"high_lag_{k}d" for k in range(HIGH_LAGS_D, 0, -1)]
MILES_LAGS_NAMES: List[str] = [f"miles_lag_{k}d" for k in range(MILES_LAGS_D, 0, -1)]
MISSED_LAGS_NAMES: List[str] = [f"missed_lag_{k}d" for k in range(MISSED_LAGS_D, 0, -1)]
EWMA_NAMES: List[str] = [f"ewma_{s}_tau{t}d" for t in EWMA_TAUS_D for s in ("load", "high")]
BUSSO_NAMES: List[str] = [f"busso_tau3_{t3}d_tau{t}d" for t3 in BUSSO_TAU3_D for t in BUSSO_TAUS_D]
SHARE_LAGS_NAMES: List[str] = [f"share_lag_{k}d" for k in range(SHARE_LAGS_D, 0, -1)]
FEATURE_NAMES: List[str] = (NINE_NAMES + ADHERENCE_LAG_NAMES
                            + ADHERENCE_LAGS_EARLY_NAMES
                            + LOAD_LAGS_NAMES
                            + HIGH_LAGS_NAMES
                            + MILES_LAGS_NAMES
                            + MISSED_LAGS_NAMES
                            + EWMA_NAMES
                            + BUSSO_NAMES
                            + SHARE_LAGS_NAMES)


def observed(entries: Iterable[LogEntry]) -> List[LogEntry]:
    """
    The plan-makers' view of a log: the entries whose status is not in MISSED_STATUSES, in their order. A
    missed session is a gap, no entry that day. Rest entries are kept: a rest
    day is never missed (adherence_model.simulate_adherence returns "full").
    """
    return [e for e in entries if e.adherence_status not in MISSED_STATUSES]


def day_index(week_number: int, day_number: int) -> int:
    """Elapsed days since the block start for a 1-based (week, day)."""
    return 7 * (week_number - 1) + (day_number - 1)


@dataclass(frozen=True)
class DailySeries:
    """
    Per-day observable aggregates for one runner, indexed by day index; and,
    per executed E-zone run, its day index and log logged pace.
    ``missed`` is 1.0 on a day with no entry. ``adherence`` is the logged
    adherence_score on a day with a non-rest entry, else 0.0.
    ``share`` is actual_duration_min / prescribed_duration_min on a day with a
    non-rest entry whose prescribed duration is positive, else 0.0.
    """

    load: np.ndarray
    high_load: np.ndarray
    running_mi: np.ndarray
    missed: np.ndarray
    e_run_day: np.ndarray
    e_run_log_pace: np.ndarray
    adherence: np.ndarray
    share: np.ndarray   # the share of plan done, read by share_lags


def daily_series(entries: Iterable[LogEntry], n_days: int) -> DailySeries:
    """Aggregate a runner's log entries into per-day arrays over n_days days."""
    load = np.zeros(n_days)
    high = np.zeros(n_days)
    miles = np.zeros(n_days)
    present = np.zeros(n_days, dtype=bool)   # a day with any entry
    adherence = np.zeros(n_days)             # adherence_score on a non-rest entry's day
    share = np.zeros(n_days)                 # the share of plan done on a non-rest entry's day
    e_day: List[int] = []
    e_pace: List[float] = []
    for e in entries:
        i = day_index(e.week_number, e.day_number)
        if not 0 <= i < n_days:
            continue
        a = e.prescribed_activity_type
        x = float(executed_load(a, e.actual_distance_mi, e.actual_rpe_reported,
                                e.actual_duration_min))
        load[i] += x
        if x > 0.0 and is_high_intensity(e.prescribed_rpe_target):
            high[i] += x
        if is_running(a):
            miles[i] += e.actual_distance_mi
        present[i] = True
        if a != "rest":
            adherence[i] = float(e.adherence_score)
            if e.prescribed_duration_min > 0.0:
                share[i] = float(e.actual_duration_min) / float(e.prescribed_duration_min)
        if (is_running(a) and ZONE_OF_ACTIVITY[a] == "E" and e.adherence_status in ("full", "partial")
                and e.actual_distance_mi > 0.0 and e.actual_duration_min > 0.0):
            e_day.append(i)
            e_pace.append(float(np.log(e.actual_duration_min / e.actual_distance_mi)))
    missed = (~present).astype(float)
    return DailySeries(load, high, miles, missed, np.array(e_day, dtype=int), np.array(e_pace, dtype=float),
                       adherence, share)


def _window(x: np.ndarray, d: int, width: int) -> np.ndarray:
    return x[max(0, d - width):d]


def _lags(x: np.ndarray, d: int, n: int) -> np.ndarray:
    """x on days d - n to d - 1, oldest first, 0.0 before day 0."""
    out = np.zeros(n)
    seg = _window(x, d, n)
    out[n - seg.size:] = seg
    return out


def features_at(series: DailySeries, d: int) -> ParityFeatures:
    """The parity features at the start of day index d, from days before d only."""
    if d < 0:
        raise ValueError("day index must be non-negative")
    load7, load28 = _window(series.load, d, 7), _window(series.load, d, 28)

    rest_days = np.flatnonzero(series.load[:d] <= 0.0)
    last_rest = rest_days[-1] if rest_days.size else -1          # pre-log reads as rest
    high_days = np.flatnonzero(series.high_load[:d] > 0.0)
    since_high = d - high_days[-1] if high_days.size else DAYS_SINCE_CAP

    n7, n28 = min(d, 7), min(d, 28)
    mi7, mi28 = _window(series.running_mi, d, 7).sum(), _window(series.running_mi, d, 28).sum()
    trend = (mi7 / n7) / (mi28 / n28) if n7 and mi28 > 0.0 else 1.0

    total28 = load28.sum()
    # The logged-pace change. Both windows read days before d only.
    in_recent = (series.e_run_day >= d - PACE_WINDOW_D) & (series.e_run_day < d)
    in_first = series.e_run_day < min(PACE_WINDOW_D, d)
    recent = series.e_run_log_pace[in_recent]
    first = series.e_run_log_pace[in_first]
    pace_change = float(np.median(recent) - np.median(first)) if recent.size and first.size else 0.0
    # 1.0 when either set is empty or the two
    # sets are the same runs, else 0.0. It reads the runs' days (the masks), never their pace.
    no_pace_info = float(not (in_recent.any() and in_first.any()) or bool(np.array_equal(in_recent, in_first)))
    return ParityFeatures(
        load_7d=float(load7.sum()),
        load_28d=float(total28),
        days_since_rest=float(min(d - last_rest, DAYS_SINCE_CAP)),
        days_since_high=float(min(since_high, DAYS_SINCE_CAP)),
        volume_trend=float(trend),
        missed_14d=float(_window(series.missed, d, 14).sum()),
        high_share_28d=float(_window(series.high_load, d, 28).sum() / total28) if total28 > 0 else 0.0,
        pace_change_14d=pace_change,
        no_pace_info_14d=no_pace_info,
        adherence_lags=tuple(float(v) for v in _lags(series.adherence, d, ADHERENCE_LAGS_D)),
        adherence_lags_early=tuple(float(v) for v in _lags(series.adherence, d, ADHERENCE_LAGS_D
                                                           + ADHERENCE_EARLY_LAGS_D)[:ADHERENCE_EARLY_LAGS_D]),
        load_lags=tuple(float(v) for v in _lags(series.load, d, LOAD_LAGS_D)),
        high_lags=tuple(float(v) for v in _lags(series.high_load, d, HIGH_LAGS_D)),
        miles_lags=tuple(float(v) for v in _lags(series.running_mi, d, MILES_LAGS_D)),
        missed_lags=tuple(float(v) for v in _lags(series.missed, d, MISSED_LAGS_D)),
        ewma=_ewma(series, d),
        busso=_busso(series, d),
        share_lags=tuple(float(v) for v in _lags(series.share, d, SHARE_LAGS_D)),
    )


def _ewma(series: DailySeries, d: int) -> Tuple[float, ...]:
    """The ewma group at the start of day d, L's expression in
    tools/sufficiency_test.py (log_features), on days before d only: per time constant, load then high load."""
    i = np.arange(d)
    load, high = series.load[:d], series.high_load[:d]
    out: List[float] = []
    for tau in EWMA_TAUS_D:
        w = np.exp(-(d - i) / tau)
        out += [float(load @ w), float(high @ w)]
    return tuple(out)


def _busso(series: DailySeries, d: int) -> Tuple[float, ...]:
    """The busso group at the start of day d, L's expression in
    tools/sufficiency_test.py (log_features), on days before d only."""
    i = np.arange(d)
    load = series.load[:d]
    out: List[float] = []
    for tau3 in BUSSO_TAU3_D:
        r = np.zeros(d)
        acc, decay = 0.0, np.exp(-1.0 / tau3)
        for j in range(d):
            acc = acc * decay + load[j]
            r[j] = acc
        for tau in BUSSO_TAUS_D:
            out.append(float((load * r) @ np.exp(-(d - i) / tau)))
    return tuple(out)


def parity_features(entries: Sequence[LogEntry], week_number: int,
                    day_number: int = 1) -> ParityFeatures:
    """The parity features for a runner at the start of (week, day), from their log."""
    d = day_index(week_number, day_number)
    return features_at(daily_series(entries, d), d)


# ---------------------------------------------------------------------------
# The arms' one entry point
# ---------------------------------------------------------------------------

N_PARITY_FEATURES = len(FEATURE_NAMES)


def parity_vector(entries: Sequence[LogEntry], week_number: int, day_number: int) -> np.ndarray:
    """
    The parity features (the nine, then the adherence group, then
    the 56 earlier adherence lags
    (days d - 84 to d - 29), 84 daily load lags, 84 daily high-load lags,
    28 daily running-miles lags, 84 daily missed-day lags, 22
    exponentially decayed loads, 9 Busso-type terms, 84 daily share-of-
    plan-done lags) as one
    float array, in FEATURE_NAMES order: the
    one call every arm makes, once per training row and once per selection.

    A training row passes its week's read day, (week, 1); a selection passes pool_read_day(candidates), the same
    day. Only entries dated before that day are read
    (daily_series drops the rest), so a caller may pass a runner's whole log.
    """
    return parity_features(entries, week_number, day_number).as_array()


def pool_read_day(candidates: Sequence[Mapping]) -> Tuple[int, int]:
    """
    The read day of a selection, (week, 1): the morning the week's pick is
    made. The pool's candidates must all carry one week_number; anything else
    raises, so a pool spanning two weeks is never read at either.
    """
    weeks = {int(c["week_number"]) for c in candidates}
    if len(weeks) != 1:
        raise ValueError(f"a selection pool must carry exactly one week_number; got {sorted(weeks)}")
    return weeks.pop(), 1
