"""
headroom.py
-----------
Digital Talaria - the headroom share and the oracle gap G*. Descriptive only: nothing here enters F, A or the gap.

The specification
- Headroom share: (arm - floor rung) / (ceiling rung - floor rung), on the rungs' 300-runner subsample; per arm, per
  member, per cohort, descriptive, with the estimand's resampling (no re-selection).
- The oracle gap G* = pace(rung 2) - pace(rung 3).
- The share is taken against both ceilings, labeled; G* carries the main result's interval, "about zero" meaning the
  interval includes zero with no threshold; a caveat stands beside every share, nothing is clipped, every share is
  descriptive.
- The estimand's `load_member` cannot read these files (it requires both cohorts and the same runners in every arm's
  file), so this module reads the floor's, the rungs' and the arms' study files on the 300 ids itself.

Readings
- P-bar per label: the plain mean, over the five seed pairs and the 300 runners, of race-day pace with the estimand's
  floor (`estimand.pace_table`, `estimand.arm_means` with every count 1). The floor rung is `type_blind`'s own study
  files (rung 1, as built); an arm's rows are its full-cohort study files restricted to the 300 ids; a rung's files
  hold exactly the 300 ids. Every file is read and checked by `estimand.read_runner_file`, and the paired table is
  assembled by `estimand._assemble` (one VDOT0 per runner, the same runners in every file).
- Lower pace is better: share = (P_arm - P_floor) / (P_ceiling - P_floor) is 0 at the floor and 1 at the ceiling;
  undefined (None) where the denominator is 0; never clipped.
- The interval on the subsample: from `default_rng([9312, member index])`, B resamples (2,000), each in this order:
  (1) the five seed pairs drawn with replacement, (2) the 300 runners drawn with replacement, the same draws for every
  label (paired); the 2.5th and 97.5th percentiles by numpy's "linear" method (`estimand.percentile_interval`). The
  estimand interval's later steps re-select F and A and draw the confirmatory runners: nothing here is selected and
  the rungs have no confirmatory files, so those steps are not taken. Each share's interval is the same resamples'
  share; it is undefined if any resample's denominator is 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from src.evaluation import estimand as E
from src.simulation import reference_rungs as RR

COHORT = "study"
CAVEAT = ("descriptive: a low share may come from missing information, from the plan-makers' "
          "training on completion rather than race day, or both, and the study cannot tell which; rungs 2 and 3 are "
          "approximate (coordinate search, K = 8 estimates), so a share above 1 or below 0, or a negative G*, is "
          "reported as computed and never clipped; no share bears on the gap")


@dataclass(frozen=True)
class HeadroomRecords:
    """Race-day pace, s/mi, indexed [label, seed pair, runner (sorted runner_id)]; labels: the floor,
    the two rungs, then the arms."""
    member: str
    labels: Tuple[str, ...]
    runner_ids: Tuple[str, ...]
    pace: np.ndarray


@dataclass(frozen=True)
class Share:
    arm: str
    ceiling: str
    value: Optional[float]
    interval: Optional[Tuple[float, float]]
    descriptive: bool = True
    caveat: str = CAVEAT


@dataclass(frozen=True)
class Headroom:
    member: str
    labels: Tuple[str, ...]
    means: Mapping[str, float]
    shares: Mapping[Tuple[str, str], Share]
    g_star: float
    g_star_interval: Tuple[float, float]
    g_star_about_zero: bool
    B: int
    caveat: str = CAVEAT


def share(arm: float, floor: float, ceiling: float) -> Optional[float]:
    """(arm - floor) / (ceiling - floor); None where the denominator is 0; never clipped."""
    den = ceiling - floor
    return None if den == 0 else (arm - floor) / den


def _read(directory: Path, label: str, member: str, pair: Tuple[int, int]) -> E.RunnerFile:
    path = directory / E.runner_file_name(label, member, COHORT, pair)
    if not path.is_file():
        raise E.RecordRefused(f"missing {path.name}: the headroom share and G* need the floor's, both rungs' and each arm's study "
                              f"files at the five seed pairs")
    return E.read_runner_file(path, member=member, cohort=COHORT, arm=label, seed_pair=pair)


def load_headroom(directory: Union[str, Path], *, member: str, arms: Iterable[str],
                  subsample_ids: Optional[Sequence[str]] = None) -> HeadroomRecords:
    """The paired pace table on the rungs' 300 runners. `subsample_ids` None: the subsample rule on the floor's study runners
    (reference_rungs.subsample_ids); given, it must be 300 distinct ids (constructed files)."""
    E.member_index(member)
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or set(arms) & (set(RR.RUNGS) | {RR.FLOOR}):
        raise E.RecordRefused(f"the arms are distinct labels other than the floor and the rungs, got {arms}")
    directory = Path(directory)
    floor_files = {pair: _read(directory, RR.FLOOR, member, pair) for pair in E.SEED_PAIRS}
    if subsample_ids is None:
        try:
            ids = RR.subsample_ids([r.runner_id for r in floor_files[E.SEED_PAIRS[0]].rows])
        except RR.NotTheSubsample as exc:
            raise E.RecordRefused(f"the floor's study file does not give the declared subsample: {exc}") from exc
    else:
        ids = tuple(sorted(subsample_ids))
        if len(ids) != RR.SUBSAMPLE_SIZE or len(set(ids)) != len(ids):
            raise E.RecordRefused(f"the rungs' subsample is {RR.SUBSAMPLE_SIZE} distinct runners, got {len(ids)} ids, "
                                  f"{len(set(ids))} distinct")
    labels = (RR.FLOOR,) + RR.RUNGS + arms
    files = []
    for label in labels:
        for pair in E.SEED_PAIRS:
            rf = floor_files[pair] if label == RR.FLOOR else _read(directory, label, member, pair)
            rows = {r.runner_id: r for r in rf.rows}
            if label in RR.RUNGS and set(rows) != set(ids):
                raise E.RecordRefused(f"{label} at {pair}: a rung's file holds the {len(ids)} subsample runners "
                                      f"exactly, not {len(rows)} others")
            missing = [rid for rid in ids if rid not in rows]
            if missing:
                raise E.RecordRefused(f"{label} at {pair}: {len(missing)} subsample runner(s) missing, e.g. "
                                      f"{missing[:3]}")
            files.append(E.RunnerFile(arm=label, member=member, cohort=COHORT, seed_pair=pair,
                                      rows=tuple(rows[rid] for rid in ids)))
    cohort = E._assemble(files, COHORT, labels)     # paired: the same runners and one VDOT0 per runner in every file
    return HeadroomRecords(member=member, labels=labels, runner_ids=cohort.runner_ids, pace=E.pace_table(cohort))


def headroom_member(directory: Union[str, Path], *, member: str, arms: Iterable[str],
                    subsample_ids: Optional[Sequence[str]] = None, B: int = E.BOOTSTRAP_B) -> Headroom:
    """The headroom share per arm and per ceiling (both, labeled), and G*, each with the estimand's resampling on the subsample."""
    rec = load_headroom(directory, member=member, arms=arms, subsample_ids=subsample_ids)
    n_seed, n = len(E.SEED_PAIRS), len(rec.runner_ids)
    idx = {label: i for i, label in enumerate(rec.labels)}
    means = E.arm_means(rec.pace, np.ones(n_seed), np.ones(n))
    m = {label: float(means[i]) for label, i in idx.items()}
    rng = np.random.default_rng([E.BOOTSTRAP_ROOT, E.member_index(member)])
    reps = np.empty((B, len(rec.labels)))
    for b in range(B):
        s = rng.integers(0, n_seed, size=n_seed)                       # seed pairs
        r = rng.integers(0, n, size=n)                                 # runners
        reps[b] = E.arm_means(rec.pace, E.counts(s, n_seed), E.counts(r, n))
    f = idx[RR.FLOOR]
    shares: Dict[Tuple[str, str], Share] = {}
    for arm in rec.labels[1 + len(RR.RUNGS):]:
        for ceiling in RR.RUNGS:
            den = reps[:, idx[ceiling]] - reps[:, f]
            interval = None if np.any(den == 0) else E.percentile_interval((reps[:, idx[arm]] - reps[:, f]) / den)
            shares[(arm, ceiling)] = Share(arm=arm, ceiling=ceiling, value=share(m[arm], m[RR.FLOOR], m[ceiling]),
                                           interval=interval)
    g_reps = reps[:, idx[RR.OPEN]] - reps[:, idx[RR.CLOSED]]
    lo, hi = E.percentile_interval(g_reps)
    return Headroom(member=member, labels=rec.labels, means=m, shares=shares, g_star=m[RR.OPEN] - m[RR.CLOSED],
                    g_star_interval=(lo, hi), g_star_about_zero=bool(lo <= 0.0 <= hi), B=B)
