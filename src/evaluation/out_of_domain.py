"""
out_of_domain.py
----------------
Digital Talaria - the out-of-domain recomputation.

  - Per member, the whole estimand is recomputed on the reduced runners: F and A re-picked on the reduced study
    cohort, Delta and alpha scored on the reduced confirmatory cohort, and the interval with re-selection on both
    reduced cohorts (B = 2,000, default_rng([9312, member index]), the reduced sizes in place of 2,952 and 3,000).
    The floor counts are the reduced cohorts'. The result is its own type, labeled "beside the primary result,
    never replacing it", and never enters the headline;
  - the out-of-domain runners are removed from both cohorts, each set found by the declared cut-offs on the cohort
    it leaves (OutOfDomainSet carries the cohort it was computed on, and remove_runners refuses it on the other);
  - the confirmatory cohort's set is found from its starting profiles only (cohort_set reads RunnerProfile objects
    and nothing else), at its generation, by cut-offs fixed beforehand.

Definition: the estimand recomputed without the evaluation runners outside any learned arm's training domain on
static inputs, outside meaning some input's standardized value beyond that arm's own training-row maximum, so the
threshold is set by the data; the same runners are removed from every arm, on both sides of the gap; reported beside
the primary result, never replacing it. Each arm's cut-off is its training rows' maximum |z| over its runner-side
inputs, history-built ones included, plan inputs excluded; outside is strictly greater
(xgb_fixed_recommender.out_of_domain_runners).

The cut-off records themselves (each arm, each training seed, on the frozen tree's training logs) are made by a
separate tool, which this module does not run: CutoffRecord is the form they take. The set's hash is the sha256 of
the sorted ids newline-joined with a trailing newline.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.evaluation import estimand as E

LABEL = ("the out-of-domain recomputation: the estimand recomputed without the runners outside "
         "any learned arm's training domain on static inputs; reported beside the primary result, never replacing it")
COHORTS = E.COHORTS                                    # ("study", "confirmatory")
WORLDS = ("turnover", "monotone")


class RemovalRefused(ValueError):
    """A removal the record does not allow: a set of another cohort or world, an id not in the cohort, a cohort left
    empty."""


def ids_sha256(ids: Iterable[str]) -> str:
    """The set's hash form: sha256 of the sorted ids, newline-joined, with a trailing newline."""
    s = sorted(set(str(i) for i in ids))
    return hashlib.sha256(("\n".join(s) + "\n").encode("utf-8")).hexdigest() if s else hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True)
class OutOfDomainSet:
    """One cohort's out-of-domain runners, labeled with the cohort and world it was computed on, its ids
    sorted, their hash, and the arms whose cut-off put any runner outside."""
    cohort: str
    world: str
    ids: Tuple[str, ...]
    sha256: str
    arms: Tuple[str, ...]

    def __post_init__(self) -> None:
        if self.cohort not in COHORTS:
            raise ValueError(f"cohort must be one of {COHORTS}, not {self.cohort!r}")
        if self.world not in WORLDS:
            raise ValueError(f"world must be one of {WORLDS}, not {self.world!r}")
        if tuple(sorted(set(self.ids))) != tuple(self.ids):
            raise ValueError("ids must be sorted and distinct")
        if self.sha256 != ids_sha256(self.ids):
            raise ValueError("sha256 is not the ids' hash in the declared form")

    @classmethod
    def of(cls, *, cohort: str, world: str, ids: Iterable[str], arms: Iterable[str] = ()) -> "OutOfDomainSet":
        s = tuple(sorted(set(str(i) for i in ids)))
        return cls(cohort=cohort, world=world, ids=s, sha256=ids_sha256(s), arms=tuple(sorted(set(arms))))


# ---------------------------------------------------------------------------
# Removing the set
# ---------------------------------------------------------------------------

def _remove(c: E.CohortRecords, s: OutOfDomainSet) -> E.CohortRecords:
    if s.cohort != c.cohort:
        raise RemovalRefused(f"a set computed on the {s.cohort} cohort is not removed from the {c.cohort} cohort "
                             "(each set is found on the cohort it leaves)")
    present = set(c.runner_ids)
    missing = [i for i in s.ids if i not in present]
    if missing:
        raise RemovalRefused(f"{len(missing)} id(s) not in the {c.cohort} cohort, e.g. {missing[:3]}")
    if not s.ids:
        return c
    gone = set(s.ids)
    keep = [i for i, rid in enumerate(c.runner_ids) if rid not in gone]
    if not keep:
        raise RemovalRefused(f"the removal would leave the {c.cohort} cohort empty")
    return dataclasses.replace(
        c, runner_ids=tuple(c.runner_ids[i] for i in keep), performance=c.performance[:, :, keep],
        floored_raceday=c.floored_raceday[:, :, keep], min_start_of_day=c.min_start_of_day[:, :, keep],
        vdot0=c.vdot0[keep])


def remove_runners(records: E.MemberRecords, *, study: Optional[OutOfDomainSet] = None,
                   confirmatory: Optional[OutOfDomainSet] = None) -> E.MemberRecords:
    """The member's records without the named runners, from every arm at every seed pair, on the cohort each set
    was computed on and nowhere else (the same runners are removed from every arm, on both sides of the gap).
    Runner order and pairing are kept (a slice on the runner axis). New arrays; the records given are not changed."""
    world = E.member_world_and_c(records.member)[0]
    out = {}
    for c, s in ((records.study, study), (records.confirmatory, confirmatory)):
        if s is not None and s.world != world:
            raise RemovalRefused(f"a set computed in the {s.world} world is not removed from {records.member}, of the "
                                 f"{world} world")
        out[c.cohort] = c if s is None else _remove(c, s)
    return E.MemberRecords(member=records.member, study=out["study"], confirmatory=out["confirmatory"])


# ---------------------------------------------------------------------------
# The recomputation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OutOfDomainSensitivity:
    """The recomputation for one member: the estimand and its interval (with re-selection) on the reduced
    cohorts. Its own type, never a MemberEstimate: it is reported beside the primary result, never replacing it."""
    member: str
    label: str
    study_set: OutOfDomainSet
    confirmatory_set: OutOfDomainSet
    n_study: int
    n_confirmatory: int
    estimate: E.MemberEstimate
    replicates: E.BootstrapReplicates
    delta_interval: Tuple[float, float]
    alpha_interval: Tuple[float, float]


def sensitivity_member(records: E.MemberRecords, classes: E.ClassLists, *, study: OutOfDomainSet,
                       confirmatory: OutOfDomainSet, B: int = E.BOOTSTRAP_B,
                       floor: float = E.PACE_FLOOR) -> OutOfDomainSensitivity:
    """Per member, remove each cohort's set, then run the estimand and its interval unchanged on what remains: F and A
    re-selected on the reduced study cohort, Delta and alpha on the reduced confirmatory cohort, the interval with
    re-selection, B resamples from default_rng([9312, member index]), the reduced sizes in place of the full ones."""
    reduced = remove_runners(records, study=study, confirmatory=confirmatory)
    est = E.estimate_member(reduced, classes, floor=floor, require_filed_sizes=False)
    rep = E.bootstrap_member(reduced, classes, B=B, floor=floor, require_filed_sizes=False)
    return OutOfDomainSensitivity(
        member=records.member, label=LABEL, study_set=study, confirmatory_set=confirmatory,
        n_study=reduced.study.n_runners, n_confirmatory=reduced.confirmatory.n_runners, estimate=est,
        replicates=rep, delta_interval=E.percentile_interval(rep.delta),
        alpha_interval=E.percentile_interval(rep.alpha))


# ---------------------------------------------------------------------------
# The set rule (cohort_set)
# ---------------------------------------------------------------------------

def _xgb_runner_features(profile) -> np.ndarray:
    from src.models.xgb import xgb_recommender as xr
    return np.asarray(xr._runner_features(profile))


def _logreg_runner_features(profile) -> np.ndarray:
    from src.models.logreg import logreg_recommender as lr
    return np.asarray(lr._runner_features(profile))


def _logreg_runner_features_f32(profile) -> np.ndarray:
    """As the interaction arm's candidate rows build it: float32 first."""
    return _logreg_runner_features(profile).astype(np.float32)


def _sequence_runner_features(profile) -> np.ndarray:
    from src.models.transformer import sequence_encoder as se
    return np.asarray(se._runner_feature_vector(profile))


def _two_tower_continuous(profile) -> np.ndarray:
    from src.models.two_tower import runner_tower as rt
    return np.asarray(rt.extract_continuous_features(profile))


# The arms' static (pre-simulation) runner inputs, read from a starting profile, by the name a CutoffRecord carries.
# Each is the function the arm's own rule reads (tools/domain_cutoffs.py checks each
# against the arm's own rows, exactly). An arm whose static inputs are not a function of the profile alone (the TFN
# family's graph columns come from its trained graph encoder) has none here: its record says "supplied" and its inputs
# are passed by the caller (cohort_set's static_inputs).
EXTRACTORS: Dict[str, Callable[[object], np.ndarray]] = {
    "xgb_runner_features": _xgb_runner_features,              # xgb, xgb-fixed
    "logreg_runner_features": _logreg_runner_features,        # logreg
    "logreg_runner_features_f32": _logreg_runner_features_f32,   # logreg-interaction
    "sequence_runner_features": _sequence_runner_features,    # sasrec, transformer
    "two_tower_continuous": _two_tower_continuous,            # two_tower
}


@dataclass(frozen=True)
class CutoffRecord:
    """One arm's cut-off at one training seed: its static columns' training mean and scale (pseudo-z; a zero-spread
    column is not live), the live mask, the cut-off (the training rows' maximum |z| over its runner-side
    inputs, history-built ones included), the dtype its inputs are read in, and how its static inputs are read."""
    arm: str
    seed: int
    mean: Tuple[float, ...]
    scale: Tuple[float, ...]
    live: Tuple[bool, ...]
    cutoff: float
    extractor: str              # a name in EXTRACTORS, or "supplied"
    input_dtype: str = "float64"

    def __post_init__(self) -> None:
        if not (len(self.mean) == len(self.scale) == len(self.live)):
            raise ValueError("mean, scale and live must have one entry per static column")
        if self.extractor != "supplied" and self.extractor not in EXTRACTORS:
            raise ValueError(f"unknown extractor {self.extractor!r}: one of {sorted(EXTRACTORS)} or 'supplied'")

    def as_dict(self) -> Dict[str, object]:
        """JSON's own types; floats as Python's repr gives them, so from_dict(as_dict()) is the same record."""
        return {"arm": self.arm, "seed": self.seed, "mean": list(self.mean), "scale": list(self.scale),
                "live": list(self.live), "cutoff": self.cutoff, "extractor": self.extractor,
                "input_dtype": self.input_dtype}

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "CutoffRecord":
        return cls(arm=str(d["arm"]), seed=int(d["seed"]), mean=tuple(float(x) for x in d["mean"]),
                   scale=tuple(float(x) for x in d["scale"]), live=tuple(bool(x) for x in d["live"]),
                   cutoff=float(d["cutoff"]), extractor=str(d["extractor"]), input_dtype=str(d["input_dtype"]))

    @classmethod
    def from_xgb_fixed(cls, *, arm: str, seed: int, cutoff: Mapping[str, np.ndarray]) -> "CutoffRecord":
        """From xgb_fixed_recommender.out_of_domain_cutoff's record (its 23 runner columns, read in float32)."""
        return cls(arm=arm, seed=int(seed), mean=tuple(np.asarray(cutoff["mean"]).tolist()),
                   scale=tuple(np.asarray(cutoff["scale"]).tolist()), live=tuple(bool(x) for x in cutoff["live"]),
                   cutoff=float(cutoff["cutoff"]), extractor="xgb_runner_features",
                   input_dtype=str(np.asarray(cutoff["mean"]).dtype))


def _check_profiles(profiles: Sequence) -> None:
    from src.data_gen.profile_generator import RunnerProfile
    bad = [p for p in profiles if not isinstance(p, RunnerProfile)]
    if bad:
        raise TypeError(f"the set is found from starting profiles (RunnerProfile) only, not "
                        f"{type(bad[0]).__name__}")


def _inputs(profiles: Sequence, rec: CutoffRecord,
            static_inputs: Optional[Mapping[Tuple[str, int], np.ndarray]]) -> np.ndarray:
    if static_inputs is not None and (rec.arm, rec.seed) in static_inputs:
        X = np.asarray(static_inputs[(rec.arm, rec.seed)])
        if X.shape != (len(profiles), len(rec.mean)):
            raise ValueError(f"{rec.arm} at seed {rec.seed}: supplied inputs of shape {X.shape}, not "
                             f"{(len(profiles), len(rec.mean))}")
        return X.astype(rec.input_dtype)
    if rec.extractor == "supplied":
        raise ValueError(f"{rec.arm} at seed {rec.seed}: its static inputs are not a function of the profile alone; "
                         "supply them (static_inputs)")
    f = EXTRACTORS[rec.extractor]
    return np.stack([f(p) for p in profiles], axis=0).astype(rec.input_dtype)


def largest_z(profiles: Sequence, rec: CutoffRecord,
              static_inputs: Optional[Mapping[Tuple[str, int], np.ndarray]] = None) -> np.ndarray:
    """Each runner's largest |z| over the record's live static columns, in the arm's own arithmetic
    (xgb_fixed_recommender.out_of_domain_runners': |(x - mean) x scale|, the record's dtypes)."""
    X = _inputs(profiles, rec, static_inputs)
    dt = np.dtype(rec.input_dtype)
    mean, scale = np.asarray(rec.mean, dtype=dt), np.asarray(rec.scale, dtype=dt)
    live = np.asarray(rec.live, dtype=bool)
    return np.abs((X - mean) * scale)[:, live].max(1)


def cohort_set(profiles: Sequence, records: Sequence[CutoffRecord], *, cohort: str, world: str,
               static_inputs: Optional[Mapping[Tuple[str, int], np.ndarray]] = None) -> OutOfDomainSet:
    """The cohort's out-of-domain set: the union over the records (every arm, every training seed: pooled)
    of the runners whose largest |z| is strictly above that record's cut-off. Reads starting profiles
    only, and the cut-off records, fixed before the cohort is read."""
    if cohort not in COHORTS:
        raise ValueError(f"cohort must be one of {COHORTS}, not {cohort!r}")
    profiles = list(profiles)
    _check_profiles(profiles)
    out, arms = set(), set()
    for rec in records:
        z = largest_z(profiles, rec, static_inputs)
        hit = {p.runner_id for p, m in zip(profiles, z) if m > rec.cutoff}
        if hit:
            arms.add(rec.arm)
        out |= hit
    return OutOfDomainSet.of(cohort=cohort, world=world, ids=out, arms=arms)
