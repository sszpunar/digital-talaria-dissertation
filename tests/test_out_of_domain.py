"""
The out-of-domain recomputation (src/evaluation/out_of_domain.py): F and A re-picked on the reduced runners,
then the gap and its interval, per member, beside the main result and never replacing it; both cohorts, each
by the declared cut-offs on the cohort it leaves; the confirmatory set found from its starting profiles only, at its
generation.

T1  remove_runners: the named ids leave every arm at every seed pair on the named cohort and nowhere else; runner
    order and pairing kept; an id not in the cohort is refused; a cohort left empty is refused.
T2  The empty removal: the sensitivity's figures equal estimate_member and bootstrap_member with
    require_filed_sizes=False on the same records, exactly.
T3  The same runners leave every arm (a property over random fixtures: the kept values are the original values at
    the kept runners, for every arm and seed pair).
T4  The primary is untouched, and the sensitivity's result is its own type, carrying the "beside the primary, never
    replacing it" label.
T5  Re-selection: where removing runners changes the study ranking, the sensitivity's F or A differs from the
    primary's, on both the point estimate and the bootstrap (step (3) of the bootstrap on the reduced cohort).
T6  The set rule: cohort_set on an arm's cut-off record equals xgb_fixed_recommender.out_of_domain_runners on
    constructed profiles; a runner exactly at the cut-off is not outside (strict ">").
T7  The hash form: newline-joined sorted ids with a trailing newline, sha256; on the 62 ids below it gives
    3cb77246....
T8  The cohort label: a set computed on one cohort is refused when removed from another, and a set of another
    world is refused.
T9  The confirmatory set is found from starting profiles only: anything but a RunnerProfile is refused, and a
    set is labeled with the cohort it was computed on.
T10 A cut-off record, as tools/domain_cutoffs.py writes it, reads back as the same record (JSON), and gives the same set;
    a record whose inputs are supplied (the TFN family's) is refused without them.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pytest

from src.evaluation import estimand as E

from src.evaluation import out_of_domain as OOD

ARMS = ("a1", "a2", "fx", "fy")
CLASSES = E.ClassLists(fixed=("fx", "fy"), adaptive=("a1", "a2"))
MEMBER = "C300-turnover"

# The 62 ids: the union over the five seeds of the xgb-fixed turnover out-of-domain runners.
CUTOFF_IDS = (
    "r00004 r00011 r00038 r00052 r00068 r00098 r00242 r00276 r00303 r00334 r00627 r00680 r00719 r00734 r00809 "
    "r00908 r00917 r00948 r01012 r01173 r01243 r01302 r01304 r01384 r01403 r01450 r01481 r01546 r01577 r01691 "
    "r01764 r01853 r01919 r01982 r01994 r02000 r02018 r02031 r02053 r02062 r02087 r02089 r02160 r02315 r02382 "
    "r02397 r02442 r02505 r02566 r02628 r02651 r02730 r02751 r02756 r02775 r02801 r02809 r02812 r02821 r02841 "
    "r02889 r02962").split()


def _cohort(name, ids, rng, arms=ARMS, perf=None):
    n = len(ids)
    p = rng.uniform(0.92, 1.12, size=(len(arms), len(E.SEED_PAIRS), n)) if perf is None else perf
    return E.CohortRecords(cohort=name, arms=tuple(arms), runner_ids=tuple(ids), performance=p,
                           floored_raceday=np.zeros_like(p, dtype=bool), min_start_of_day=p.copy(),
                           vdot0=rng.uniform(38.0, 62.0, size=n))


def _records(seed=0, ns=30, nc=34, member=MEMBER):
    rng = np.random.default_rng(seed)
    study = _cohort("study", [f"r{i:05d}" for i in range(ns)], rng)
    conf = _cohort("confirmatory", [f"r{2000000 + i:07d}" for i in range(nc)], rng)
    return E.MemberRecords(member=member, study=study, confirmatory=conf)


def _set(cohort, ids, world="turnover", arms=("fx",)):
    return OOD.OutOfDomainSet.of(cohort=cohort, world=world, ids=ids, arms=arms)


# ---------------------------------------------------------------------------------------------------- T1
def test_remove_runners_leaves_the_named_ids_on_the_named_cohort_only():
    r = _records()
    gone = ["r00003", "r00017", "r00029"]
    out = OOD.remove_runners(r, study=_set("study", gone))
    keep = [i for i, rid in enumerate(r.study.runner_ids) if rid not in gone]
    assert out.study.runner_ids == tuple(r.study.runner_ids[i] for i in keep)       # order kept
    for name in ("performance", "floored_raceday", "min_start_of_day"):
        assert np.array_equal(getattr(out.study, name), getattr(r.study, name)[:, :, keep])
    assert np.array_equal(out.study.vdot0, r.study.vdot0[keep])
    assert out.confirmatory is r.confirmatory                                       # nowhere else
    assert out.study.arms == r.study.arms and out.member == r.member
    with pytest.raises(OOD.RemovalRefused, match="not in the study cohort"):
        OOD.remove_runners(r, study=_set("study", ["r09999"]))
    with pytest.raises(OOD.RemovalRefused, match="empty"):
        OOD.remove_runners(r, study=_set("study", list(r.study.runner_ids)))
    c = OOD.remove_runners(r, confirmatory=_set("confirmatory", ["r2000000"]))
    assert c.study is r.study and c.confirmatory.n_runners == r.confirmatory.n_runners - 1


# ---------------------------------------------------------------------------------------------------- T2
def _same_estimate(a, b):
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        assert x == y, f.name


def _same_replicates(a, b):
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), f.name
        else:
            assert x == y, f.name


def test_the_empty_removal_equals_the_estimand_exactly():
    r = _records(1)
    s = OOD.sensitivity_member(r, CLASSES, study=_set("study", []), confirmatory=_set("confirmatory", []), B=60)
    _same_estimate(s.estimate, E.estimate_member(r, CLASSES, require_filed_sizes=False))
    _same_replicates(s.replicates, E.bootstrap_member(r, CLASSES, B=60, require_filed_sizes=False))
    assert s.delta_interval == E.percentile_interval(s.replicates.delta)
    assert s.alpha_interval == E.percentile_interval(s.replicates.alpha)
    assert (s.n_study, s.n_confirmatory) == (30, 34)


# ---------------------------------------------------------------------------------------------------- T3
@pytest.mark.parametrize("seed", range(6))
def test_the_same_runners_leave_every_arm(seed):
    rng = np.random.default_rng(100 + seed)
    r = _records(seed, ns=int(rng.integers(5, 40)), nc=int(rng.integers(5, 40)))
    gs = sorted(rng.choice(r.study.runner_ids, size=int(rng.integers(0, r.study.n_runners)), replace=False))
    gc = sorted(rng.choice(r.confirmatory.runner_ids, size=int(rng.integers(0, r.confirmatory.n_runners)),
                           replace=False))
    out = OOD.remove_runners(r, study=_set("study", gs), confirmatory=_set("confirmatory", gc))
    for before, after, gone in ((r.study, out.study, gs), (r.confirmatory, out.confirmatory, gc)):
        assert set(after.runner_ids) == set(before.runner_ids) - set(gone)
        idx = [before.runner_ids.index(x) for x in after.runner_ids]
        for a in range(len(ARMS)):
            for k in range(len(E.SEED_PAIRS)):
                assert np.array_equal(after.performance[a, k], before.performance[a, k, idx])
                assert np.array_equal(after.min_start_of_day[a, k], before.min_start_of_day[a, k, idx])


# ---------------------------------------------------------------------------------------------------- T4
def test_the_primary_is_untouched_and_the_result_is_labeled_beside_it():
    r = _records(2)
    before = E.estimate_member(r, CLASSES, require_filed_sizes=False)
    snap = (r.study.performance.copy(), r.confirmatory.performance.copy(), r.study.runner_ids)
    s = OOD.sensitivity_member(r, CLASSES, study=_set("study", ["r00001", "r00002"]),
                               confirmatory=_set("confirmatory", ["r2000005"]), B=40)
    after = E.estimate_member(r, CLASSES, require_filed_sizes=False)
    _same_estimate(before, after)
    assert np.array_equal(snap[0], r.study.performance) and np.array_equal(snap[1], r.confirmatory.performance)
    assert snap[2] == r.study.runner_ids
    assert type(s) is OOD.OutOfDomainSensitivity and not isinstance(s, E.MemberEstimate)
    assert "beside the primary" in s.label and "never replacing it" in s.label
    assert s.member == MEMBER and s.study_set.ids == ("r00001", "r00002")
    assert s.confirmatory_set.ids == ("r2000005",) and (s.n_study, s.n_confirmatory) == (28, 33)


# ---------------------------------------------------------------------------------------------------- T5
def test_f_and_a_are_re_selected_on_the_reduced_runners():
    rng = np.random.default_rng(5)
    ids = [f"r{i:05d}" for i in range(20)]
    perf = np.full((len(ARMS), len(E.SEED_PAIRS), 20), 1.00)
    perf[ARMS.index("a2")] = 1.01                     # a2 faster than a1 on most runners
    perf[ARMS.index("a1"), :, :3] = 1.30              # a1 much faster on three runners only: a1 wins overall
    perf[ARMS.index("fx")] = 0.99
    perf[ARMS.index("fy")] = 0.98
    study = _cohort("study", ids, rng, perf=perf)
    conf = _cohort("confirmatory", [f"r{2000000 + i:07d}" for i in range(12)], rng)
    r = E.MemberRecords(member=MEMBER, study=study, confirmatory=conf)
    primary = E.estimate_member(r, CLASSES, require_filed_sizes=False)
    assert primary.adaptive_best == "a1"
    s = OOD.sensitivity_member(r, CLASSES, study=_set("study", ids[:3]), confirmatory=_set("confirmatory", []), B=30)
    assert s.estimate.adaptive_best == "a2" and s.estimate.adaptive_best != primary.adaptive_best
    want = E.bootstrap_member(OOD.remove_runners(r, study=_set("study", ids[:3])), CLASSES, B=30,
                              require_filed_sizes=False)
    assert list(s.replicates.adaptive_best) == list(want.adaptive_best)
    assert set(s.replicates.adaptive_best) == {"a2"}                        # re-selected in every resample


# ---------------------------------------------------------------------------------------------------- T6
def _xgb_fixed_cutoff(train_profiles):
    from src.models.xgb import xgb_fixed_recommender as xf
    from src.models.xgb import xgb_recommender as xr
    X = np.stack([xr._runner_features(p) for p in train_profiles]).astype(np.float32)
    X = np.hstack([X, np.zeros((len(X), 5), np.float32)])                   # plan columns, never read
    return xf, xf.out_of_domain_cutoff(X)


def test_cohort_set_is_the_arms_own_rule_and_strict(test_cohort):
    xf, c = _xgb_fixed_cutoff(test_cohort[:25])
    ev = test_cohort[25:400]
    rec = OOD.CutoffRecord.from_xgb_fixed(arm="xgb-fixed", seed=42, cutoff=c)
    got = OOD.cohort_set(ev, [rec], cohort="confirmatory", world="turnover")
    want = xf.out_of_domain_runners(ev, c)
    assert list(got.ids) == want and len(want) > 0 and got.arms == ("xgb-fixed",)
    # strict: a cut-off equal to a runner's own largest pseudo-|z| leaves that runner inside
    z = OOD.largest_z(ev, rec)
    j = int(np.argmax(z))
    at = dataclasses.replace(rec, cutoff=float(z[j]))
    inside = OOD.cohort_set(ev, [at], cohort="confirmatory", world="turnover")
    assert ev[j].runner_id not in inside.ids
    assert list(inside.ids) == xf.out_of_domain_runners(ev, {**c, "cutoff": z[j]})
    # the union over arms (two records: the same arm's at two seeds)
    _, c2 = _xgb_fixed_cutoff(test_cohort[400:420])
    rec2 = OOD.CutoffRecord.from_xgb_fixed(arm="xgb-fixed", seed=1042, cutoff=c2)
    both = OOD.cohort_set(ev, [rec, rec2], cohort="confirmatory", world="turnover")
    assert set(both.ids) == set(want) | set(xf.out_of_domain_runners(ev, c2))


# ---------------------------------------------------------------------------------------------------- T7
def test_the_hash_is_the_filed_form():
    assert len(CUTOFF_IDS) == 62
    s = _set("study", list(reversed(CUTOFF_IDS)))
    assert s.ids == tuple(sorted(CUTOFF_IDS))
    assert s.sha256 == hashlib.sha256(("\n".join(sorted(CUTOFF_IDS)) + "\n").encode()).hexdigest()
    assert s.sha256.startswith("3cb77246")
    assert OOD.ids_sha256(CUTOFF_IDS) == s.sha256
    assert hashlib.sha256(",".join(sorted(CUTOFF_IDS)).encode()).hexdigest().startswith("bf1dab6e")  # the other form


# ---------------------------------------------------------------------------------------------------- T8
def test_a_set_is_removed_only_from_its_own_cohort_and_world():
    r = _records(3)
    with pytest.raises(OOD.RemovalRefused, match="computed on the study cohort"):
        OOD.remove_runners(r, confirmatory=_set("study", ["r2000001"]))
    with pytest.raises(OOD.RemovalRefused, match="computed on the confirmatory cohort"):
        OOD.remove_runners(r, study=_set("confirmatory", ["r00001"]))
    with pytest.raises(OOD.RemovalRefused, match="world"):
        OOD.remove_runners(r, study=_set("study", ["r00001"], world="monotone"))
    with pytest.raises(ValueError):
        _set("training", ["r00001"])


# ---------------------------------------------------------------------------------------------------- T9
def test_the_confirmatory_set_reads_starting_profiles_only(test_cohort):
    _, c = _xgb_fixed_cutoff(test_cohort[:25])
    rec = OOD.CutoffRecord.from_xgb_fixed(arm="xgb-fixed", seed=42, cutoff=c)
    ev = test_cohort[25:60]
    s = OOD.cohort_set(ev, [rec], cohort="confirmatory", world="monotone")
    assert s.cohort == "confirmatory" and s.world == "monotone"
    with pytest.raises(TypeError, match="starting profiles"):
        OOD.cohort_set([{"runner_id": "r2000000", "raceday_performance": 1.0}], [rec], cohort="confirmatory",
                       world="turnover")
    rows = [E.RunnerRow(runner_id="r2000000", raceday_performance=1.0, floored_raceday=False,
                        min_start_of_day_performance=1.0, vdot0=50.0)]
    with pytest.raises(TypeError, match="starting profiles"):
        OOD.cohort_set(rows, [rec], cohort="confirmatory", world="turnover")
    with pytest.raises(ValueError, match="cohort"):
        OOD.cohort_set(ev, [rec], cohort="practice", world="turnover")


# ---------------------------------------------------------------------------------------------------- T10
def test_a_filed_record_reads_back_as_the_same_record(test_cohort):
    import json
    _, c = _xgb_fixed_cutoff(test_cohort[:25])
    rec = OOD.CutoffRecord.from_xgb_fixed(arm="xgb-fixed", seed=42, cutoff=c)
    back = OOD.CutoffRecord.from_dict(json.loads(json.dumps(rec.as_dict())))
    assert back == rec
    ev = test_cohort[25:300]
    assert OOD.cohort_set(ev, [back], cohort="study", world="turnover") == \
        OOD.cohort_set(ev, [rec], cohort="study", world="turnover")
    sup = dataclasses.replace(rec, extractor="supplied", arm="TFN-noG")
    with pytest.raises(ValueError, match="supply them"):
        OOD.cohort_set(ev, [sup], cohort="study", world="turnover")
    X = np.stack([OOD.EXTRACTORS["xgb_runner_features"](p) for p in ev])
    got = OOD.cohort_set(ev, [sup], cohort="study", world="turnover", static_inputs={("TFN-noG", 42): X})
    assert got.ids == OOD.cohort_set(ev, [rec], cohort="study", world="turnover").ids
