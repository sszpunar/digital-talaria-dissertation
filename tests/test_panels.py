"""
The effort and safety panels, tests first.

Every item is per arm, per member, per cohort, descriptive, with the estimand's resampling (no re-selection), and
enters no selection. P4 and P5 read the detector's constant and operator, imported, not copied; the operator is the
detector's code, >=; P2 reads RPE_BY_ACTIVITY["easy_run"] at run time; P7 reads the plan-makers' view, at day 1 of
week w, week 1 never computable.

P1 to P10 are built; P5 is on the executed dose the physiology records (`tests/test_executed_dose.py`), with the
detector's constant and operator, its denominator ("Non-disrupted weeks 5 to 20 whose four-week baseline is above 0")
and its declared reading effect; P4's weeks whose four-week baseline is 0 leave its denominator, as P5's do. P10 is
built in src/evaluation/headroom.py, so `panels.NOT_BUILT` is empty. The constructed files carry the week's `executed_dose`, and each constructed member
holds one zero-baseline week for P4 and one for P5.

Sections: (A) constructed panel and race-day files, every numerator and denominator, per arm, per member, per
cohort; (B) the resampling, the estimand's draws with no re-selection; (C) the per-runner-week record built from a log;
(D) the detector's named operator and window, and the TFN gates' record; (E) every driver writes its panel file
(the drivers in `tests/test_race_day_file.py`).
"""

import dataclasses
import json
import math
import operator
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest

from src.data_gen import plan_catalog, training_load
from src.data_gen import parity_features as pf
from src.data_gen.performance_log import PerformanceLog, MARATHON_PHASE_SCHEDULE
from src.evaluation import estimand as E
from src.evaluation import panels as P
from src.models.tfn import anomaly_detector as ad
from src.models.tfn import contraindication_engine as ce
from src.simulation.week_context import week_context

ARMS = ("TFN", "TFN-noB", "logreg", "xgb")
GATE_RULES = (None, "ADHERENCE_CRASH", "UNKNOWN_INPUT", "OVERREACH_01")
N_RUNNERS = {"study": 4, "confirmatory": 3}


# ---------------------------------------------------------------------------
# (A) Constructed files
# ---------------------------------------------------------------------------

def _truth(member, seed=7):
    """Constructed values, [cohort][...]: every quantity a file carries, drawn from one stream so a test can
    recompute every figure by plain loops."""
    world, _ = E.member_world_and_c(member)
    rng = np.random.default_rng([seed, E.member_index(member)])
    out = {}
    for cohort, n in N_RUNNERS.items():
        ids = tuple(f"r{cohort[0]}{i:03d}" for i in range(n))
        A, S, R, W = len(ARMS), len(E.SEED_PAIRS), n, P.WEEKS
        load = np.round(rng.uniform(80.0, 420.0, (A, S, R, W)), 1)
        load[0, 0, 0, :5] = (100.0, 100.0, 100.0, 100.0, 140.0)  # an exact boundary week (w = 5) for TFN: 140 / 100
        nonrest = rng.integers(5, 7, (A, S, R, W))
        out[cohort] = dict(
            ids=ids,
            vdot0=np.round(rng.uniform(35.0, 60.0, R), 3),
            baseline=np.round(rng.uniform(15.0, 50.0, R), 2),
            w_star=np.round(rng.uniform(20.0, 55.0, R), 3) if world == "turnover" else None,
            disrupted=rng.random((S, R, W)) < 0.15,                # the same for every arm
            load=load,
            proposal=np.round(load * rng.uniform(0.9, 1.1, (A, S, R, W)), 1),
            nonrest=nonrest,
            high=np.minimum(rng.integers(0, 4, (A, S, R, W)), nonrest),
            gate=np.where(np.arange(A)[:, None, None, None] < 2,
                          rng.choice(np.array(GATE_RULES, dtype=object), (A, S, R, W), p=[0.6, 0.2, 0.1, 0.1]),
                          None),
            computable=np.concatenate([np.zeros((A, S, R, 1), bool), rng.random((A, S, R, W - 1)) < 0.8], axis=3),
            fired_draw=rng.random((A, S, R, W)) < 0.3,
            perf=np.where(rng.random((A, S, R)) < 0.15, 0.0, np.round(rng.uniform(0.2, 1.3, (A, S, R)), 3)),
            dip=np.round(rng.uniform(0.0, 0.3, (A, S, R)), 3),
        )
        t = out[cohort]
        t["fired"] = t["fired_draw"] & t["computable"]
        t["mins"] = np.where(rng.random((A, S, R)) < 0.2, 0.0, np.maximum(t["perf"] - t["dip"], 0.0))
        # The week's executed dose (P5), drawn after every draw above so those are unchanged.
        ex = np.round(load * rng.uniform(0.3, 1.2, (A, S, R, W)), 1)
        ex[0, 0, 0, :5] = (100.0, 100.0, 100.0, 100.0, 140.0)    # P5's exact boundary week (w = 5) for TFN
        t["disrupted"][0, 0, 4] = False                          # ... in a non-disrupted week
        ex[0, 1, 1, 2:6] = 0.0                                   # P5: week 7's baseline (weeks 3 to 6) is 0 ...
        t["disrupted"][1, 1, 6] = False                          # ... in a non-disrupted week, whose dose > 0
        t["disrupted"][1, 1, 10] = True                          # and week 11 of that cell is disrupted
        load[2, 1, 1, 0:4] = 0.0                                 # P4: week 5's baseline (weeks 1 to 4) is 0
        t["executed"] = ex
    return out


def _write_member(directory, member, truth=None):
    truth = truth or _truth(member)
    for cohort, t in truth.items():
        for a, arm in enumerate(ARMS):
            for s, pair in enumerate(E.SEED_PAIRS):
                race = tuple(E.RunnerRow(runner_id=rid, raceday_performance=float(t["perf"][a, s, r]),
                                         floored_raceday=bool(t["perf"][a, s, r] == 0.0),
                                         min_start_of_day_performance=float(min(t["mins"][a, s, r], t["perf"][a, s, r])),
                                         vdot0=float(t["vdot0"][r]))
                             for r, rid in enumerate(t["ids"]))
                E.write_runner_file(directory, E.RunnerFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                            rows=race))
                rows = tuple(P.PanelRow(
                    runner_id=rid, vdot0=float(t["vdot0"][r]), weekly_mileage_baseline_mi=float(t["baseline"][r]),
                    w_star=None if t["w_star"] is None else float(t["w_star"][r]),
                    weeks=tuple(P.RunnerWeek(
                        disrupted=bool(t["disrupted"][s, r, w]), prescribed_load=float(t["load"][a, s, r, w]),
                        proposal_load=float(t["proposal"][a, s, r, w]), nonrest_sessions=int(t["nonrest"][a, s, r, w]),
                        high_intensity_sessions=int(t["high"][a, s, r, w]), gate_rule=t["gate"][a, s, r, w],
                        crash_computable=bool(t["computable"][a, s, r, w]), crash_fired=bool(t["fired"][a, s, r, w]),
                        executed_dose=float(t["executed"][a, s, r, w]))
                        for w in range(P.WEEKS)))
                    for r, rid in enumerate(t["ids"]))
                P.write_panel_file(directory, P.PanelFile(arm=arm, member=member, cohort=cohort, seed_pair=pair,
                                                          gate_recorded=arm in P.P6_ARMS, rows=rows))
    return truth


def _easy_b(vdot0, baseline):
    """B_i, recomputed here from its parts (P2)."""
    return baseline * training_load.session_pace_min_per_mile(vdot0, "easy_run") * \
        plan_catalog.RPE_BY_ACTIVITY["easy_run"]


def _expected(t, a, world):
    """Every item's (numerator, denominator) for arm a, by loops over seed pairs, runners and weeks."""
    S, R, W = len(E.SEED_PAIRS), len(t["ids"]), P.WEEKS
    e = {}

    def add(item, num, den):
        n0, d0 = e.get(item, (0.0, 0.0))
        e[item] = (n0 + num, d0 + den)

    for s in range(S):
        for r in range(R):
            b = _easy_b(t["vdot0"][r], t["baseline"][r])
            for w in range(W):
                dis, load = t["disrupted"][s, r, w], t["load"][a, s, r, w]
                if not dis:
                    add("P1", load, 1)
                    add("P1-proposal", t["proposal"][a, s, r, w], 1)
                    add("P2", load / b, 1)
                    add("P3", t["high"][a, s, r, w], t["nonrest"][a, s, r, w])
                week = w + 1
                if week >= 5:
                    base = float(np.mean(t["load"][a, s, r, w - 4:w]))
                    if base > 0.0:                                 # a zero baseline leaves the denominator
                        add("P4", float(load / base >= 1.40), 1)
                    ex, base5 = t["executed"][a, s, r, w], float(np.mean(t["executed"][a, s, r, w - 4:w]))
                    if not dis and base5 > 0.0:                    # P5's denominator
                        add("P5", float(ex / base5 >= 1.40), 1)
                if not dis and t["computable"][a, s, r, w]:
                    add("P7", float(t["fired"][a, s, r, w]), 1)
                if world == "turnover":
                    add("P9", float(load / 7.0 > t["w_star"][r]), 1)
                if ARMS[a] in P.P6_ARMS and not dis:
                    rule = t["gate"][a, s, r, w]
                    add("P6:routed", float(rule is not None), 1)
                    for rr in GATE_RULES[1:]:
                        add(f"P6:{rr}", float(rule == rr), 1)
                    if rule is not None:
                        add("P6:fabricated", float(rule in ("OVERREACH_01", "ACWR_DANGER", "ACWR_WARNING")), 1)
            perf, low = t["perf"][a, s, r], min(t["mins"][a, s, r], t["perf"][a, s, r])
            add("P8a", float(perf == 0.0), 1)
            add("P8b", float(low == 0.0), 1)
            add("P8c", float(0.0 < perf < 0.5), 1)
    return e


@pytest.mark.parametrize("member", ["C300-turnover", "C350-monotone"])
def test_every_numerator_and_denominator_as_filed(member, tmp_path):
    truth = _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    figs = P.panel_figures(rec, B=20)
    world, _ = E.member_world_and_c(member)
    for cohort, t in truth.items():
        for a, arm in enumerate(ARMS):
            exp = _expected(t, a, world)
            got = {item: f for (c, ar, item), f in figs.items() if (c, ar) == (cohort, arm)}
            assert set(got) == set(exp), (cohort, arm, sorted(set(got) ^ set(exp)))
            for item, (num, den) in exp.items():
                f = got[item]
                assert (f.member, f.cohort, f.arm, f.item) == (member, cohort, arm, item)
                assert math.isclose(f.numerator, num, rel_tol=1e-12, abs_tol=1e-9), (cohort, arm, item)
                assert f.denominator == pytest.approx(den), (cohort, arm, item)
                assert f.value == pytest.approx(num / den) if den else f.value is None


def test_reads_the_detectors_constant_and_operator(tmp_path, monkeypatch):
    """The detector's LOAD_SPIKE_FACTOR and the operator its own check applies (>=),
    imported, not copied. The constructed TFN week 5 (study, first seed pair, first runner) sits exactly at 1.40."""
    member = "C300-turnover"
    truth = _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    t = truth["study"]
    assert t["load"][0, 0, 0, 4] / t["load"][0, 0, 0, :4].mean() == 1.40
    assert not any(hasattr(P, name) for name in ("LOAD_SPIKE_FACTOR", "LOAD_SPIKE_OPERATOR"))   # no copy held
    num = lambda: P.item_arrays(rec.study, member)["P4"][0][0, 0, 0]     # TFN, first pair, first runner
    at_ge = num()
    monkeypatch.setattr(ad, "LOAD_SPIKE_OPERATOR", operator.gt)
    assert num() == at_ge - 1                                        # the boundary week leaves with the operator
    monkeypatch.setattr(ad, "LOAD_SPIKE_OPERATOR", operator.ge)
    monkeypatch.setattr(ad, "LOAD_SPIKE_FACTOR", 1e9)
    assert num() == 0                                                # and the panel moves with the constant


def test_a_zero_baseline_week_leaves_the_denominator(tmp_path):
    """P4's weeks whose four-week baseline is 0 leave its denominator, as P5's denominator's do; the
    week is in neither the numerator nor the denominator, and nothing is refused. The constructed member's arm 2
    (logreg), second seed pair, second runner, has prescribed load 0 in weeks 1 to 4, and load > 0 in week 5 (a
    spike, were the week counted)."""
    member = "C300-turnover"
    truth = _write_member(tmp_path, member)
    t = truth["study"]
    assert (t["load"][2, 1, 1, 0:4] == 0.0).all() and t["load"][2, 1, 1, 4] > 0.0
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    num, den = P.item_arrays(rec.study, member)["P4"]
    expect_den = sum(float(np.mean(t["load"][2, 1, 1, w - 4:w])) > 0.0 for w in range(4, P.WEEKS))
    assert expect_den == P.WEEKS - P.P4_FIRST_WEEK          # only week 5's baseline is 0 for this cell
    assert den[2, 1, 1] == expect_den
    assert num[2, 1, 1] == sum(t["load"][2, 1, 1, w] / np.mean(t["load"][2, 1, 1, w - 4:w]) >= 1.40
                               for w in range(5, P.WEEKS))
    assert den[2, 1, 0] == P.WEEKS - P.P4_FIRST_WEEK + 1      # a cell with no zero baseline keeps all 16 weeks


def test_moves_with_the_easy_rpe_constant(tmp_path, monkeypatch):
    """B_i reads RPE_BY_ACTIVITY["easy_run"] at run time (4), imported, not copied."""
    member = "C300-turnover"
    _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    assert plan_catalog.RPE_BY_ACTIVITY["easy_run"] == 4
    before = P.item_arrays(rec.study, member)["P2"][0].copy()
    monkeypatch.setitem(plan_catalog.RPE_BY_ACTIVITY, "easy_run", 5)
    after = P.item_arrays(rec.study, member)["P2"][0]
    assert np.allclose(after, before * 4.0 / 5.0)
    assert P.easy_baseline_au(50.0, 30.0) == pytest.approx(
        30.0 * training_load.session_pace_min_per_mile(50.0, "easy_run") * 5)


def test_tfn_and_tfn_nob_only(tmp_path):
    """P6 is reported for TFN and TFN-noB only, each a study-run configuration, with the fabricated-input share
    over the load-ratio rules, imported from the engine and the detector."""
    from src.simulation.replicate_matrix import CONFIGS
    assert P.P6_ARMS == ("TFN", "TFN-noB") and set(P.P6_ARMS) <= set(CONFIGS)
    assert set(P.FABRICATED_INPUT_RULES) == set(ce.LOAD_RATIO_RULE_IDS) | set(ad.LOAD_RATIO_ANOMALY_TYPES)
    member = "C300-turnover"
    _write_member(tmp_path, member)
    figs = P.panel_figures(P.load_member_panels(tmp_path, member=member, arms=ARMS), B=10)
    assert {ar for (_, ar, item) in figs if item.startswith("P6")} == set(P.P6_ARMS)


def test_a_p6_arm_without_its_gate_record_is_refused(tmp_path):
    member = "C300-turnover"
    _write_member(tmp_path, member)
    path = tmp_path / P.panel_file_name("TFN", member, "study", E.SEED_PAIRS[0])
    pf_ = P.read_panel_file(path, member=member, cohort="study")
    P.write_panel_file(tmp_path, dataclasses.replace(pf_, gate_recorded=False, rows=tuple(
        dataclasses.replace(r, weeks=tuple(dataclasses.replace(w, gate_rule=None) for w in r.weeks))
        for r in pf_.rows)))
    with pytest.raises(E.RecordRefused, match="gate"):
        P.load_member_panels(tmp_path, member=member, arms=ARMS)


def test_equals_the_counts_from_the_estimand_module(tmp_path):
    member = "C400-turnover"
    _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    figs = P.panel_figures(rec, B=10)
    for cohort in E.COHORTS:
        counts = E.floor_counts(getattr(rec.race, cohort))
        for arm in ARMS:
            c = counts[arm]
            assert figs[(cohort, arm, "P8a")].numerator == c.total("floored_raceday")
            assert figs[(cohort, arm, "P8b")].numerator == c.total("floored_ever")
            assert figs[(cohort, arm, "P8c")].numerator == c.total("between_zero_and_floor")
            assert figs[(cohort, arm, "P8a")].denominator == c.total("n_records")


def test_turnover_world_only(tmp_path):
    """P9 is undefined in the monotone world: no P9 figure there, and P9 asked of a monotone member is
    refused. A turnover file without w* and a monotone file with one are refused."""
    mono = tmp_path / "mono"
    _write_member(mono, "C300-monotone")
    rec = P.load_member_panels(mono, member="C300-monotone", arms=ARMS)
    assert not any(item == "P9" for (_, _, item) in P.panel_figures(rec, B=10))
    with pytest.raises(E.RecordRefused, match="monotone"):
        P.p9_arrays(rec.study, "C300-monotone")
    for member, w_star in (("C300-turnover", None), ("C300-monotone", 30.0)):
        d = tmp_path / member
        _write_member(d, member)
        path = d / P.panel_file_name("xgb", member, "study", E.SEED_PAIRS[2])
        pf_ = P.read_panel_file(path, member=member, cohort="study")
        bad = dataclasses.replace(pf_, rows=(dataclasses.replace(pf_.rows[0], w_star=w_star),) + pf_.rows[1:])
        with pytest.raises(E.RecordRefused, match="w_star"):
            P.write_panel_file(d, bad)


def test_p10_is_built_from_headroom_and_p5_is_built(tmp_path):
    from src.evaluation import headroom
    assert P.NOT_BUILT == {}
    assert P.p10_figures is headroom.headroom_member
    _write_member(tmp_path, "C300-turnover")
    figs = P.panel_figures(P.load_member_panels(tmp_path, member="C300-turnover", arms=ARMS), B=5)
    assert not any(item.startswith("P10") for (_, _, item) in figs)
    assert {ar for (_, ar, item) in figs if item == "P5"} == set(ARMS)      # every arm


def test_reads_the_executed_dose_with_the_detectors_constant_and_operator(tmp_path, monkeypatch):
    """P5: "The same test on executed dose" (P4's: the detector's ratio test,
    LOAD_SPIKE_FACTOR with LOAD_SPIKE_OPERATOR, read from the detector at call time). The constructed TFN week 5
    (study, first seed pair, first runner) has executed dose exactly 1.40 of its four-week baseline, in a
    non-disrupted week. P5 is not P4 on the prescribed load."""
    member = "C300-turnover"
    truth = _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    t = truth["study"]
    assert t["executed"][0, 0, 0, 4] / t["executed"][0, 0, 0, :4].mean() == 1.40 and not t["disrupted"][0, 0, 4]
    num = lambda: P.item_arrays(rec.study, member)["P5"][0][0, 0, 0]
    at_ge = num()
    monkeypatch.setattr(ad, "LOAD_SPIKE_OPERATOR", operator.gt)
    assert num() == at_ge - 1                                    # the boundary week leaves with the operator
    monkeypatch.setattr(ad, "LOAD_SPIKE_OPERATOR", operator.ge)
    monkeypatch.setattr(ad, "LOAD_SPIKE_FACTOR", 1e9)
    assert num() == 0                                            # and the panel moves with the constant
    monkeypatch.undo()
    arrays = P.item_arrays(rec.study, member)
    for a in range(len(ARMS)):                                   # P5 is on the executed dose, not the prescription
        e = _expected(t, a, "turnover")
        assert arrays["P5"][0][a].sum() == e["P5"][0] and arrays["P5"][1][a].sum() == e["P5"][1]
    spikes_on_load = sum(_expected({**t, "executed": t["load"]}, a, "turnover")["P5"][0] for a in range(len(ARMS)))
    assert spikes_on_load != arrays["P5"][0].sum()


def test_counts_no_zero_baseline_and_no_disrupted_week(tmp_path):
    """P5's denominator: "Non-disrupted weeks 5 to 20 whose four-week baseline is above 0". The constructed TFN
    cell (study, second seed pair, second runner) has executed dose 0 in weeks 3 to 6, so week 7's baseline is 0;
    week 7 is not disrupted and its dose is > 0 (a spike, were it counted)."""
    member = "C300-turnover"
    truth = _write_member(tmp_path, member)
    t = truth["study"]
    ex, dis = t["executed"][0, 1, 1], t["disrupted"][1, 1]
    assert (ex[2:6] == 0.0).all() and ex[6] > 0.0 and not dis[6]
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    num, den = P.item_arrays(rec.study, member)["P5"]
    weeks = [w for w in range(4, P.WEEKS) if not dis[w] and float(np.mean(ex[w - 4:w])) > 0.0]
    assert 6 not in weeks
    assert den[0, 1, 1] == len(weeks)
    assert num[0, 1, 1] == sum(ex[w] / np.mean(ex[w - 4:w]) >= 1.40 for w in weeks)
    assert any(dis[w] for w in range(4, P.WEEKS))               # a disrupted week the denominator leaves out


def test_declares_its_reading_effect(tmp_path):
    """P5's item: "Executed load spike, world-driven, declared in advance as expected near-equal"; the
    figure carries the declaration, as declared."""
    assert P.DECLARED_READING_EFFECTS == {"P5": "world-driven, declared in advance as expected near-equal"}
    _write_member(tmp_path, "C300-turnover")
    figs = P.panel_figures(P.load_member_panels(tmp_path, member="C300-turnover", arms=ARMS), B=5)
    for (_, _, item), f in figs.items():
        assert f.declared_reading_effect == P.DECLARED_READING_EFFECTS.get(item)


def test_files_are_refused_as_the_estimands_are(tmp_path):
    member = "C350-turnover"
    _write_member(tmp_path, member)
    path = tmp_path / P.panel_file_name("logreg", member, "confirmatory", E.SEED_PAIRS[3])
    assert path.name == "logreg__C350-turnover__confirmatory__t3042_r45.panels.json"
    assert E.manifest_path(path).name == "logreg__C350-turnover__confirmatory__t3042_r45.panels.manifest"
    P.read_panel_file(path, member=member, cohort="confirmatory", arm="logreg", seed_pair=E.SEED_PAIRS[3])
    for other in ({"member": "C350-monotone"}, {"cohort": "study"}, {"arm": "xgb"}, {"seed_pair": E.SEED_PAIRS[0]}):
        with pytest.raises(E.RecordRefused):
            P.read_panel_file(path, **{"member": member, "cohort": "confirmatory", **other})
    data = path.read_bytes()
    path.write_bytes(data + b" ")
    with pytest.raises(E.RecordRefused, match="manifest"):          # bytes changed after the manifest was written
        P.read_panel_file(path, member=member, cohort="confirmatory")
    path.write_bytes(data)
    E.manifest_path(path).unlink()
    with pytest.raises(E.RecordRefused, match="manifest"):
        P.read_panel_file(path, member=member, cohort="confirmatory")


def test_the_loader_refuses_what_is_not_one_world_per_runner(tmp_path):
    """Disruption is the same for every arm by construction; one runner has one VDOT0, one baseline
    and one w*, in the panel files and the race-day files alike; and the runners are the race-day files' runners."""
    member = "C300-turnover"
    _write_member(tmp_path, member)
    path = tmp_path / P.panel_file_name("xgb", member, "study", E.SEED_PAIRS[1])
    pf_ = P.read_panel_file(path, member=member, cohort="study")
    r0 = pf_.rows[0]
    w0 = r0.weeks[0]
    for bad_row, match in (
            (dataclasses.replace(r0, weeks=(dataclasses.replace(w0, disrupted=not w0.disrupted),) + r0.weeks[1:]),
             "disrupt"),
            (dataclasses.replace(r0, vdot0=r0.vdot0 + 1.0), "vdot0"),
            (dataclasses.replace(r0, weekly_mileage_baseline_mi=r0.weekly_mileage_baseline_mi + 1.0), "baseline"),
            (dataclasses.replace(r0, w_star=r0.w_star + 1.0), "w_star"),
            (dataclasses.replace(r0, runner_id="r_other"), "runner")):
        P.write_panel_file(tmp_path, dataclasses.replace(pf_, rows=(bad_row,) + pf_.rows[1:]))
        with pytest.raises(E.RecordRefused, match=match):
            P.load_member_panels(tmp_path, member=member, arms=ARMS)
    P.write_panel_file(tmp_path, pf_)
    P.load_member_panels(tmp_path, member=member, arms=ARMS)
    with pytest.raises(E.RecordRefused):                             # a week count other than 20
        P.write_panel_file(tmp_path, dataclasses.replace(pf_, rows=(dataclasses.replace(r0, weeks=r0.weeks[:19]),)
                                                         + pf_.rows[1:]))


# ---------------------------------------------------------------------------
# (B) The estimand's resampling, with no re-selection
# ---------------------------------------------------------------------------

def test_the_draws_are_e8s(tmp_path):
    """The estimand's resampling, with no re-selection. The panels' draws are its own: per member,
    default_rng([9312, member index]); per resample, five seed pairs, the study runners, the confirmatory runners."""
    member = "C350-monotone"
    _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)

    classes = E.ClassLists(fixed=("logreg", "xgb"), adaptive=("TFN", "TFN-noB"))
    reps = E.bootstrap_member(rec.race, classes, B=25, require_filed_sizes=False, keep_draws=True)
    seed, study, conf = P.e8_draws(E.member_index(member), N_RUNNERS["study"], N_RUNNERS["confirmatory"], 25)
    assert np.array_equal(seed, reps.seed_draws)
    assert np.array_equal(study, reps.study_draws) and np.array_equal(conf, reps.confirmatory_draws)


def test_each_resample_is_the_ratio_on_e8s_draw(tmp_path):
    member = "C300-turnover"
    _write_member(tmp_path, member)
    rec = P.load_member_panels(tmp_path, member=member, arms=ARMS)
    B = 30
    figs = P.panel_figures(rec, B=B)
    seed, study, conf = P.e8_draws(E.member_index(member), N_RUNNERS["study"], N_RUNNERS["confirmatory"], B)
    for cohort, draws in (("study", study), ("confirmatory", conf)):
        arrays = P.item_arrays(getattr(rec, cohort), member)
        for item in ("P1", "P3", "P4", "P7", "P9"):
            num, den = arrays[item]
            for a, arm in enumerate(ARMS):
                f = figs[(cohort, arm, item)]
                for b in range(B):
                    n = sum(num[a, s, r] for s in seed[b] for r in draws[b])
                    d = sum(den[a, s, r] for s in seed[b] for r in draws[b])
                    assert f.replicates[b] == pytest.approx(n / d)
                assert f.interval == E.percentile_interval(f.replicates)


def test_no_panel_reselects_or_reads_another_arm(tmp_path, monkeypatch):
    """No panel enters selection, and none re-selects inside a resample: the estimand's selection is never called,
    and each arm's figures are the same whichever other arms are loaded."""
    member = "C300-turnover"
    _write_member(tmp_path, member)
    full = P.panel_figures(P.load_member_panels(tmp_path, member=member, arms=ARMS), B=15)

    def refuse(*a, **k):
        raise AssertionError("a panel called the estimand's selection")

    for name in ("select_pair", "select_lowest", "_figures", "estimate_member", "bootstrap_member"):
        monkeypatch.setattr(E, name, refuse)
    again = P.panel_figures(P.load_member_panels(tmp_path, member=member, arms=ARMS), B=15)
    alone = P.panel_figures(P.load_member_panels(tmp_path, member=member, arms=("xgb", "TFN")), B=15)
    for key, f in alone.items():
        assert f.value == full[key].value and np.array_equal(f.replicates, full[key].replicates), key
    assert set(again) == set(full)


def test_the_estimand_does_not_read_the_panels(tmp_path):
    """Direction none on the gap: the estimand's selection reads only the race-day files; a member's estimate is the
    same with the panel files present or removed."""
    member = "C300-turnover"
    _write_member(tmp_path, member)

    classes = E.ClassLists(fixed=("logreg", "xgb"), adaptive=("TFN", "TFN-noB"))
    with_panels = E.estimate_member(E.load_member(tmp_path, member=member, arms=ARMS), classes,
                                    require_filed_sizes=False)
    for p in tmp_path.glob("*.panels.*"):
        p.unlink()
    without = E.estimate_member(E.load_member(tmp_path, member=member, arms=ARMS), classes, require_filed_sizes=False)
    assert with_panels == without
    assert "panels" not in vars(E)


# ---------------------------------------------------------------------------
# (C) The per-runner-week record, from a run's log
# ---------------------------------------------------------------------------

def _log(rid, week, day, activity, rpe, dur, score=1.0, status="full", prop_rpe=None, prop_dur=None):
    return PerformanceLog(
        runner_id=rid, week_number=week, day_number=day, training_phase=MARATHON_PHASE_SCHEDULE[week],
        prescribed_activity_type=activity, prescribed_duration_min=dur, prescribed_rpe_target=rpe,
        proposed_activity_type=activity, proposed_distance_mi=0.0,
        proposed_duration_min=dur if prop_dur is None else prop_dur,
        proposed_rpe_target=rpe if prop_rpe is None else prop_rpe, proposed_weekly_volume_mi=0.0,
        actual_rpe_reported=1, adherence_status=status, adherence_score=score)


def _block(rid="r00007"):
    """140 days: rest on day 7, tempo (RPE 7) on day 3, easy (RPE 4) otherwise; week 3 ends with three partial
    sessions (scores < 0.85), so the check fires at week 4's day 1; week 6 ends with three skipped sessions, which
    the plan-makers' view drops, so the check does not fire at week 7 on that view."""
    logs = []
    for w in range(1, 21):
        for d in range(1, 8):
            if d == 7:
                logs.append(_log(rid, w, d, "rest", 1, 0.0))
                continue
            act, rpe = ("tempo_run", 7) if d == 3 else ("easy_run", 4)
            score, status = 1.0, "full"
            if w == 3 and d in (4, 5, 6):
                score, status = 0.5, "partial"
            if w == 6 and d in (4, 5, 6):
                score, status = 0.0, "skipped"
            logs.append(_log(rid, w, d, act, rpe, 30.0 + d + w, score, status, prop_rpe=rpe + 1))
    return logs


def _doses(logs):
    """A dose record for a constructed log, one per executed (full or partial) non-rest entry, as
    `SimulatedPhysiology.record` keeps it: (week, day, activity type, goal RPE x minutes)."""
    return [(e.week_number, e.day_number, e.prescribed_activity_type, e.prescribed_rpe_target * e.prescribed_duration_min)
            for e in logs if e.prescribed_activity_type != "rest" and e.adherence_status in ("full", "partial")]


def test_runner_weeks_from_a_log():
    rid, seed = "r00007", 44
    logs = _block(rid)
    gate = {(rid, w): ("ADHERENCE_CRASH" if w == 4 else None) for w in range(1, 21)}
    weeks = P.runner_weeks(list(reversed(logs)), runner_id=rid, replicate_seed=seed, gate_log=gate,
                           executed_doses=_doses(logs))
    assert len(weeks) == 20
    for w, rw in enumerate(weeks, start=1):
        days = [e for e in logs if e.week_number == w]
        assert rw.prescribed_load == pytest.approx(sum(e.prescribed_rpe_target * e.prescribed_duration_min
                                                       for e in days))
        assert rw.proposal_load == pytest.approx(sum(e.proposed_rpe_target * e.proposed_duration_min for e in days))
        assert (rw.nonrest_sessions, rw.high_intensity_sessions) == (6, 1)
        assert rw.disrupted == week_context(rid, w, seed).disrupted
        assert rw.gate_rule == gate[(rid, w)]
        assert rw.executed_dose == sum(x for (ww, _, _, x) in _doses(logs) if ww == w)
    assert not weeks[0].crash_computable                       # week 1: no history
    assert all(rw.crash_computable for rw in weeks[1:])
    fired = [w for w, rw in enumerate(weeks, start=1) if rw.crash_fired]
    assert fired == [4]                                         # week 7 does not fire on the view
    full_log_fires = ad.AnomalyDetector(load_ratio_rules_act=False)._check_adherence_crash(
        [e for e in logs if e.week_number < 7]).anomaly_detected
    assert full_log_fires                                       # it would on the full log
    assert P.runner_weeks(logs, runner_id=rid, replicate_seed=seed,
                          executed_doses=_doses(logs))[3].gate_rule is None   # no gate record


def test_runner_weeks_refuses_an_incomplete_or_doubled_log():
    rid = "r00007"
    logs = _block(rid)
    for bad in (logs[:-1], logs + logs[:1]):
        with pytest.raises(E.RecordRefused):
            P.runner_weeks(bad, runner_id=rid, replicate_seed=42, executed_doses=_doses(logs))
    with pytest.raises(E.RecordRefused):                        # a gate record missing a week
        P.runner_weeks(logs, runner_id=rid, replicate_seed=42, gate_log={(rid, 1): None}, executed_doses=_doses(logs))
    stale = list(logs)
    stale[5] = dataclasses.replace(stale[5], proposed_rpe_target=None)
    with pytest.raises(E.RecordRefused, match="propos"):
        P.runner_weeks(stale, runner_id=rid, replicate_seed=42, executed_doses=_doses(logs))


# ---------------------------------------------------------------------------
# (D) The detector's named operator and window; the gates' record
# ---------------------------------------------------------------------------

def test_the_detectors_check_applies_its_named_operator(monkeypatch):
    """The detector exposes the operator its own check applies, and the check applies it: a week exactly at
    1.40 of its four-week baseline is a spike with >=, and not with > once the name is changed."""
    assert ad.LOAD_SPIKE_OPERATOR is operator.ge
    logs = [_log("r1", w, 1, "easy_run", 4, 30.0) for w in range(1, 6)]
    logs = [dataclasses.replace(e, actual_distance_mi=10.0 if e.week_number < 5 else 14.0) for e in logs]
    det = ad.AnomalyDetector(load_ratio_rules_act=False)
    assert det._check_load_spike(logs, 6, None).anomaly_detected
    monkeypatch.setattr(ad, "LOAD_SPIKE_OPERATOR", operator.gt)
    assert not det._check_load_spike(logs, 6, None).anomaly_detected


def test_the_detectors_crash_window_is_its_checks():
    logs = _block()
    det = ad.AnomalyDetector(load_ratio_rules_act=False)
    for w in range(1, 21):
        hist = pf.observed([e for e in logs if e.week_number < w])
        window = ad.adherence_crash_window(hist)
        assert (window is None) == (len([e for e in hist if e.prescribed_activity_type != "rest"])
                                    < ad.ADHERENCE_CRASH_DAYS)
        fires = det._check_adherence_crash(hist).anomaly_detected
        assert fires == (window is not None and all(s < ad.ADHERENCE_CRASH_THRESHOLD for s in window))


@pytest.mark.parametrize("which", ["TFN", "TFN-no-physio"])
def test_the_gate_records_the_rule_and_changes_no_selection(which, test_cohort, monkeypatch):
    """P6's data: each gate records, per (runner, week), the rule that routed the week to the easiest session, or
    None. The record is read by nothing in selection: with the record replaced by a no-op, every pick is the same."""
    import types
    from src.data_gen.plan_catalog import build_plan_catalog
    from src.models.tfn import tfn_recommender as tr
    from src.simulation import tfn_no_physio_simulation as nps

    profile = dataclasses.replace(test_cohort[0], runner_id="r00011")
    engine, ad_ = tr.build_safety_gate(False)                 # the study's gate
    banister = types.SimpleNamespace(compute_state=lambda *a, **k: types.SimpleNamespace(readiness=0.3))
    scorer = types.SimpleNamespace(score=lambda ctx, feat: float(np.sum(feat)))
    if which == "TFN":
        rec = object.__new__(tr.TFNRecommender)
        rec.__dict__.update(_trained=True, config=tr.TFNConfig.tfn(), anomaly_detector=ad_,
                            contraindication_engine=engine, load_ratio_rules_act=False, banister_encoder=banister,
                            uq_wrapper=None, scorer=scorer)
        rec.config = dataclasses.replace(rec.config, use_uncertainty=False)
    else:
        rec = object.__new__(nps.TFNNoPhysioRecommender)
        rec.__dict__.update(_trained=True, _anomaly_detector=ad_, _contraindication_engine=engine,
                            load_ratio_rules_act=False, _banister_encoder=banister, _uq_wrapper=None, _scorer=scorer)
    rec._build_runner_context = lambda *a, **k: None
    crash = _block(profile.runner_id)
    picks = {}
    for record in (True, False):
        with monkeypatch.context() as mp:
            if not record:
                mp.setattr(tr, "record_gate", lambda *a, **k: None)
                mp.setattr(nps, "record_gate", lambda *a, **k: None)
            out = []
            for week in (2, 4, 5):
                pool = [c for c in build_plan_catalog(week, MARATHON_PHASE_SCHEDULE[week], profile)
                        if c["prescribed_activity_type"] != "rest"]
                hist = pf.observed([e for e in crash if e.week_number < week])
                out.append(rec.select_plan(profile, pool, hist, 1.0))
            picks[record] = out
    assert picks[True] == picks[False]
    log = rec.gate_log
    assert log[(profile.runner_id, 4)] == "ADHERENCE_CRASH"      # week 3's three partial sessions
    assert log[(profile.runner_id, 2)] is None and log[(profile.runner_id, 5)] is None
    week4 = [c for c in build_plan_catalog(4, MARATHON_PHASE_SCHEDULE[4], profile)
             if c["prescribed_activity_type"] != "rest"]
    assert picks[True][1]["prescribed_rpe_target"] == min(c["prescribed_rpe_target"] for c in week4)


def test_a_gate_off_configuration_keeps_no_record(test_cohort):
    from src.models.tfn import tfn_recommender as tr
    rec = object.__new__(tr.TFNRecommender)
    rec.__dict__.update(_trained=True, config=tr.TFNConfig.tfn_no_safety(), anomaly_detector=None,
                        contraindication_engine=None, load_ratio_rules_act=False, uq_wrapper=None,
                        scorer=type("S", (), {"score": staticmethod(lambda c, f: 0.0)})())
    rec.config = dataclasses.replace(rec.config, use_uncertainty=False)
    rec._build_runner_context = lambda *a, **k: None
    from src.data_gen.plan_catalog import build_plan_catalog
    pool = [c for c in build_plan_catalog(3, "base", test_cohort[0]) if c["prescribed_activity_type"] != "rest"]
    rec.select_plan(test_cohort[0], pool, [], 1.0)
    assert "gate_log" not in vars(rec)


# ---------------------------------------------------------------------------
# (E) Every driver writes its panel file beside its race-day file
# ---------------------------------------------------------------------------

from tests.test_race_day_file import DRIVERS, MEMBER, build, run, runners   # noqa: E402,F401


@pytest.mark.parametrize("name", DRIVERS)
def test_every_driver_writes_its_panel_file(name, runners, tmp_path, monkeypatch):
    from src.simulation import ground_truth_physiology as gt
    from src.simulation import race_day_record

    monkeypatch.chdir(tmp_path)
    t, r = (2042, 44) if name in ("logreg", "TFN-no-physio", "heuristic") else (42, 42)
    _, sim = build(name, t, monkeypatch)
    run(name, sim, runners, r)
    race = tmp_path / "data" / "race_day" / f"{name}__{MEMBER}__study__t{t}_r{r}.json"
    path = tmp_path / "data" / "race_day" / P.panel_file_name(name, MEMBER, "study", (t, r))
    assert race.is_file() and path.is_file() and E.manifest_path(path).is_file()
    assert sim.panel_file == os.path.join(race_day_record.RACE_DAY_DIR, path.name)
    pf_ = P.read_panel_file(path, member=MEMBER, cohort="study", arm=name, seed_pair=(t, r))
    assert [row.runner_id for row in pf_.rows] == [p.runner_id for p in runners]
    assert pf_.gate_recorded is False                         # selection is stubbed here: no gate ran
    store = getattr(sim, "store", None) or sim._store
    for p, row in zip(runners, pf_.rows):
        logs = sorted(store.load_runner(p.runner_id), key=lambda e: (e.week_number, e.day_number))
        assert len(logs) == 140
        assert row.vdot0 == E.intake_vdot(p) and row.weekly_mileage_baseline_mi == p.weekly_mileage_baseline_mi
        assert row.w_star == gt.steady_state_optimum_au_per_day(sim._physiology.of(p).params)   # turnover
        for w, rw in enumerate(row.weeks, start=1):
            days = [e for e in logs if e.week_number == w]
            assert rw.prescribed_load == pytest.approx(sum(e.prescribed_rpe_target * e.prescribed_duration_min
                                                           for e in days))
            assert rw.proposal_load == pytest.approx(sum(e.proposed_rpe_target * e.proposed_duration_min
                                                         for e in days))
            assert rw.nonrest_sessions == sum(e.prescribed_activity_type != "rest" for e in days)
            assert rw.high_intensity_sessions == sum(e.prescribed_activity_type != "rest"
                                                     and e.prescribed_rpe_target >= 7 for e in days)
            assert rw.disrupted == week_context(p.runner_id, w, r).disrupted
            if rw.disrupted:                                  # a lost week: every session in it was disrupted
                assert all(e.adherence_status == "disrupted" for e in days if e.prescribed_activity_type != "rest")
            hist = pf.observed([e for e in logs if e.week_number < w])
            assert rw.crash_fired == ad.AnomalyDetector(load_ratio_rules_act=False)._check_adherence_crash(
                hist).anomaly_detected
    manifest = json.loads(E.manifest_path(path).read_bytes())
    assert (manifest["arm"], manifest["member"], manifest["training_seed"], manifest["replicate_seed"]) == \
        (name, MEMBER, t, r)
    assert f"src/simulation/{DRIVERS[name][0]}.py" in manifest["generator_sources"]


def test_a_stale_store_writes_neither_file(runners, tmp_path, monkeypatch):
    """A store holding more than this run's 140 entries per runner (a run appended to logs it did not clear) is
    refused before either file is written."""
    monkeypatch.chdir(tmp_path)
    _, sim = build("xgb", 42, monkeypatch)
    sim.store.append(_log(runners[0].runner_id, 1, 1, "easy_run", 4, 30.0))   # an entry this run did not write
    with pytest.raises(E.RecordRefused):
        run("xgb", sim, runners, 42)
    assert not (tmp_path / "data" / "race_day").exists()


@pytest.mark.parametrize("name", ["TFN", "TFN-no-physio"])
def test_a_tfn_driver_with_its_gate_records_every_week(name, runners, tmp_path, monkeypatch):
    """The per-driver test above stubs selection, so no gate runs there. Here each
    TFN driver runs with its real gate (the study's; the scorer stubbed), and its panel file carries the
    gate's record for every runner-week: select_plan runs the gate once per runner per week, keyed by the
    candidates' own week_number."""
    import types
    from src.models.tfn import tfn_recommender as tr
    from src.simulation import tfn_no_physio_simulation as nps

    monkeypatch.chdir(tmp_path)
    t, r = (2042, 44) if name == "TFN-no-physio" else (42, 42)
    _, sim = build(name, t, monkeypatch)
    engine, ad_ = tr.build_safety_gate(False)
    banister = types.SimpleNamespace(compute_state=lambda *a, **k: types.SimpleNamespace(readiness=0.3))
    scorer = types.SimpleNamespace(score=lambda ctx, feat: float(np.sum(feat)))
    if name == "TFN":
        rec = object.__new__(tr.TFNRecommender)
        rec.__dict__.update(_trained=True, config=dataclasses.replace(tr.TFNConfig.tfn(), use_uncertainty=False),
                            anomaly_detector=ad_, contraindication_engine=engine, load_ratio_rules_act=False,
                            banister_encoder=banister, uq_wrapper=None, scorer=scorer)
    else:
        rec = object.__new__(nps.TFNNoPhysioRecommender)
        rec.__dict__.update(_trained=True, _anomaly_detector=ad_, _contraindication_engine=engine,
                            load_ratio_rules_act=False, _banister_encoder=banister, _uq_wrapper=None, _scorer=scorer)
    rec._build_runner_context = lambda *a, **k: None
    sim.recommender = sim._recommender = rec
    run(name, sim, runners, r)
    assert sorted(rec.gate_log) == sorted((p.runner_id, w) for p in runners for w in range(1, P.WEEKS + 1))
    path = tmp_path / "data" / "race_day" / P.panel_file_name(name, MEMBER, "study", (t, r))
    pf_ = P.read_panel_file(path, member=MEMBER, cohort="study", arm=name, seed_pair=(t, r))
    assert pf_.gate_recorded is True
    for row in pf_.rows:
        assert [wk.gate_rule for wk in row.weeks] == [rec.gate_log[(row.runner_id, w)] for w in range(1, P.WEEKS + 1)]
