"""
The 10% Rule's capped volume that rounds to 0.0.

Without the fix, `src/constraints/constraint_layer.py` sets the capped volume to `round(max_permissible, 2)`.
Where 0 < max_permissible < 0.005 mi that is 0.0, the day's distance becomes min(distance, 0.0) = 0.0, and
`run_day` refuses a running session prescribed 0.0 mi (`src/simulation/adherence_model.py`).

The fix, in its narrow form: where max_permissible > 0 and round(max_permissible, 2) is 0.0, the corrected volume is
0.01 mi (the smallest value the rounding can express); every other case is unchanged byte for byte.

(a) a fixture that reaches the case: at the layer, and through `run_day` (refused without the fix, executed with it);
(b) the property: over a dense grid of volumes (and the other inputs step 2 reads), every input outside the case
    gives a report equal, field by field and by repr, to the code without the fix; inside it, only the capped volume and
    what follows from it differ, and the volume is 0.01. The code without the fix is rebuilt from the module's own
    source by removing this fix's two blocks, and the rebuilt source is checked against a declared LF sha256 before it
    is used.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import math
import pathlib
import sys
import types

import pytest

from src.constraints import constraint_layer as CL

SOURCE = pathlib.Path(CL.__file__)
# The constraint layer's source without the fix, LF-normalized (`tr -d '\r' | sha256sum`).
HEAD_LF_SHA256 = "2ce63c5ca038418994fa949aadaf2056be1b4836afe65d9ccd0f32d9ef7aa13a"
# The fix's two blocks, as inserted (CRLF, as the lines around them).
FIX_CONSTANT = (b"\r\n"
                b"# The 10% Rule's capped volume where max_permissible > 0\r\n"
                b"# and round(max_permissible, 2) is 0.0: 0.01 mi, the smallest value the rounding to\r\n"
                b"# two decimals can express. Every other capped volume is round(max_permissible, 2).\r\n"
                b"TEN_PERCENT_RULE_MIN_CAP_MI = 0.01\r\n")
FIX_GUARD = (b"                # A positive cap below 0.005 mi rounds to\r\n"
             b"                # 0.0, and run_day refuses a running day prescribed min(distance, 0.0).\r\n"
             b"                # In that case only, the volume is the smallest the rounding can\r\n"
             b"                # express; every other case is unchanged.\r\n"
             b"                if max_permissible > 0 and corrected_volume == 0.0:\r\n"
             b"                    corrected_volume = TEN_PERCENT_RULE_MIN_CAP_MI\r\n")


def _plan(mod, prev_actual, *, week=2, phase="build", activity="easy_run", distance=5.0, duration=50.0,
          volume=30.0, prev_prescribed=30.0, adherence=1.0, injured=False):
    return mod.ProposedPlan(
        runner_id="r_cap", week_number=week, day_number=1, training_phase=phase,
        proposed_activity_type=activity, proposed_distance_mi=distance, proposed_duration_min=duration,
        proposed_rpe_target=4, proposed_weekly_volume_mi=volume, previous_week_actual_volume_mi=prev_actual,
        previous_week_prescribed_volume_mi=prev_prescribed, is_injured=injured, adherence_score_last_week=adherence)


def _head_module() -> types.ModuleType:
    """The constraint layer without the fix: this module's source less the fix's two blocks, checked against the declared
    LF hash. (On a file that holds neither block, the source is used as it stands, so (a) and (b) fail there on the
    behavior, not on the rebuild.)"""
    src = SOURCE.read_bytes()
    present = [src.count(block) for block in (FIX_CONSTANT, FIX_GUARD)]
    assert present in ([1, 1], [0, 0]), ("each of the fix's blocks must be in the module once (or, without the fix, "
                                         "neither)", present)
    for block in (FIX_CONSTANT, FIX_GUARD):
        src = src.replace(block, b"", 1)
    lf = src.replace(b"\r\n", b"\n")
    assert hashlib.sha256(lf).hexdigest() == HEAD_LF_SHA256, (
        "the module less the fix is not the declared unfixed file: another change was made to constraint_layer.py "
        "(re-derive HEAD_LF_SHA256 and the fix's blocks)")
    name = "constraint_layer_head"
    mod = types.ModuleType(name)
    mod.__file__ = str(SOURCE)
    sys.modules[name] = mod   # dataclasses resolve annotations through the module
    try:
        exec(compile(lf.decode("utf-8"), f"<HEAD 64567853 {SOURCE.name}>", "exec"), mod.__dict__)
    finally:
        sys.modules.pop(name, None)
    return mod


def _fields(report) -> dict:
    return {f.name: repr(getattr(report, f.name)) for f in dataclasses.fields(report)}


# ---------------------------------------------------------------------------
# (a) the fixture that reaches the case
# ---------------------------------------------------------------------------

def test_at_the_layer_a_positive_cap_that_rounds_to_zero_is_0_01_mi():
    """Previous week 0.004 mi executed: max_permissible 0.0044, round(0.0044, 2) is 0.0 without the fix; with it 0.01."""
    report = CL.ConstraintLayer().validate(_plan(CL, 0.004))
    assert report.ten_percent_rule_compliant is False
    assert report.corrected_weekly_volume_mi == 0.01
    assert report.corrected_distance_mi == 0.01
    assert report.corrected_distance_mi > 0.0


def test_a_run_day_executes_the_capped_day_it_refused(test_cohort):
    """The case through run_day: the report without the fix prescribes 0.0 mi and run_day refuses it; the fixed one runs."""
    from src.simulation.adherence_model import run_day
    from src.simulation.runner_physiology import PhysiologyCohort

    profile = test_cohort[0]
    plan = _plan(CL, 0.004)
    head = _head_module().ConstraintLayer().validate(_plan(_head_module(), 0.004))
    assert head.corrected_distance_mi == 0.0
    with pytest.raises(ValueError, match="has no executed share"):
        run_day(runner_physiology=PhysiologyCohort().of(profile), profile=profile,
                activity_type=head.corrected_activity_type, prescribed_distance_mi=head.corrected_distance_mi,
                prescribed_duration_min=head.corrected_duration_min, prescribed_rpe_target=head.corrected_rpe_target,
                week_number=2, day_number=1)
    report = CL.ConstraintLayer().validate(plan)
    out = run_day(runner_physiology=PhysiologyCohort().of(profile), profile=profile,
                  activity_type=report.corrected_activity_type, prescribed_distance_mi=report.corrected_distance_mi,
                  prescribed_duration_min=report.corrected_duration_min, prescribed_rpe_target=report.corrected_rpe_target,
                  week_number=2, day_number=1)
    assert len(out) == 5


def test_a_the_constant_is_the_smallest_value_two_decimals_express():
    assert CL.TEN_PERCENT_RULE_MIN_CAP_MI == 0.01 == round(0.01, 2)


# ---------------------------------------------------------------------------
# (b) the property: every other input is the output without the fix, byte for byte
# ---------------------------------------------------------------------------

def _volumes():
    """A dense grid of previous-week volumes: 0, every 0.0001 mi to 0.03, both sides of the rounding edges, and a
    log-spaced sweep to 200 mi."""
    out = {0.0}
    out.update(i * 0.0001 for i in range(1, 301))
    for edge in (0.005 / 1.1, 0.0045 / 1.1, 0.0055 / 1.1, 0.015 / 1.1, 0.01 / 1.1, 0.005, 0.0045):
        x = edge
        for _ in range(4):
            x = math.nextafter(x, 0.0)
        for _ in range(9):
            out.add(x)
            x = math.nextafter(x, math.inf)
    out.update(10 ** (k / 20) for k in range(-30, 47))   # 0.0316 to 199.5 mi
    out.update((4.24, 30.31, 45.6))
    return sorted(out)


def _zero_case(plan, ref_report) -> bool:
    """Step 2 without the fix fired with a positive cap that rounds to 0.0 (the formula of `validate`'s step 2)."""
    if ref_report.ten_percent_rule_compliant:
        return False
    pa = plan.previous_week_actual_volume_mi
    base = pa if pa > 0 else max(plan.previous_week_prescribed_volume_mi, CL.MIN_WEEKLY_VOLUME_MI)
    mp = base * (1 + CL.TEN_PERCENT_RULE_CAP)
    return mp > 0 and round(mp, 2) == 0.0


# Inside the case, what may differ from the code without the fix: step 2's volume, and what follows from it in the same call (the day's
# distance cut to it, the duration rescaled to that distance, and step 3, which the unfixed 0.0 volume tripped when it fell
# below a positive previous week).
DOWNSTREAM_OF_THE_VOLUME = {"corrected_weekly_volume_mi", "corrected_distance_mi", "corrected_duration_min",
                            "progressive_overload_compliant", "progressive_overload_violation",
                            "progressive_overload_correction", "fully_compliant"}


def _compare(head, cases):
    fixed_layer, head_layer = CL.ConstraintLayer(), head.ConstraintLayer()
    n = in_case = 0
    for kw in cases:
        ref = head_layer.validate(_plan(head, **kw))
        new = fixed_layer.validate(_plan(CL, **kw))
        n += 1
        a, b = _fields(ref), _fields(new)
        if _zero_case(_plan(CL, **kw), ref):
            in_case += 1
            moved = {k for k in a if a[k] != b[k]}
            assert moved <= DOWNSTREAM_OF_THE_VOLUME, (kw, moved - DOWNSTREAM_OF_THE_VOLUME)
            assert new.corrected_weekly_volume_mi == 0.01, kw
            assert 0.0 <= new.corrected_distance_mi <= 0.01, kw
            # a proposed distance that itself rounds to 0.0 stays 0.0, with and without the fix (not this case's doing)
            assert new.corrected_distance_mi > 0.0 or round(kw.get("distance", 5.0), 2) == 0.0 \
                or kw.get("activity") == "rest", kw
        else:
            assert a == b, (kw, {k: (a[k], b[k]) for k in a if a[k] != b[k]})
    return n, in_case


def test_b_dense_volume_grid_is_heads_output_outside_the_case():
    head = _head_module()
    vols = _volumes()
    cases = [dict(prev_actual=pa, volume=v, prev_prescribed=pp, adherence=ad, phase=ph, week=wk)
             for pa, v, pp, ad, ph, wk in itertools.product(
                 vols, (0.0, 0.002, 0.004, 0.0049, 0.01, 0.5, 5.0, 30.0, 80.0), (0.0, 1.0, 20.0), (0.6, 1.0),
                 ("build", "taper"), (1, 2))]
    n, in_case = _compare(head, cases)
    assert n == len(cases) and in_case > 0 and in_case < n


def test_b_the_other_inputs_are_heads_output_outside_the_case():
    head = _head_module()
    vols = [0.0, 0.001, 0.004, 0.0045 / 1.1, 0.005 / 1.1, 0.0046, 0.01, 0.5, 1.0, 10.0, 40.0]
    cases = [dict(prev_actual=pa, volume=v, distance=d, activity=act, phase=ph, injured=inj, adherence=ad,
                  prev_prescribed=pp, week=wk, duration=du)
             for pa, v, d, act, ph, inj, ad, pp, wk, du in itertools.product(
                 vols, (0.003, 6.0, 30.0), (0.0, 0.003, 3.0, 12.0),
                 ("easy_run", "long_run", "tempo_run", "cross_train", "rest"),
                 ("base", "build", "peak", "taper"), (False, True), (0.6, 1.0), (0.0, 25.0), (1, 3), (0.0, 45.0))]
    n, in_case = _compare(head, cases)
    assert n == len(cases) and in_case > 0 and in_case < n
