"""
Action-space audit — recording and summary.

The audit exists to make an architecture comparison interpretable: it
records whether a weekly pick was a tie the model could not break on
merit, and whether the constraint layer moved the action afterwards.
Both numbers are reported in the dissertation, so the recorder's
arithmetic is tested rather than assumed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from src.simulation.action_audit import (
    ActionAudit,
    audit_for,
    audit_for_sim,
    close_all,
    effective_action,
    summarize,
)


def _candidate(activity: str, rpe: int, day: int = 1, distance: float = 5.0):
    """A candidate plan carrying fields the pick discards and fields it keeps."""
    return {
        "prescribed_activity_type": activity,
        "prescribed_rpe_target": rpe,
        "day_number": day,
        "prescribed_distance_mi": distance,
    }


def _proposed(volume: float = 40.0, activity: str = "easy_run", rpe: int = 5):
    return SimpleNamespace(
        runner_id="20-F-PA-01", week_number=3, day_number=2,
        proposed_activity_type=activity, proposed_distance_mi=6.0,
        proposed_duration_min=60.0, proposed_rpe_target=rpe,
        proposed_weekly_volume_mi=volume,
    )


def _report(volume: float = 40.0, activity: str = "easy_run", rpe: int = 5,
            compliant: bool = True):
    return SimpleNamespace(
        corrected_activity_type=activity, corrected_distance_mi=6.0,
        corrected_duration_min=60.0, corrected_rpe_target=rpe,
        corrected_weekly_volume_mi=volume,
        progressive_overload_compliant=compliant,
        periodization_compliant=True,
        ten_percent_rule_compliant=True,
    )


@pytest.fixture
def recorder(tmp_path):
    audit = ActionAudit(label="ARM", path=str(tmp_path / "ARM.jsonl"),
                        enabled=True)
    yield audit
    audit.close()


def _records(tmp_path):
    text = (tmp_path / "ARM.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


# --------------------------------------------------------------------
# The effective action
# --------------------------------------------------------------------

def test_effective_action_ignores_discarded_fields():
    """
    The pick applies only activity and RPE, so two candidates differing
    in day or distance are the same action.
    """
    a = _candidate("easy_run", 5, day=1, distance=4.0)
    b = _candidate("easy_run", 5, day=4, distance=9.0)
    assert effective_action(a) == effective_action(b)


def test_effective_action_separates_rpe():
    assert effective_action(_candidate("easy_run", 5)) != \
           effective_action(_candidate("easy_run", 7))


# --------------------------------------------------------------------
# Selection recording
# --------------------------------------------------------------------

def test_duplicate_candidates_are_recorded_as_a_tie(recorder, tmp_path):
    """Three candidates, two of them the same action, and the pick is one."""
    pool = [_candidate("easy_run", 5, day=1),
            _candidate("easy_run", 5, day=3),
            _candidate("tempo_run", 7, day=5)]
    recorder.record_selection("20-F-PA-01", 3, pool, pool[0])
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["n_candidates"] == 3
    assert record["n_distinct"] == 2
    assert record["multiplicity"] == 2
    assert record["tie"] is True
    assert record["took_first"] is True


def test_unique_pick_is_not_a_tie(recorder, tmp_path):
    pool = [_candidate("easy_run", 5), _candidate("tempo_run", 7)]
    recorder.record_selection("20-F-PA-01", 3, pool, pool[1])
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["n_distinct"] == 2
    assert record["multiplicity"] == 1
    assert record["tie"] is False


def test_pick_returned_as_a_copy_is_still_matched(recorder, tmp_path):
    """
    A model may return a new dict rather than a pool member. The action
    must still be identified, or the tie rate silently under-reports.
    """
    pool = [_candidate("easy_run", 5, day=1), _candidate("easy_run", 5, day=3)]
    recorder.record_selection("20-F-PA-01", 3, pool,
                              dict(pool[1], weekly_volume_at_entry_mi=12.0))
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["multiplicity"] == 2
    assert record["tie"] is True


# --------------------------------------------------------------------
# Correction recording
# --------------------------------------------------------------------

def test_untouched_plan_is_not_clipped(recorder, tmp_path):
    recorder.record_correction(_proposed(), _report())
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["clipped"] is False
    assert record["volume_delta"] == 0.0
    assert not any(record["moved"].values())


def test_volume_reduction_is_recorded_with_its_sign(recorder, tmp_path):
    recorder.record_correction(_proposed(volume=44.0),
                               _report(volume=40.0, compliant=False))
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["clipped"] is True
    assert record["moved"]["volume"] is True
    assert record["volume_delta"] == -4.0
    assert record["rule"]["progressive_overload"] is True


def test_activity_substitution_is_recorded(recorder, tmp_path):
    recorder.record_correction(_proposed(activity="interval"),
                               _report(activity="easy_run"))
    recorder.close()

    record = _records(tmp_path)[0]
    assert record["moved"]["activity"] is True
    assert record["moved"]["volume"] is False


# --------------------------------------------------------------------
# Disabled by default
# --------------------------------------------------------------------

def test_disabled_recorder_accepts_calls_and_writes_nothing(monkeypatch):
    """
    Call sites carry no guard, so a disabled recorder must be safe and
    silent.
    """
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    close_all()
    audit = audit_for("ARM")
    assert audit.enabled is False
    audit.record_selection("r", 1, [_candidate("easy_run", 5)],
                           _candidate("easy_run", 5))
    audit.record_correction(_proposed(), _report())
    audit.close()


def test_recorder_is_reused_per_label(monkeypatch):
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    close_all()
    assert audit_for("ARM") is audit_for("ARM")
    assert audit_for("ARM") is not audit_for("OTHER")


def test_simulation_label_takes_precedence_over_class_name(monkeypatch):
    """TFN configurations share a class, so their own label identifies them."""
    monkeypatch.delenv("TALARIA_ACTION_AUDIT", raising=False)
    close_all()

    class FakeSimulation:
        label = "TFN-noG"

    assert audit_for_sim(FakeSimulation()).label == "TFN-noG"
    assert audit_for_sim(SimpleNamespace()).label == "SimpleNamespace"


# --------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------

def test_summary_reports_the_three_rates(tmp_path):
    audit = ActionAudit(label="ARM", path=str(tmp_path / "ARM.jsonl"),
                        enabled=True)
    tied = [_candidate("easy_run", 5, day=1), _candidate("easy_run", 5, day=3)]
    free = [_candidate("easy_run", 5), _candidate("tempo_run", 7)]
    audit.record_selection("r", 1, tied, tied[0])
    audit.record_selection("r", 2, free, free[1])
    audit.record_correction(_proposed(volume=44.0), _report(volume=40.0))
    audit.record_correction(_proposed(), _report())
    audit.close()

    stats = summarize(str(tmp_path))["ARM"]
    assert stats["weeks"] == 2
    assert stats["tie_rate"] == 0.5
    assert stats["positional_rate"] == 1.0
    assert stats["days"] == 2
    assert stats["volume_clip_rate"] == 0.5
    assert stats["mean_volume_delta"] == -4.0
