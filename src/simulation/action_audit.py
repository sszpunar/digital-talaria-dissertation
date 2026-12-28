"""
Action-space audit — records what the model was actually free to choose.

Two properties of the action space make this instrumentation a precondition for
interpreting any architecture comparison.

First, the plan catalog offers seven candidates per runner-week but the
pick applies only `prescribed_activity_type` and `prescribed_rpe_target`
to the week, so the effective action is that pair. Measured over the full
cohort the seven candidates collapse to 3.94 distinct actions on average,
and every runner-week contains at least two candidates with identical
plan feature vectors. Identical features score identically, so the choice
among them falls to `argmax` tie-break order, which is positional and
therefore the same for every architecture. A null result on a decision
nobody could make is not a result about architecture.

Second, the constraint layer is currently the only component that can
move weekly volume. If it binds often, the architecture under test is
partly the constraint layer, and a personalization-versus-rule-table
comparison becomes a rule table compared against a rule table.

This module records, per runner-week, whether the selection was a tie
broken by position, whether the constraint layer moved the action, and by
how much. It is a no-op unless enabled, so the ten simulations can call
it unconditionally.

Enable by setting the environment variable `TALARIA_ACTION_AUDIT` to a
directory. Each simulation writes `<label>.jsonl` there.
"""

from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

ENV_VAR = "TALARIA_ACTION_AUDIT"

# The fields the pick actually applies to the week. Everything else in a
# candidate is discarded at application time, so two candidates agreeing
# on these two are the same action.
EFFECTIVE_ACTION_FIELDS = ("prescribed_activity_type", "prescribed_rpe_target")


def effective_action(candidate: Dict[str, Any]) -> Tuple[Any, ...]:
    """The part of a candidate plan that survives application to the week."""
    return tuple(candidate.get(f) for f in EFFECTIVE_ACTION_FIELDS)


@dataclass
class ActionAudit:
    """
    Append-only JSONL recorder for one simulation arm.

    Disabled instances accept every call and do nothing, so call sites
    need no guard.
    """

    label:   str
    path:    Optional[str] = None
    enabled: bool = False
    _handle: Any = field(default=None, repr=False, init=False)

    def __post_init__(self) -> None:
        if self.enabled and self.path:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._handle = open(self.path, "a", encoding="utf-8")

    # -- recording ---------------------------------------------------------

    def record_selection(
        self,
        runner_id: str,
        week:      int,
        pool:      List[Dict[str, Any]],
        selected:  Dict[str, Any],
    ) -> None:
        """
        Record one weekly plan selection.

        `pool` is the candidate list handed to the model, in the order the
        model saw it, so the chosen index is comparable against the first
        index carrying the same effective action.
        """
        if not self._handle:
            return

        actions  = [effective_action(c) for c in pool]
        chosen   = effective_action(selected)
        distinct = len(set(actions))
        multiplicity = actions.count(chosen)

        try:
            chosen_index = pool.index(selected)
        except ValueError:
            # The model may return a copy rather than a pool member.
            chosen_index = actions.index(chosen) if chosen in actions else -1
        first_index = actions.index(chosen) if chosen in actions else -1

        self._write({
            "kind":            "selection",
            "runner_id":       runner_id,
            "week":            week,
            "n_candidates":    len(pool),
            "n_distinct":      distinct,
            "chosen_action":   list(chosen),
            "multiplicity":    multiplicity,
            "chosen_index":    chosen_index,
            "first_index":     first_index,
            # A tie the model could not have broken on merit: more than one
            # candidate carries this action, so their feature vectors are
            # identical and argmax took the earliest.
            "tie":             multiplicity > 1,
            "took_first":      chosen_index == first_index,
        })

    def record_correction(self, proposed: Any, report: Any) -> None:
        """Record whether the constraint layer moved a proposed day."""
        if not self._handle:
            return

        moved = {
            "activity": (proposed.proposed_activity_type
                         != report.corrected_activity_type),
            "distance": _differs(proposed.proposed_distance_mi,
                                 report.corrected_distance_mi),
            "duration": _differs(proposed.proposed_duration_min,
                                 report.corrected_duration_min),
            "rpe":      proposed.proposed_rpe_target
                        != report.corrected_rpe_target,
            "volume":   _differs(proposed.proposed_weekly_volume_mi,
                                 report.corrected_weekly_volume_mi),
        }

        self._write({
            "kind":          "correction",
            "runner_id":     proposed.runner_id,
            "week":          proposed.week_number,
            "day":           proposed.day_number,
            "clipped":       any(moved.values()),
            "moved":         moved,
            "volume_delta":  round(report.corrected_weekly_volume_mi
                                   - proposed.proposed_weekly_volume_mi, 4),
            "rule": {
                "progressive_overload": not report.progressive_overload_compliant,
                "periodization":        not report.periodization_compliant,
                "ten_percent":          not report.ten_percent_rule_compliant,
            },
        })

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if self._handle:
            self._handle.flush()
            self._handle.close()
            self._handle = None

    def _write(self, record: Dict[str, Any]) -> None:
        record["arm"] = self.label
        self._handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def _differs(a: Optional[float], b: Optional[float], tol: float = 1e-9) -> bool:
    """Float comparison that treats None as absent rather than as zero."""
    if a is None or b is None:
        return a is not b
    return abs(float(a) - float(b)) > tol


def for_arm(label: str) -> ActionAudit:
    """
    Build the recorder for one simulation arm.

    Returns a disabled no-op recorder unless TALARIA_ACTION_AUDIT names a
    directory, so simulations can construct one unconditionally.
    """
    directory = os.environ.get(ENV_VAR)
    if not directory:
        return ActionAudit(label=label, enabled=False)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
    return ActionAudit(
        label=label,
        path=os.path.join(directory, f"{safe}.jsonl"),
        enabled=True,
    )


_REGISTRY: Dict[str, ActionAudit] = {}


def audit_for(label: str) -> ActionAudit:
    """
    The recorder for one arm, created once and reused.

    Call sites use this rather than holding their own reference, so a
    simulation needs no constructor or teardown changes: recorders are
    flushed at interpreter exit. Disabled recorders are cached too, so
    the common no-op path is a dict lookup.
    """
    recorder = _REGISTRY.get(label)
    if recorder is None:
        recorder = for_arm(label)
        _REGISTRY[label] = recorder
    return recorder


def audit_for_sim(simulation: Any) -> ActionAudit:
    """
    The recorder for a simulation instance.

    Arms that share a class carry their own `label` (the TFN
    configurations do); the rest are one class per arm, so the class name
    identifies them.
    """
    return audit_for(getattr(simulation, "label", None)
                     or type(simulation).__name__)


def close_all() -> None:
    """Flush and close every open recorder."""
    for recorder in _REGISTRY.values():
        recorder.close()
    _REGISTRY.clear()


atexit.register(close_all)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def summarize(directory: str) -> Dict[str, Dict[str, Any]]:
    """
    Reduce a directory of arm JSONL files to the three rates the
    architecture comparison needs, per arm.

    Returned per arm:
        weeks              selections recorded
        pool_size          mean candidates offered to the model
        distinct_actions   mean distinct effective actions available
        tie_rate           share of weeks whose pick was unbreakable on merit
        positional_rate    share of ties resolved by taking the earliest
        clip_rate          share of days the constraint layer moved
        volume_clip_rate   share of days it moved weekly volume
        mean_volume_delta  mean signed change in weekly volume when it moved
    """
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".jsonl"):
            continue
        sel: List[Dict[str, Any]] = []
        cor: List[Dict[str, Any]] = []
        with open(os.path.join(directory, name), encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                (sel if record["kind"] == "selection" else cor).append(record)

        arm = sel[0]["arm"] if sel else (cor[0]["arm"] if cor else name[:-6])
        ties = [r for r in sel if r["tie"]]
        moved = [r for r in cor if r["moved"]["volume"]]
        out[arm] = {
            "weeks":             len(sel),
            "pool_size":         _mean(r["n_candidates"] for r in sel),
            "distinct_actions":  _mean(r["n_distinct"] for r in sel),
            "tie_rate":          _share(len(ties), len(sel)),
            "positional_rate":   _share(sum(r["took_first"] for r in ties),
                                        len(ties)),
            "days":              len(cor),
            "clip_rate":         _share(sum(r["clipped"] for r in cor), len(cor)),
            "volume_clip_rate":  _share(len(moved), len(cor)),
            "mean_volume_delta": _mean(r["volume_delta"] for r in moved),
        }
    return out


def _mean(values) -> Optional[float]:
    items = list(values)
    return round(sum(items) / len(items), 4) if items else None


def _share(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 4) if denominator else None


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="directory of arm JSONL files")
    args = parser.parse_args()
    for arm, stats in summarize(args.directory).items():
        print(f"\n{arm}")
        for key, value in stats.items():
            print(f"  {key:<20} {value}")
