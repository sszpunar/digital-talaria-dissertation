"""
log_store.py
------------
Performance Log Store

Handles reading and writing PerformanceLog entries to and from disk.
Each runner's logs are stored as a JSON file in data/logs/, named by
runner ID (e.g. data/logs/21-F-PA-01.json).

The store supports:
    - Appending new log entries for a runner
    - Holding appends in memory and writing each runner's file once
      (buffered(), used around the simulation loops)
    - Loading all entries for a runner
    - Loading entries filtered by week or training phase
    - Summarizing weekly adherence and constraint compliance for evaluation

Usage:
    from src.data_gen.log_store import LogStore

    store = LogStore()
    store.append(log_entry)
    entries = store.load_runner("21-F-PA-01")
    week_3   = store.load_runner_week("21-F-PA-01", week_number=3)
"""

import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from typing import Dict, Iterator, List, Optional

from src.data_gen.performance_log import PerformanceLog, PHASE_SCHEDULE, log_id_for

_DEFAULT_LOG_DIR = os.path.join("data", "logs")

# Directories inside a buffered() block, by absolute path, and the store that
# holds the buffer. Their files are behind the buffer until the block exits, so
# any other LogStore on the same directory raises instead of reading stale files
# or having its writes overwritten by the flush.
_BUFFERED: Dict[str, "LogStore"] = {}


# ---------------------------------------------------------------------------
# Log store
# ---------------------------------------------------------------------------

class LogStore:
    """
    File-based persistence layer for PerformanceLog entries.

    Each runner maps to a single JSON file containing a list of log entry
    dicts, in the order they were appended; the generators append week by
    week and day by day.
    """

    def __init__(self, log_dir: str = _DEFAULT_LOG_DIR):
        self.log_dir = log_dir
        # Store identity in log_id: the directory as given, "/"-separated
        self._store_key = os.path.normpath(log_dir).replace("\\", "/")
        self._abs_dir   = os.path.normcase(os.path.abspath(log_dir))
        # Inside buffered(): runner_id -> the runner's entries (file, then appends)
        self._buffer: Optional[Dict[str, list]] = None
        os.makedirs(self.log_dir, exist_ok=True)

    # -- Path helpers --------------------------------------------------------

    def _log_path(self, runner_id: str) -> str:
        return os.path.join(self.log_dir, f"{runner_id}.json")

    # -- Write operations ----------------------------------------------------

    def append(self, log: PerformanceLog) -> None:
        """
        Append a single PerformanceLog entry to the runner's log file.
        Creates the file if it does not yet exist. An entry without a log_id
        is given one from this store's directory, the runner, the week and
        day, and how many entries for that day the file already holds.

        Inside buffered(), the entry joins the runner's buffered list, which
        starts as the runner's file, and the file is written by flush().
        """
        self._check_not_buffered_elsewhere()
        path = self._log_path(log.runner_id)
        if self._buffer is None:
            entries = self._read_raw(path)
        else:
            if log.runner_id not in self._buffer:
                self._buffer[log.runner_id] = self._read_raw(path)
            entries = self._buffer[log.runner_id]
        entry = asdict(log)
        if not entry["log_id"]:
            occurrence = sum(1 for e in entries
                             if e["week_number"] == log.week_number
                             and e["day_number"] == log.day_number)
            entry["log_id"] = log_id_for(self._store_key, log.runner_id,
                                         log.week_number, log.day_number, occurrence)
        entries.append(entry)
        if self._buffer is None:
            self._write_raw(path, entries)

    def append_many(self, logs: List[PerformanceLog]) -> None:
        """Append a list of PerformanceLog entries, grouped by runner."""
        for log in logs:
            self.append(log)

    @contextmanager
    def buffered(self) -> Iterator["LogStore"]:
        """
        Hold appends in memory and write each runner's file once, when the
        block exits. The files end exactly as unbuffered appends would have
        left them: same entries, same log_ids, same bytes. The block flushes
        on an exception too, so a failed run leaves the entries appended
        before the failure.

        Reads through this store see the buffered entries. Any other LogStore
        on the same directory raises until the block exits.
        """
        if self._abs_dir in _BUFFERED:
            raise RuntimeError(
                f"LogStore: {self.log_dir} is already inside a buffered() block."
            )
        self._buffer = {}
        _BUFFERED[self._abs_dir] = self
        try:
            yield self
        finally:
            try:
                self.flush()
            finally:
                self._buffer = None
                del _BUFFERED[self._abs_dir]

    def flush(self) -> None:
        """Write each buffered runner's file, once. Does nothing outside buffered()."""
        if self._buffer is None:
            return
        for runner_id, entries in self._buffer.items():
            self._write_raw(self._log_path(runner_id), entries)

    def clear_runner(self, runner_id: str) -> None:
        """Delete all log entries for a runner. Used for re-runs."""
        self._check_not_buffered_elsewhere()
        if self._buffer is not None:
            self._buffer.pop(runner_id, None)
        path = self._log_path(runner_id)
        if os.path.exists(path):
            os.remove(path)

    def clear_all(self) -> None:
        """Delete all log files. Use with caution."""
        self._check_not_buffered_elsewhere()
        if self._buffer is not None:
            self._buffer.clear()
        for fname in os.listdir(self.log_dir):
            if fname.endswith(".json"):
                os.remove(os.path.join(self.log_dir, fname))

    # -- Read operations -----------------------------------------------------

    def load_runner(self, runner_id: str) -> List[PerformanceLog]:
        """
        Load all log entries for a runner, in the order they were appended (file order); this does not
        sort. The generators append week by week and day by day, so generated logs come in week-and-day
        order; a caller that needs the order guaranteed sorts the entries itself, as the sequence builders
        do.

        Returns:
            List of PerformanceLog objects, empty list if no log exists.
        """
        self._check_not_buffered_elsewhere()
        if self._buffer is not None and runner_id in self._buffer:
            # The entries as the file would return them once written
            raw = json.loads(json.dumps(self._buffer[runner_id]))
        else:
            path = self._log_path(runner_id)
            raw = self._read_raw(path)
        return [self._dict_to_log(d) for d in raw]

    def load_runner_week(
        self,
        runner_id: str,
        week_number: int,
    ) -> List[PerformanceLog]:
        """
        Load log entries for a runner filtered to a specific week.

        Args:
            runner_id: Runner ID string.
            week_number: Week number in range [1, SIMULATION_WEEKS] (20).

        Returns:
            List of PerformanceLog objects for the specified week.
        """
        return [
            log for log in self.load_runner(runner_id)
            if log.week_number == week_number
        ]

    def load_runner_phase(
        self,
        runner_id: str,
        training_phase: str,
    ) -> List[PerformanceLog]:
        """
        Load log entries for a runner filtered to a training phase.

        Args:
            runner_id: Runner ID string.
            training_phase: One of base | build | peak | taper.

        Returns:
            List of PerformanceLog objects for the specified phase.
        """
        valid_phases = set(PHASE_SCHEDULE.values())
        if training_phase not in valid_phases:
            raise ValueError(
                f"Invalid training_phase '{training_phase}'. "
                f"Must be one of {valid_phases}."
            )
        return [
            log for log in self.load_runner(runner_id)
            if log.training_phase == training_phase
        ]

    def load_all_runners(self) -> dict:
        """
        Load all log entries for all runners.

        Returns:
            Dict mapping runner_id -> List[PerformanceLog].
        """
        self._check_not_buffered_elsewhere()
        fnames = set(os.listdir(self.log_dir))
        if self._buffer is not None:
            # Buffered runners whose files are not written yet
            fnames.update(f"{runner_id}.json" for runner_id in self._buffer)
        result = {}
        for fname in sorted(fnames):
            if fname.endswith(".json"):
                runner_id = fname.replace(".json", "")
                result[runner_id] = self.load_runner(runner_id)
        return result

    # -- Summary / evaluation helpers ----------------------------------------

    def weekly_summary(
        self,
        runner_id: str,
        week_number: int,
    ) -> dict:
        """
        Compute a weekly summary for RQ1–RQ3 evaluation.

        Returns a dict containing:
            - week_number
            - training_phase
            - total_distance_mi
            - total_duration_min
            - entries_logged
            - adherence_rate        (proportion of non-rest days completed)
            - avg_adherence_score
            - overload_compliance_rate
            - periodization_compliance_rate
            - ten_percent_compliance_rate
        """
        entries = self.load_runner_week(runner_id, week_number)
        active = [e for e in entries if e.prescribed_activity_type != "rest"]

        if not entries:
            return {
                "runner_id": runner_id,
                "week_number": week_number,
                "training_phase": PHASE_SCHEDULE.get(week_number, "unknown"),
                "entries_logged": 0,
                "message": "No entries found for this week.",
            }

        total_distance = sum(e.actual_distance_mi for e in entries)
        total_duration = sum(e.actual_duration_min for e in entries)
        completed = [e for e in active
                     if e.adherence_status not in ("skipped", "disrupted")]
        adherence_rate = len(completed) / len(active) if active else 1.0
        avg_adherence = (
            sum(e.adherence_score for e in entries) / len(entries)
        )

        def compliance_rate(attr: str) -> float:
            compliant = sum(1 for e in entries if getattr(e, attr))
            return round(compliant / len(entries), 4)

        return {
            "runner_id": runner_id,
            "week_number": week_number,
            "training_phase": PHASE_SCHEDULE.get(week_number, "unknown"),
            "entries_logged": len(entries),
            "total_distance_mi": round(total_distance, 2),
            "total_duration_min": round(total_duration, 1),
            "adherence_rate": round(adherence_rate, 4),
            "avg_adherence_score": round(avg_adherence, 4),
            "overload_compliance_rate": compliance_rate(
                "progressive_overload_compliant"
            ),
            "periodization_compliance_rate": compliance_rate(
                "periodization_compliant"
            ),
            "ten_percent_compliance_rate": compliance_rate(
                "ten_percent_rule_compliant"
            ),
        }

    # -- Internal helpers ----------------------------------------------------

    def _check_not_buffered_elsewhere(self) -> None:
        owner = _BUFFERED.get(self._abs_dir)
        if owner is not None and owner is not self:
            raise RuntimeError(
                f"LogStore: {self.log_dir} is inside another LogStore's buffered() "
                "block, so its files are not current until that block exits."
            )

    def _read_raw(self, path: str) -> list:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _write_raw(self, path: str, entries: list) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

    @staticmethod
    def _dict_to_log(d: dict) -> PerformanceLog:
        return PerformanceLog(**d)