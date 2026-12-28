"""
A type_blind search in a process of its own, for tests/test_study_run_resilience.py's hard-kill
tests (a kill can land anywhere, a checkpoint write included).

    python -m tests.search_checkpoint_helper <out> <checkpoint_dir or -> <sleep_s> <workdir>

Runs type_blind_simulation.search_member (arm type_blind, member C300-turnover) on the first RUNNERS practice runners,
with StandInObjective in place of the real objective (deterministic in the schedule; a short sleep per value), then
writes the record with write_schedule and reads it back with read_schedule.
"""

from __future__ import annotations

import hashlib
import sys
import time

from src.simulation import type_blind_simulation as TBS

RUNNERS = 3
MEMBER = "C300-turnover"


class StandInObjective:
    """Deterministic in the schedule (a function of its sha256 and the member), with many ties, so the search accepts
    moves and settles ties; each value sleeps `sleep` seconds."""

    def __init__(self, arm: str, member: str, sleep: float = 0.0):
        self.name = str(TBS.ARMS[arm]["objective"])
        self.sense = str(TBS.ARMS[arm]["sense"])
        self.member = member
        self.sleep = sleep
        self.calls = 0

    def value(self, schedule) -> float:
        self.calls += 1
        if self.sleep:
            time.sleep(self.sleep)
        h = hashlib.sha256((schedule.sha256 + "|" + self.member).encode("utf-8")).hexdigest()
        return (int(h[:6], 16) % 17) / 7.0   # 4 moves accepted, one by the tie rule (3 runners, C300-turnover)


def practice(n: int = RUNNERS):
    from src.data_gen import profile_generator as pg
    return list(pg.build_practice_profiles())[:n]


def main(out: str, checkpoint_dir: str, sleep: float, workdir: str) -> int:
    TBS.objective_for = lambda arm, member, profiles, draws, wd: StandInObjective(arm, member, sleep)
    record = TBS.search_member("type_blind", MEMBER, workdir=workdir, profiles=practice(),
                               checkpoint_dir=None if checkpoint_dir == "-" else checkpoint_dir)
    TBS.write_schedule(out, record)
    TBS.read_schedule(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]))
