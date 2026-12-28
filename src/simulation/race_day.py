"""
The race day: the one day on which the study's outcome is read.

Every reader takes the day from this module, and nothing else defines it.
Time is runner_physiology.day_index's: elapsed days since the block start, so
1-based (week w, day d) is t = 7(w - 1) + (d - 1). Week 18 day 1, the first
taper morning, is t = 119; week 20 day 7, the block's last day, is t = 139.

The value
---------
RACE_DAY is the morning after the block's last day, t = 7 * SIMULATION_WEEKS:
140.0 for the 20-week block, week 21 day 1, a day with no session on it.

Its grounds, none of which mentions a verdict:
- the taper labels place the race after week 20: weeks 18-20 are "taper"
  (performance_log.MARATHON_PHASE_SCHEDULE); "Taper (weeks 18-20): Step down
  from 110% to 70% of baseline -- race prep", citing Daniels (2022) ch. 16,
  "the final 3 weeks before a marathon" (plan_catalog's docstring);
- the day after the block, day index 140 = week 21 day 1, is what the taper
  language implies.
The conventions considered are RACE_DAY_CONVENTIONS.

The +/-1-week sensitivity
-------------------------
race_day(offset_weeks), with offset_weeks in RACE_DAY_SENSITIVITY_WEEKS. The
read moves by 7 days; the block and its plan do not. It is declared here and
not run.

Who reads it
------------
No arm reads this module: architectures read only the log (runner_physiology's
docstring). Its one reader is SimulatedPhysiology.race_day_state, and nothing
calls that yet. The estimand's read, AT-4 at race_day and the direct
measurement are not built on it here.
"""

from __future__ import annotations

from typing import Dict, Tuple

from src.data_gen.performance_log import SIMULATION_WEEKS

# day_index(SIMULATION_WEEKS + 1, 1): the first morning after the block.
_DAY_AFTER_BLOCK = 7.0 * SIMULATION_WEEKS

# The enumerated conventions (day 139/140/141), in day_index time.
RACE_DAY_CONVENTIONS: Dict[str, float] = {
    "block_last_day": _DAY_AFTER_BLOCK - 1.0,          # 139.0: week 20 day 7, read before or after its session
    "day_after_block": _DAY_AFTER_BLOCK,               # 140.0: week 21 day 1
    "second_day_after_block": _DAY_AFTER_BLOCK + 1.0,  # 141.0: week 21 day 2
}

# Chosen on the grounds in the docstring above.
RACE_DAY_CONVENTION = "day_after_block"
RACE_DAY: float = RACE_DAY_CONVENTIONS[RACE_DAY_CONVENTION]

# The +/-1-week sensitivity: declared, not run.
RACE_DAY_SENSITIVITY_WEEKS: Tuple[int, int] = (-1, 1)


def race_day(offset_weeks: int = 0) -> float:
    """
    The read day: RACE_DAY, or one of its declared +/-1-week alternatives.

    Reads RACE_DAY when called, so every reader sees the one value. An offset
    that is not declared raises rather than reading an undeclared day.
    """
    if offset_weeks != 0 and offset_weeks not in RACE_DAY_SENSITIVITY_WEEKS:
        raise ValueError(
            f"offset_weeks {offset_weeks!r} is not declared: the read day takes 0 or one of "
            f"RACE_DAY_SENSITIVITY_WEEKS {RACE_DAY_SENSITIVITY_WEEKS}"
        )
    return RACE_DAY + 7.0 * offset_weeks
