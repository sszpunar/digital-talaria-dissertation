"""Later generator changes, set to the values at which the generator is the tree before them.

The key theorem (tests/test_badweek_taper_and_rate.py, (b5)): at TAPER_BADWEEK_FACTOR = 1.0, a constant bad-week rate
(bad_week_propensity = 1.0), the fade's declared variant ("trailing_window") and S1's window as (d > t - span),
the production generator's logs equal the logs taken at the start, in both worlds. The strength window
as (d > t - 28) is included, so the same holds with it. So is
the training-history term at rho = 1 (VOLUME_ECONOMY_HISTORY_RATIO; at rho = 1 every state is the
earlier tree's, bit for bit, tests/test_history_term.py T1), and the fitness gain's scale is already at its
neutral k = 1 by default. Tests whose pins are the logs of an
earlier tree ("at rate zero the log equals today's") call neutralize() so that their pins keep
meaning what they were written to mean, as is done for the overrun (OVERRUN_RATE = 0.0).
"""
from __future__ import annotations

import inspect
import textwrap

from src.simulation import adherence_model as am
from src.simulation import ground_truth_physiology as gt

# PhysiologyTracker.state_at with the strength
# window (d > t_day - STRENGTH_FREQUENCY_WINDOW_D). Built from the source as it stands, with
# that one comparison changed (asserted once), and run in the module's own globals, so every later setting is read.
_STRENGTH_BUILT = "in_window = sum(1 for d in self._strength_days if d >= t_day - STRENGTH_FREQUENCY_WINDOW_D)"
_SRC = textwrap.dedent(inspect.getsource(gt.PhysiologyTracker.state_at))
assert _SRC.count(_STRENGTH_BUILT) == 1, "the strength window's line is not the one built"
_NS: dict = {}
exec(compile(_SRC.replace(_STRENGTH_BUILT, _STRENGTH_BUILT.replace(">=", ">")), gt.__file__, "exec"),
     gt.__dict__, _NS)
state_at_strength_as_it_read = _NS["state_at"]


def running_km_per_week_as_it_read(self, t_day, convention=None):
    """PhysiologyTracker.running_km_per_week with the window (d > t_day - span); the rest is as
    built."""
    c = gt.VOLUME_ECONOMY_K_CONVENTION if convention is None else convention
    if c == "block_to_date":
        floor = gt.STRENGTH_FREQUENCY_WINDOW_D if self.baseline_weekly_km is not None else 1.0
        span = max(t_day, floor)
        k = self._run_km_total * 7.0 / span
    else:
        if c not in gt.VOLUME_ECONOMY_K_CONVENTIONS:
            raise ValueError(f"unknown K convention {c!r}")
        span = gt.STRENGTH_FREQUENCY_WINDOW_D if c == "trailing_28d" else gt.RUNNING_WINDOW_D
        k = sum(km for d, km in self._run_km if d > t_day - span) * 7.0 / span
    fill = self.pre_block_fill(t_day, span)
    return k + fill if fill else k


def neutralize(monkeypatch, s1: bool = True, strength: bool = True, history: bool = True) -> None:
    """The taper factor, per-runner rate and fade at their neutral values; with s1, S1's window as (d > t - span); with
    strength, the strength window as (d > t - 28); with history, the training-history term at rho = 1.
    """
    if strength:
        monkeypatch.setattr(gt.PhysiologyTracker, "state_at", state_at_strength_as_it_read)
    if history:   # read at each tracker's construction, so set before any cohort is built
        monkeypatch.setattr(gt, "VOLUME_ECONOMY_HISTORY_RATIO", 1.0)
    monkeypatch.setattr(am, "TAPER_BADWEEK_FACTOR", 1.0)
    monkeypatch.setattr(am, "bad_week_propensity", lambda runner_id: 1.0)
    monkeypatch.setattr(gt, "VOLUME_ECONOMY_FADE_CONVENTION", "trailing_window")
    if s1:
        monkeypatch.setattr(gt.PhysiologyTracker, "running_km_per_week", running_km_per_week_as_it_read)
