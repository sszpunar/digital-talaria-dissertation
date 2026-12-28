"""The strength economy channel's trailing window: `d >= t - STRENGTH_FREQUENCY_WINDOW_D`, the strength days a
morning read at t has seen, [t - 28, t). A window of the form `d > t - 28` would hold only 27 days at a morning read.
  - _prune keeps every strength day the window counts at a morning read (it drops strength
       days at or before t_last - max(28, 7));
  - a constructed check: weekly strength on day index 7(w - 1) + 5, weeks 1 to 17, runs on the other days;
       the built count equals the count over [t - 28, t) at all 140 morning reads;
  - the generator's own path (SimulatedPhysiology.state, run_day's morning read) gives the same counts.
No arm is trained or run and no outcome is read.
"""
from __future__ import annotations

import pytest

from src.simulation import ground_truth_physiology as gt
from src.simulation import runner_physiology as rp

W = gt.STRENGTH_FREQUENCY_WINDOW_D
STRENGTH_DAYS = [7 * (w - 1) + 5 for w in range(1, 18)]     # day index 7(w - 1) + 5, weeks 1-17


@pytest.fixture(scope="module")
def params():
    return gt.draw_runner_physiology(gt.physiology_rng("strength-window-runner", 42), 45.0)


def _feed_and_read(params, read):
    """Strength on STRENGTH_DAYS, an easy run on every other day of weeks 1-17; each morning read before the day's
    session, as run_day reads. `read(tracker, t)` is called at t = 0..139."""
    tr = gt.PhysiologyTracker(params, baseline_weekly_km=50.0)
    out = []
    for t in range(140):
        out.append(read(tr, float(t)))
        if t in STRENGTH_DAYS:
            tr.add(gt.ExecutedSession.strength(float(t)))
        elif t < 119:
            tr.add(gt.ExecutedSession.run(float(t), 45.0, 3, 5.0, 3.0))
    return out


def _seen(t):
    return sum(1 for d in STRENGTH_DAYS if t - W <= d < t)


def test_prune_keeps_every_strength_day_a_morning_read_counts(params):
    def read(tr, t):
        kept = set(tr._strength_days)
        want = {float(d) for d in STRENGTH_DAYS if t - W <= d < t}
        return want - kept
    missing = _feed_and_read(params, read)
    assert all(not m for m in missing), [(t, sorted(m)) for t, m in enumerate(missing) if m]
    assert sum(_seen(t) for t in range(140)) > 0, "no strength day in any window: the check would not bite"


def test_the_built_count_equals_the_count_over_t_minus_28_to_t_at_all_140_reads(params):
    def read(tr, t):
        return tr.state_at(t).strength_frequency_per_week * W / 7.0
    built = _feed_and_read(params, read)
    differ = [t for t in range(140) if round(built[t], 9) != _seen(t)]
    assert differ == [], differ
    # the boundary reads named above (t = 33: a strength day exactly 28 days back, day 5) are in the window
    assert _seen(33) == 4 and round(built[33], 9) == 4
    # the reads with a strength day exactly at t - 28, where `>` and `>=` differ
    assert sum(1 for t in range(140) if any(d == t - W for d in STRENGTH_DAYS)) == 16


def test_the_gain_follows_the_count(params):
    """The strength economy gain at a boundary read is the credit at the counted frequency (saturation 2/week)."""
    def read(tr, t):
        s = tr.state_at(t)
        return s.economy_gain, s.strength_frequency_per_week
    got = _feed_and_read(params, read)
    credit = gt.strength_economy_credit(params, gt.STRENGTH_SPEED_REFERENCE_KMH)
    for t in (33, 40, 47, 131, 138):
        gain, per_week = got[t]
        want = credit * min(_seen(t) * 7.0 / W, gt.STRENGTH_SATURATION_SESSIONS) / gt.STRENGTH_SATURATION_SESSIONS
        assert per_week == pytest.approx(_seen(t) * 7.0 / W, rel=1e-12)
        assert gain == pytest.approx(want, rel=1e-12), t


def test_the_generators_own_morning_read_gives_the_same_counts():
    """Through SimulatedPhysiology: state(week, day) is the morning read run_day takes; record() adds the session."""
    from src.data_gen.profile_generator import build_profiles
    phys = rp.SimulatedPhysiology.for_profile(build_profiles(1)[0])
    got = []
    for t in range(140):
        w, d = t // 7 + 1, t % 7 + 1
        got.append(phys.state(w, d).strength_frequency_per_week * W / 7.0)
        if t in STRENGTH_DAYS:
            phys.record(w, d, "strength_train", 6, 0.0, 45.0, "full")
        elif t < 119:
            phys.record(w, d, "easy_run", 3, 5.0, 45.0, "full")
    assert [t for t in range(140) if round(got[t], 9) != _seen(t)] == []
