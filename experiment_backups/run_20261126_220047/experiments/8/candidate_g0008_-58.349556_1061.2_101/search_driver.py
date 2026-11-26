"""Deadline-safe deterministic wide-slot search driver (recovery snapshot).

The original parent freeze predates this recovery by more than thirty minutes.
Its filesystem timestamp bounds the original search start from above, so the
monotonic deadline below is conservatively expired. Never reset this clock.
No new trials may begin after the deadline; the verified parent is retained.
"""
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'parent.py'
BUDGET_SECONDS = 30 * 60
# Reconstruct a conservative monotonic bound from the existing frozen parent.
# This is NOT a fresh search start.
RECOVERY_WALL = time.time()
RECOVERY_MONOTONIC = time.monotonic()
CLOCK = HERE / 'search_clock.json'
if CLOCK.exists():
    previous = json.loads(CLOCK.read_text())
    START = previous['start_monotonic_upper_bound']
    DEADLINE = previous['deadline_monotonic_upper_bound']
else:
    START = RECOVERY_MONOTONIC - max(0., RECOVERY_WALL - PARENT.stat().st_mtime)
    DEADLINE = START + BUDGET_SECONDS
SEED = 80000
MAX_TRIALS = 80


def main():
    state = {
        'seed': SEED, 'max_trials': MAX_TRIALS,
        'start_monotonic_upper_bound': START, 'deadline_monotonic_upper_bound': DEADLINE,
        'parent_freeze_wall_time': PARENT.stat().st_mtime,
        'recovery_wall_time': RECOVERY_WALL,
        'search_budget_seconds': BUDGET_SECONDS,
        'trials': [],
        'status': 'deadline_expired_before_recovery' if time.monotonic() >= DEADLINE
                  else 'recovered_before_deadline_no_trials',
    }
    (HERE / 'search_clock.json').write_text(json.dumps(state, indent=2) + '\n')
    if time.monotonic() >= DEADLINE:
        return
    # Recovery does not restart the original exploration or run new trials.


if __name__ == '__main__':
    main()
