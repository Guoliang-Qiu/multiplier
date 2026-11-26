"""Deterministic wide partial-product search; monotonic deadline persists across runs."""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLOCK = ROOT / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    deadline = start + 30 * 60
    clock = {'start': start, 'deadline': deadline, 'seed': 140004, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
start, deadline = clock['start'], clock['deadline']

def within_budget(reserve=0):
    return time.monotonic() + reserve < deadline

if __name__ == '__main__':
    print(json.dumps({'start':start,'deadline':deadline,'remaining':deadline-time.monotonic()}))
