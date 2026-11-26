"""Deadline-bound deterministic wide-slot heuristic search; never reset persisted start."""
import json
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CLOCK = ROOT / 'clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800, 'seed': 901}) + '\n')
clock = json.loads(CLOCK.read_text())
start, deadline = clock['start'], clock['deadline']
def remaining():
    return deadline - time.monotonic()
def check():
    if remaining() <= 0:
        raise TimeoutError('original search deadline reached')
