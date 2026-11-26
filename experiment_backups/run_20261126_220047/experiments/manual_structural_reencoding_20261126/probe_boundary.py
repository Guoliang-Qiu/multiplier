"""Directed constant-carry relocation and low-boundary scheduling experiments."""
from pathlib import Path
import concurrent.futures
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gate_cost

OUT = Path(__file__).resolve().parent / 'boundary'
OUT.mkdir(exist_ok=True)
base = (OUT.parent / 'parent.py').read_text()
needle = '        columns[4].append(one)\n        return columns'
# A carry can enter before the product rows, between AB/CD, or after both.
# These are semantic scheduling boundaries, not arbitrary permutations.
jobs = []
for keep_zero in (True, False):
    for position, index in [('before_products', 0), ('between_products', 3), ('after_products', 6)]:
        for exact_low in (False, True):
            name = f'{position}_zero{int(keep_zero)}_exact{int(exact_low)}'
            text = '''        columns[4].append(one)
        assert columns[4].count(one) == 2
        columns[4].remove(one)
        columns[4].remove(one)
'''
            if keep_zero:
                text += '        columns[4].append(zero)\n'
            text += f'        columns[5].insert({index}, one)\n        return columns'
            source = base.replace(needle, text)
            if exact_low:
                source = source.replace('MAJ_COLS = (0, 1, 2, 3, 4)', 'MAJ_COLS = (0, 1, 2, 3)')
            path = OUT / (name + '.py')
            path.write_text(source)
            cost = gate_cost.evaluate(gate_cost.load_module(path))
            jobs.append((path, cost))

def evaluate(job):
    path, cost = job
    start = time.monotonic()
    run = subprocess.run([sys.executable, str(ROOT / 'eval.py'), str(path),
                          '--stimulus-file', str(ROOT / 'stimulus.npy')],
                         capture_output=True, text=True, timeout=240)
    record = dict(name=path.stem, **cost, seconds=time.monotonic()-start)
    if run.returncode:
        record['failure'] = run.stderr
    else:
        record['evaluation'] = json.loads(run.stdout)
    path.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    return record

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    records = list(pool.map(evaluate, jobs))
(OUT / 'summary.json').write_text(json.dumps(records, indent=2)+'\n')
