"""Reproducible structural cross-column probe; original candidates stay intact."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gate_cost

OUT = Path(__file__).resolve().parent
source = next((ROOT / 'future_solutions').glob('candidate_pareto_950_*'))
text = source.read_text()
parent = OUT / 'parent.py'
if parent.exists():
    assert parent.read_text() == text
else:
    parent.write_text(text)

# Structural premise: two actual ONE slots in column 4, after compensation.
# 16 + 16 = 0*16 + 1*32; stage B preserves slot count, stage C removes zero.
needle = '        columns[4].append(one)\n        return columns'
assert text.count(needle) == 1
records = []
for stage in ('parent', 'reencoded', 'merged'):
    path = OUT / (stage + '.py')
    if stage != 'parent':
        replacement = '''        columns[4].append(one)
        assert columns[4].count(one) == 2
        columns[4].remove(one)
        columns[4].remove(one)
'''
        if stage == 'reencoded':
            replacement += '        columns[4].append(zero)\n'
        replacement += '        columns[5].append(one)\n        return columns'
        path.write_text(text.replace(needle, replacement))
    module = gate_cost.load_module(path)
    result = gate_cost.evaluate(module)
    c = module.Candidate()
    cols = c._product_columns(*c.setup())
    record = dict(stage=stage, file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  column_heights=list(map(len, cols)), **result)
    records.append(record)
    print(json.dumps(record), flush=True)
(OUT / 'costs.json').write_text(json.dumps(records, indent=2) + '\n')
