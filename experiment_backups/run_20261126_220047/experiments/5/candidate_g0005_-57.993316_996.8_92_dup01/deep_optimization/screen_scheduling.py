"""Screen a single-column full-adder input permutation."""
from pathlib import Path
import json
import sys
sys.path.insert(0, '/home/guoliang/multiplier')
from gate_cost import evaluate, load_module
root = Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0003/deep_optimization')
parent = (root.parent / 'parent.py').read_text()
needle = '                total, carry = self._add3(x, y, z)'
results = []
for col in range(4, 19):
    for permutation in ('xzy', 'yxz', 'yzx'):
        replacement = (f'                if col == {col}:\n'
                       f'                    total, carry = self._add3({", ".join(permutation)})\n'
                       '                else:\n'
                       '                    total, carry = self._add3(x, y, z)')
        source = parent.replace(needle, replacement)
        path = root / f'permutation_{col}_{permutation}.py'
        path.write_text(source)
        try:
            res = evaluate(load_module(path))
            results.append({'column': col, 'permutation': permutation, **res})
        except Exception as exc:
            results.append({'column': col, 'permutation': permutation, 'error': repr(exc)})
(root / 'scheduling_costs.json').write_text(json.dumps(results, indent=2))
for record in results:
    if record.get('gate_cost') != 996.8:
        print(record)
