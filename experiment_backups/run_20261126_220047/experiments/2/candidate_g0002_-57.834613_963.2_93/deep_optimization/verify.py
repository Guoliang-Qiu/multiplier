"""Verify raw outputs and reachable graph for local factoring trial."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, '/home/guoliang/open_question_solver')
ROOT = Path('/home/guoliang/multiplier')
def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    circuit = mod.build_circuit()
    circuit.validate()
    return circuit
def reachable(c):
    seen = set()
    todo = list(c.output_ids)
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(c.nodes[n].inputs)
    return len(seen), {kind: sum(c.nodes[n].kind == kind for n in seen) for kind in ('AND', 'OR', 'NOT', 'XOR', 'MUX_XOR')}
base = load(ROOT/'experiments/2/candidate_g0002_0001/parent.py')
trial = load(ROOT/'experiments/2/candidate_g0002_0001/deep_optimization/factor.py')
s = np.load(ROOT/'stimulus.npy', allow_pickle=False)
subset = s.tolist()
result = {'sample_count': len(subset), 'subset_raw_equal': base.simulate_many(subset) == trial.simulate_many(subset),
          'parent_reachable': reachable(base), 'factor_reachable': reachable(trial),
          'parent_cost': base.gatecost().total, 'factor_cost': trial.gatecost().total,
          'parent_slots': base.partial_product_count, 'factor_slots': trial.partial_product_count}
print(json.dumps(result, sort_keys=True))
assert result['subset_raw_equal']
