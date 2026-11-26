"""Sample-only raw equivalence check on the evaluator's configured workload."""
from pathlib import Path
import numpy as np
import gate_cost

root = Path('/home/guoliang/multiplier')
base = root / 'generations/8/candidate_g0008_-57.652772_965.2_91.py'
trial = root / 'experiments/8/candidate_g0008_0010/trial_g.py'
samples = np.load(root / 'stimulus.npy', allow_pickle=False)
inputs = [tuple(map(int, row)) for row in samples]
a = gate_cost.load_module(base).build_circuit()
b = gate_cost.load_module(trial).build_circuit()
a.validate(); b.validate()
x = a.simulate_many(inputs)
y = b.simulate_many(inputs)
print('raw_equal', x == y, 'mismatch_count', sum(p != q for p, q in zip(x, y)),
      'cases', len(x), 'parent_cost', a.gatecost().total,
      'trial_cost', b.gatecost().total)
