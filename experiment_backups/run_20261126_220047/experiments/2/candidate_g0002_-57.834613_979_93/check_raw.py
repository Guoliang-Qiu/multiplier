"""Compare raw Q4.14 output vectors on the configured stimulus."""
import sys
from pathlib import Path
sys.path.insert(0, '/home/guoliang/multiplier')
import gate_cost
import numpy as np
samples = np.load('/home/guoliang/multiplier/stimulus.npy', allow_pickle=False)
root = Path('/home/guoliang/multiplier')
p = gate_cost.load_module(root / 'generations/2/candidate_g0002_-57.834613_963.2_93.py').build_circuit()
q = gate_cost.load_module(root / 'experiments/2/candidate_g0002_0010/trial_selector.py').build_circuit()
x = [tuple(map(int, row)) for row in samples]
a = p.simulate_many(x)
b = q.simulate_many(x)
print('sample-based raw equality:', a == b, 'differences:', sum(i != j for i, j in zip(a,b)), 'samples:', len(x))
