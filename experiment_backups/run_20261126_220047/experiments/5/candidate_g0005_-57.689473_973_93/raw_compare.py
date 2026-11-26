"""Compare raw outputs on the mandated external stimulus for exact local rewrites."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, '/home/guoliang/multiplier')
import gate_cost
root = Path('/home/guoliang/multiplier')
original = gate_cost.load_module(root/'generations/5/candidate_g0005_-58.026732_970.2_93.py').build_circuit()
optimized = gate_cost.load_module(root/'experiments/5/candidate_g0005_0010/fused_b_rows.py').build_circuit()
stimulus = np.load(root/'stimulus.npy',allow_pickle=False)
raw_original = original.simulate_many(stimulus.tolist())
raw_optimized = optimized.simulate_many(stimulus.tolist())
differences = sum(x != y for x, y in zip(raw_original,raw_optimized))
print('cases',len(stimulus),'raw_differences',differences,'costs',original.gatecost().total,optimized.gatecost().total,flush=True)
assert differences == 0
