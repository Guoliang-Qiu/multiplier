"""Compare constructed trial and frozen baseline on the configured stimulus."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/guoliang/multiplier')
import eval as evaluator
root = Path('/home/guoliang/multiplier')
base = evaluator.load_module(root/'experiments/1/candidate_g0001_0001/parent.py').build_circuit()
trial = evaluator.load_module(root/'experiments/1/candidate_g0001_0001/deep_optimization/direct_fold.py').build_circuit()
samples = evaluator.load_stimulus(root/'stimulus.npy', num_inputs=4)
subset = samples.tolist()
ra = base.simulate_many(subset)
rb = trial.simulate_many(subset)
print('subset_size', len(subset), 'raw_mismatches', sum(x != y for x,y in zip(ra,rb)))
print('base_cost',base.gatecost().total,'trial_cost',trial.gatecost().total)
print('base_reachable',len(base._reachable_nodes()) if hasattr(base,'_reachable_nodes') else 'not exposed')
print('trial_reachable',len(trial._reachable_nodes()) if hasattr(trial,'_reachable_nodes') else 'not exposed')
