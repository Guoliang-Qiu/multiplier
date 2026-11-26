"""Sample-based raw-output comparison, never a formal equivalence proof."""
import importlib.util
import numpy as np
from pathlib import Path

def build(path):
    spec = importlib.util.spec_from_file_location('comparison_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()

root = Path('/home/guoliang/multiplier')
p = build(root / 'generations/15/candidate_g0015_-57.704258_958_91.py')
c = build(root / 'experiments/15/candidate_g0015_0010/trial7.py')
samples = np.load(root / 'stimulus.npy', allow_pickle=False)
inputs = [tuple(map(int, row)) for row in samples]
a = p.simulate_many(inputs)
b = c.simulate_many(inputs)
print({'total': len(a), 'raw_mismatches': sum(x != y for x, y in zip(a, b)),
       'parent_cost': p.gatecost().total, 'child_cost': c.gatecost().total,
       'parent_slots': p.partial_product_count, 'child_slots': c.partial_product_count})
