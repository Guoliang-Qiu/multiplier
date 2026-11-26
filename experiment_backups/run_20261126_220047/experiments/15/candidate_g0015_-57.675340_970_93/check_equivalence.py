"""Check algebraic fusion against parent on the exact configured workload."""
import importlib.util
import sys
import numpy as np
sys.path.insert(0, '/home/guoliang/open_question_solver')
base = '/home/guoliang/multiplier/'
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, base+path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.build_circuit()
original = load('original', 'generations/15/candidate_g0015_-57.711990_970.2_91.py')
optimized = load('optimized', 'experiments/15/candidate_g0015_0009/factor_booth.py')
stim = np.load(base+'stimulus.npy', mmap_mode='r')
for start in range(0, len(stim), 32768):
    batch = stim[start:start+32768].tolist()
    left = original.simulate_many(batch)
    right = optimized.simulate_many(batch)
    if left != right:
        ix = next(i for i,(x,y) in enumerate(zip(left,right)) if x!=y)
        raise AssertionError((start+ix, batch[ix],left[ix],right[ix]))
print('Equal raw outputs on',len(stim),'configured samples')
