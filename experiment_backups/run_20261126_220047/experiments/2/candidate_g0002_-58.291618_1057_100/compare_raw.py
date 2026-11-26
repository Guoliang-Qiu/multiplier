"""Compare two circuits' raw outputs on the configured external stimulus."""
import importlib.util
import numpy as np
import sys
sys.path.insert(0, '/home/guoliang/open_question_solver')

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()

inputs = np.load('/home/guoliang/multiplier/stimulus.npy', allow_pickle=False)
a = load(sys.argv[1], 'first')
b = load(sys.argv[2], 'second')
for start in range(0, len(inputs), 4096):
    sample = [tuple(map(int, row)) for row in inputs[start:start + 4096]]
    x, y = a.simulate_many(sample), b.simulate_many(sample)
    if x != y:
        print('RAW MISMATCH', start, sum(i != j for i,j in zip(x,y)))
        sys.exit(1)
print('Raw outputs equal on', len(inputs), 'configured stimuli')
