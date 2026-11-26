"""Compare full configured-workload raw outputs for equivalent row-cell rewrite."""
from pathlib import Path
import importlib.util
import numpy as np
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
ROOT = Path('/home/guoliang/multiplier')
PATHS = [ROOT / 'generations/7/candidate_g0007_-57.852783_969.2_93.py', ROOT / 'experiments/7/candidate_g0007_0009/row_direct.py']
def build(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    circuit = module.build_circuit()
    circuit.validate()
    print(name, circuit.gatecost().total, circuit.partial_product_count, flush=True)
    return circuit
x, y = (build(p, 'candidate_' + str(i)) for i, p in enumerate(PATHS))
samples = np.load(ROOT / 'stimulus.npy', allow_pickle=False)
count = 0
for start in range(0, len(samples), 4096):
    block = samples[start:start + 4096].tolist()
    count += sum(a != b for a, b in zip(x.simulate_many(block), y.simulate_many(block)))
print('raw_mismatches', count, 'sample_count', len(samples), flush=True)
assert count == 0
