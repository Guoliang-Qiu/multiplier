"""Offline local boundary screening against the configured external stimulus."""
from pathlib import Path
import importlib.util
import json
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/2/candidate_g0002_0005/deep_optimization'
PARENT = (HERE.parent / 'parent.py').read_text()
STIM = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
SAMPLES = np.asarray(STIM[::128], dtype=np.int64)
REF = (SAMPLES[:, 0] * SAMPLES[:, 1] + SAMPLES[:, 2] * SAMPLES[:, 3]).astype(float) / 128


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()


base = load(HERE.parent / 'parent.py', 'frozen_parent')
base_raw = np.asarray(base.simulate_many(SAMPLES.tolist()), dtype=np.int64)
old = '''                outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])'''
assert PARENT.count(old) == 1
# Explicitly local replacements at the two-input col-6 interface (the parent has
# empty cols 0..3 and one bit in each of cols 4 and 5). The two inputs x,y
# determine rounding predicate x XOR y and carry x AND y into bit 7.
changes = {
    'direct_xor': 'self._gate("XOR", bucket[0], bucket[1])',
    'round_or': 'self._or(bucket[0], bucket[1])',
    'round_and': 'self._and(bucket[0], bucket[1])',
    'round_first': 'bucket[0]',
    'round_second': 'bucket[1]',
    'round_not_or': 'self._not(self._or(bucket[0], bucket[1]))',
}
results = []
for name, expression in changes.items():
    replacement = old.replace('self._xor(bucket[0], bucket[1])', expression)
    src = PARENT.replace(old, replacement)
    path = HERE / f'{name}.py'
    path.write_text(src)
    circuit = load(path, f'trial_{name}')
    circuit.validate()
    raw = np.asarray(circuit.simulate_many(SAMPLES.tolist()), dtype=np.int64)
    residual = REF - np.floor(raw / 128 + 0.5)
    evm = 20 * np.log10(np.linalg.norm(residual) / np.linalg.norm(REF))
    result = dict(name=name, path=str(path), cost=circuit.gatecost().total,
                  slots=circuit.partial_product_count, screen_evm=evm,
                  screen_rmse=float(np.sqrt(np.mean(residual**2))),
                  screen_bias=float(np.mean(REF - raw / 128)),
                  screen_max=float(np.max(np.abs(residual))),
                  raw_differences=int(np.count_nonzero(raw != base_raw)))
    results.append(result)
    print(json.dumps(result), flush=True)
(HERE / 'screen_results.json').write_text(json.dumps(results, indent=2) + '\n')
