"""Evaluate bounded compressor-order local rewrites against the frozen parent."""
from pathlib import Path
import importlib.util
import json
import numpy as np

root = Path('/home/guoliang/multiplier')
here = root / 'experiments/5/candidate_g0005_0007/deep_optimization'
parent_source = (here.parent / 'parent.py').read_text()
start = parent_source.index('    def _compress_columns(self):')
end = parent_source.index('    def _build_outputs(self):', start)
original = parent_source[start:end]
variants = {
    'last_three': '''        # Exact 3:2 compression; locally choose the last available triplet.\n        for col in range(19):\n            bucket = self._columns[col]\n            while len(bucket) >= 3:\n                x, y, z = bucket.pop(), bucket.pop(), bucket.pop()\n                total, carry = self._add3(x, y, z)\n                bucket.append(total)\n                if col < 18:\n                    self._columns[col + 1].append(carry)\n''',
    'constants_first': '''        # Exact 3:2 compression; fold local constants before other triplets.\n        for col in range(19):\n            bucket = self._columns[col]\n            while len(bucket) >= 3:\n                consts = [n for n in bucket if n in (self._zero, self._one)]\n                if consts:\n                    chosen = consts + [n for n in bucket if n not in (self._zero, self._one)]\n                    for n in chosen[:3]:\n                        bucket.remove(n)\n                    x, y, z = chosen[:3]\n                else:\n                    x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)\n                total, carry = self._add3(x, y, z)\n                bucket.append(total)\n                if col < 18:\n                    self._columns[col + 1].append(carry)\n''',
    'reverse_buckets': '''        # Exact 3:2 compression; reverse just each column's local scheduling.\n        for col in range(19):\n            bucket = self._columns[col]\n            while len(bucket) >= 3:\n                x, y, z = bucket.pop(), bucket.pop(), bucket.pop()\n                total, carry = self._add3(x, y, z)\n                bucket.insert(0, total)\n                if col < 18:\n                    self._columns[col + 1].append(carry)\n''',
    'zeros_first': '''        # Exact 3:2 compression; prioritize explicit zero carry bits.\n        for col in range(19):\n            bucket = self._columns[col]\n            while len(bucket) >= 3:\n                if self._zero in bucket:\n                    bucket.remove(self._zero)\n                    x, y, z = self._zero, bucket.pop(0), bucket.pop(0)\n                else:\n                    x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)\n                total, carry = self._add3(x, y, z)\n                bucket.append(total)\n                if col < 18:\n                    self._columns[col + 1].append(carry)\n''',
}
subset = np.load(root/'stimulus.npy', mmap_mode='r')[np.linspace(0,1050623,4096,dtype=int)]
inputs = [tuple(map(int, row)) for row in subset]
def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_circuit()
base = load(here.parent/'parent.py','base')
base_raw = base.simulate_many(inputs)
results = {}
for name, body in variants.items():
    path = here/f'{name}.py'
    path.write_text(parent_source.replace(original,'    def _compress_columns(self):\n'+body+'\n'))
    circuit = load(path,name)
    raw = circuit.simulate_many(inputs)
    results[name] = {'gate_cost':circuit.gatecost().total,
                     'partial_product_count':circuit.partial_product_count,
                     'sample_raw_mismatches':sum(x!=y for x,y in zip(raw,base_raw)),
                     'sample_size':len(inputs)}
    print(name,results[name],flush=True)
(here/'compression_screen.json').write_text(json.dumps(results,indent=2)+'\n')
