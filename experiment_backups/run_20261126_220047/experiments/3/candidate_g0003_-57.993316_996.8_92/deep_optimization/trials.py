"""Generate local construction-time trials from immutable handoff; no graph rewrite."""
from pathlib import Path
import importlib.util
import json
import numpy as np
from gate_cost import evaluate as cost_eval

ROOT = Path('/home/guoliang/multiplier')
DIR = ROOT / 'experiments/3/candidate_g0003_0004/deep_optimization'
BASE = (DIR.parent / 'partial_product_candidate.py').read_text()
DIR.mkdir(parents=True, exist_ok=True)
STIMULUS = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
SAMPLE = [tuple(map(int, row)) for row in STIMULUS[::101][:10500]]

def load(path):
    spec = importlib.util.spec_from_file_location('trial_' + path.stem + str(path.stat().st_size), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base_path = DIR.parent / 'partial_product_candidate.py'
base_module = load(base_path)
ref = base_module.build_circuit().simulate_many(SAMPLE)

variants = {}
old = 'all_columns[col].append(one)'
for variant, replacement in [('constant_front', 'all_columns[col].insert(0, one)'), ('constant_middle', 'all_columns[col].insert(len(all_columns[col]) // 2, one)'), ('constant_before_last', 'all_columns[col].insert(-1, one)')]:
    assert BASE.count(old) == 1
    variants[variant] = BASE.replace(old, replacement)

# Exact 3:2 compressor with constant paired first, avoiding expensive full adders.
old = 'x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)'
replacement = '''if self._one in bucket and len(bucket) >= 3:
                    bucket.remove(self._one)
                    x, y, z = bucket.pop(0), bucket.pop(0), self._one
                else:
                    x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)'''
assert BASE.count(old) == 1
variants['constant_first_compress'] = BASE.replace(old, replacement)

old = 'self._and(negative, self._or(one, two))'
replacement = 'self._and(negative, self._or(one, self._xor(h, m)))'
assert BASE.count(old) == 1
variants['selector_guard'] = BASE.replace(old, replacement)

old = 'self._and(self._not(self._and(q_bits[2 * step], q_bits[2 * step - 1])), q)'
replacement = 'self._and(self._or(self._not(q_bits[2 * step]), self._not(q_bits[2 * step - 1])), q)'
assert BASE.count(old) == 1
variants['booth_guard_demorgan'] = BASE.replace(old, replacement)

old = 'self._and(negative, self._or(one, two))'
replacement = 'self._and(negative, self._not(self._and(m, low)))'
assert BASE.count(old) == 1
variants['booth_guard_factored'] = BASE.replace(old, replacement)

old = 'self._or(self._and(one, mk), self._and(negative, self._not(mk)))'
replacement = 'self._mux_xor(one, mk, negative, self._not(mk), zero)'
assert BASE.count(old) == 1
variants['top_row_mux'] = BASE.replace(old, replacement)

old = '''self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3]))'''
replacement = '''self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),
                                      self._and(d[0], c[3]))'''
assert BASE.count(old) == 1
variants['compensation_factor'] = BASE.replace(old, replacement)

old = 'x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)'
assert BASE.count(old) == 1
for col in (4, 5, 6, 10, 11):
    replacement = f'''if col == {col}:
                    x, y, z = bucket.pop(), bucket.pop(), bucket.pop()
                else:
                    x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)'''
    variants[f'column_{col}_reverse'] = BASE.replace(old, replacement)

old = 'carry = self._and(self._or(x, y), self._or(carry, xy))'
assert BASE.count(old) == 1
variants['carry_distributive'] = BASE.replace(old, 'carry = self._or(xy, self._and(self._or(x, y), carry))')
variants['carry_mux'] = BASE.replace(old, 'carry = self._mux_xor(x, y, carry, self._xor(x, y), zero)')

for name, source in variants.items():
    path = DIR / (name + '.py')
    path.write_text(source)
    try:
        module = load(path)
        circuit = module.build_circuit()
        result = cost_eval(module)
        raw = circuit.simulate_many(SAMPLE)
        result['raw_equal_subset'] = raw == ref
        result['raw_different_subset'] = sum(x != y for x, y in zip(raw, ref))
        print(json.dumps({'trial': name, **result}), flush=True)
    except Exception as exc:
        print(json.dumps({'trial': name, 'error': repr(exc)}), flush=True)
