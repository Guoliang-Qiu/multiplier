"""Generate local low-boundary construction trials from immutable parent."""
from pathlib import Path
import subprocess
root = Path('/home/guoliang/multiplier')
base = root / 'experiments/4/candidate_g0004_0000'
out = base / 'deep_optimization'
out.mkdir(exist_ok=True)
source = (base / 'parent.py').read_text()
needle = '''                outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])
'''
assert source.count(needle) == 1
variants = {
    'round_or': '''                if col == 6 and len(bucket) == 2:
                    u, v = bucket
                    outputs.append(self._or(u, v))
                    carry = self._and(u, v)
                else:
                    outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                    if len(bucket) > 1:
                        carry = self._and(bucket[0], bucket[1])
''',
    'round_and': '''                if col == 6 and len(bucket) == 2:
                    u, v = bucket
                    carry = self._and(u, v)
                    outputs.append(carry)
                else:
                    outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                    if len(bucket) > 1:
                        carry = self._and(bucket[0], bucket[1])
''',
    'round_first': '''                if col == 6 and len(bucket) == 2:
                    u, v = bucket
                    outputs.append(u)
                    carry = self._and(u, v)
                else:
                    outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                    if len(bucket) > 1:
                        carry = self._and(bucket[0], bucket[1])
''',
    'round_second': '''                if col == 6 and len(bucket) == 2:
                    u, v = bucket
                    outputs.append(v)
                    carry = self._and(u, v)
                else:
                    outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                    if len(bucket) > 1:
                        carry = self._and(bucket[0], bucket[1])
''',
    'round_zero': '''                if col == 6 and len(bucket) == 2:
                    u, v = bucket
                    outputs.append(zero)
                    carry = self._and(u, v)
                else:
                    outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                    if len(bucket) > 1:
                        carry = self._and(bucket[0], bucket[1])
''',
}
for name, code in variants.items():
    new = source.replace(needle, code)
    assert new != source
    new = new.replace('    def _build_outputs(self):', '    def _build_outputs(self):\n        # Joint low-boundary output-six rounding and carry-seven prediction.')
    path = out / f'{name}.py'
    path.write_text(new)
    result = subprocess.run(['python', str(root / 'gate_cost.py'), str(path)], capture_output=True, text=True)
    print(name, result.returncode, result.stdout.strip(), result.stderr.strip(), flush=True)
