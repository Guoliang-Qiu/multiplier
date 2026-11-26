"""Generate local output-cone variants from the frozen parent, no DAG rewriting."""
from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0001')
base=(root/'parent.py').read_text()
out=root/'deep_optimization'
needle='outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))'
assert base.count(needle)==1
for col in range(7,19):
 replacement=f'outputs.append(self._or(bucket[0], carry) if col < 7 else (self._gate("XOR", bucket[0], carry) if col == {col} else self._xor(bucket[0], carry)))'
 (out/f'xor_output_{col}.py').write_text(base.replace(needle,replacement))
needle2='outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))'
assert base.count(needle2)==1
(out/'xor_output_6.py').write_text(base.replace(needle2,'outputs.append(bucket[0] if len(bucket) == 1 else (self._gate("XOR", bucket[0], bucket[1]) if col == 6 else self._xor(bucket[0], bucket[1])))'))
