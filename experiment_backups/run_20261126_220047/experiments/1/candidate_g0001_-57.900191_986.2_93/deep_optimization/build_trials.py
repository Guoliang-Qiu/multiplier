"""Build local output-boundary construction trials from the immutable parent."""
from pathlib import Path
p = Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0005')
s = (p / 'parent.py').read_text()
t = p / 'deep_optimization'
needle = 'outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))'
assert s.count(needle) == 1
# The first multi-bit bucket is column six; change only its rounding predicate.
for name, expr in [('round_or', 'self._or(bucket[0], bucket[1])'), ('round_and', 'self._and(bucket[0], bucket[1])'), ('round_first', 'bucket[0]'), ('round_second', 'bucket[1]')]:
 new = s.replace(needle, 'outputs.append(bucket[0] if len(bucket) == 1 else ' + expr + ')')
 path = t / (name + '.py')
 assert not path.exists()
 path.write_text(new)
 print(path)
