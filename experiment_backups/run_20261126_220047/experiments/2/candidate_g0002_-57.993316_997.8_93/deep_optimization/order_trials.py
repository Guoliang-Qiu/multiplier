"""Test single-column compressor operand order as controlled local cone changes."""
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/deep_optimization')
s=(r/'both_carry_zero'/'candidate.py').read_text()
old='''                else:
                    total, carry = self._add3(x, y, z)
                bucket.append(total)'''
assert s.count(old)==1
for col in range(6,18):
 for kind,triplet in [('rotate','y, z, x'),('swap','x, z, y')]:
  n=f'order_{col}_{kind}'
  repl=f'''                else:
                    if col == {col}:
                        total, carry = self._add3({triplet})
                    else:
                        total, carry = self._add3(x, y, z)
                bucket.append(total)'''
  d=r/n;d.mkdir(exist_ok=True);(d/'candidate.py').write_text(s.replace(old,repl))
