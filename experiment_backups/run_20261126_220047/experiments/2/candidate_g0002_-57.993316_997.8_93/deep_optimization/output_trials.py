"""Probe localized final-adder operand ordering without changing arithmetic."""
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/deep_optimization');s=(r/'both_carry_zero'/'candidate.py').read_text()
old='''                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)'''
assert s.count(old)==1
for col in range(6,18):
 for name,args in (('swap','bucket[1], bucket[0], carry'),('rotate','carry, bucket[0], bucket[1]'),('rotate2','bucket[0], carry, bucket[1]')):
  t=s.replace(old,f'''                if col == {col}:
                    total, carry = self._add3({args})
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)''')
  d=r/f'output_{col}_{name}';d.mkdir(exist_ok=True);(d/'candidate.py').write_text(t)
