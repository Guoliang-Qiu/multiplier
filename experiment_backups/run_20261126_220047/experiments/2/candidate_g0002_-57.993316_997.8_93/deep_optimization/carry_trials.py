"""Produce exact carry-only construction variants at observed masked column."""
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/deep_optimization');s=(r.parent/'parent.py').read_text()
old='''                total, carry = self._add3(x, y, z)
                bucket.append(total)'''
assert s.count(old)==1
replacement='''                if col == 5 and len(bucket) == 0:
                    # Only the carry from the final masked low-column 3:2 is observable.
                    carry = self._and(self._or(x, z), self._or(y, self._and(x, z)))
                    total = self._zero
                else:
                    total, carry = self._add3(x, y, z)
                bucket.append(total)'''
out_old='''            elif len(bucket) == 1:
                total, carry = self._ha(bucket[0], carry)
                outputs.append(total)
            else:'''
out_new='''            elif len(bucket) == 1:
                total, carry = self._ha(bucket[0], carry)
                outputs.append(total)
            elif col == 5:
                # Masked final sum: keep only the carry into observed bit 6.
                x, y = bucket
                xy = self._and(x, y)
                carry = self._and(self._or(x, y), self._or(carry, xy))
                outputs.append(zero)
            else:'''
assert s.count(out_old)==1
vs={'carry5compress':s.replace(old,replacement),'carry5out':s.replace(out_old,out_new)}
vs['both_carry']=vs['carry5compress'].replace(out_old,out_new)
vs['both_carry_zero']=vs['both_carry'].replace('        columns[4].append(zero)\n','')
for n,t in vs.items():
 d=r/n;d.mkdir(exist_ok=True);(d/'candidate.py').write_text(t)
