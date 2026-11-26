"""Generate targeted FIFO carry-only and product digit alternatives."""
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/deep_optimization')
s=(r.parent/'parent.py').read_text()
old='''                total, carry = self._add3(x, y, z)
                bucket.append(total)'''
assert s.count(old)==1
carry='''                if col == 4 and not bucket:
                    # Column 4 is masked; only the final compressor carry is live.
                    carry = self._and(self._or(x, z), self._or(y, self._and(x, z)))
                    total = self._zero
                else:
                    total, carry = self._add3(x, y, z)
                bucket.append(total)'''
# Guard the last compressor specifically: 3 pre-pop leaves empty bucket.
assert s.count('cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))')==1
v={
 'carry4':s.replace(old,carry),
 'carry4_zero':s.replace(old,carry).replace('        columns[4].append(zero)\n',''),
 'guard_factor':s.replace('cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))','cell_neg = negative if step == 0 else self._and(negative, self._or(self._not(m), low))'),
}
for name,source in v.items():
 d=r/name;d.mkdir(exist_ok=True);(d/'candidate.py').write_text(source)
