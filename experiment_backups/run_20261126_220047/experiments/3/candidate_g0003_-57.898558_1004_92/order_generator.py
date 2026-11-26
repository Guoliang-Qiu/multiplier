"""Explore compressor ordering for exact arithmetic and cheaper sharing."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'top_rewrite.py').read_text()
old='''        self._compress_columns_reference()'''
assert old in s
# Preserve order/meaning at columns 4/5; tune only the downstream reduction.
for name,selection in {
 'fifo':'x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)',
 'mixed':'x, y, z = bucket.pop(0), bucket.pop(), bucket.pop()',
 'center':'x, y, z = bucket.pop(len(bucket)//2), bucket.pop(len(bucket)//2), bucket.pop(len(bucket)//2)',
}.items():
    code='''        # Exact 3:2 reductions; choose a new triplet ordering to share cones.
        for col in range(6, OUT_TOTAL):
            bucket = self._columns[col]
            while len(bucket) >= 3:
                '''+selection+'''
                total, carry = self._add3(x, y, z)
                bucket.append(total)
                if col + 1 < OUT_TOTAL:
                    self._columns[col + 1].append(carry)'''
    (p/('order_'+name+'.py')).write_text(s.replace(old,code))
