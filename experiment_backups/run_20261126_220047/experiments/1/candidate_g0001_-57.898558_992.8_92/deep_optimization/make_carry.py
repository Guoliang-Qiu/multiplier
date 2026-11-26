"""Generate local compressor carry-only trial at discarded bit 4/5 boundary."""
from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0003/deep_optimization')
parent=(root.parent/'parent.py').read_text()
old='''    def _compress_columns(self):
        # The inherited exact reference compression uses the same LIFO order.
        self._compress_columns_reference()
'''
assert parent.count(old)==1
new='''    def _compress_columns(self):
        """Carry-only final compressor at discarded columns 4/5.

        The parent drops both low output sums and its final ripple starts at
        column 6; its col4/5 buckets finish as single bits.  Preserve every
        compressor carry and all upstream intermediate sums, but avoid the
        last otherwise-dead sum in each of these two columns.
        """
        for col in (4, 5):
            bucket = self._columns[col]
            while len(bucket) >= 3:
                x, y, z = bucket.pop(), bucket.pop(), bucket.pop()
                if len(bucket) == 0:
                    # At this last compression its sum has no downstream
                    # consumer; only the majority carry reaches col+1.
                    carry = self._or(self._and(x, y),
                                     self._and(z, self._or(x, y)))
                    total = self._zero
                else:
                    total, carry = self._add3(x, y, z)
                bucket.append(total)
                self._columns[col + 1].append(carry)
        self._compress_columns_reference()
'''
target=root/'exact_carry_only'/'candidate.py';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(parent.replace(old,new)); print(target)
