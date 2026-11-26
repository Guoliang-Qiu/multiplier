from pathlib import Path
root=Path(__file__).resolve().parent
base=(root/'trial0.py').read_text()
start=base.index('    def _compress_columns(self):')
end=base.index('    def _build_outputs(self):',start)
for mode in ('const','duplicate','pair','balanced'):
    block='''    def _compress_columns(self):
        # Reorder equal-weight slots for constant folding and shared carry cones.
        for col in range(19):
            bucket = self._columns[col]
            while len(bucket) >= 3:
'''
    if mode=='const':
        block+='''                bucket.sort(key=lambda x: x not in (self._zero, self._one))
                x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)
'''
    elif mode=='duplicate':
        block+='''                bucket.sort()
                x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)
'''
    elif mode=='pair':
        block+='''                from collections import Counter
                counts = Counter(bucket)
                bucket.sort(key=lambda x: (-counts[x], x))
                x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)
'''
    else:
        block+='''                bucket.sort(key=lambda x: (x not in (self._zero, self._one), x))
                x, y, z = bucket.pop(), bucket.pop(), bucket.pop()
'''
    block+='''                if x == y:
                    total, carry = z, x
                elif x == z:
                    total, carry = y, x
                elif y == z:
                    total, carry = x, y
                else:
                    total, carry = self._add3(x, y, z)
                bucket.append(total)
                if col < 18:
                    self._columns[col + 1].append(carry)

'''
    (root/f'order_{mode}.py').write_text(base[:start]+block+base[end:])
