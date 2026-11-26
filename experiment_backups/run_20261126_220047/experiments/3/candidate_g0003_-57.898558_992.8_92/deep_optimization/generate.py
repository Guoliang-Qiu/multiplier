"""Generate narrow construction-time motifs from the frozen target."""
from pathlib import Path
root = Path('/home/guoliang/multiplier')
base = (root/'experiments/3/candidate_g0003_0003/parent.py').read_text()
out = root/'experiments/3/candidate_g0003_0003/deep_optimization'
oldguard = 'cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))'
newguard = 'cell_neg = (self._and(negative, self._not(self._and(m, low)))\n                                     if step in (1, 2) else\n                                     negative if step == 0 else self._and(negative, self._or(one, two)))'
assert base.count(oldguard) == 1
variants = {'guard': base.replace(oldguard,newguard)}
old = '''            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)'''
new = '''            elif col == 5:
                x, y = bucket
                xy = self._and(x, y)
                carry = self._and(self._or(x, y), self._or(carry, xy))
                outputs.append(zero)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)'''
assert base.count(old) == 1
variants['output_carry'] = base.replace(old,new)
variants['guard_output_carry'] = variants['guard'].replace(old,new)
# Column 6 sees two bucket bits and a zero carry; tap2's _ha is cheaper
# than _add3(x,y,ZERO) when its OR/AND cones share locally.
old6 = '''            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)'''
new6 = '''            elif col == 6 and carry == zero:
                total, carry = self._ha(bucket[0], bucket[1])
                outputs.append(total)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)'''
variants['half_adder_6'] = base.replace(old6,new6)
variants['guard_half_adder_6'] = variants['guard'].replace(old6,new6)
# Source candidate_g0003_0004 uses FIFO scheduling throughout; test only
# individual live columns, retaining the parent compressor for all others.
reference = '        self._compress_columns_reference()'
local = '''        for col in range(6, OUT_TOTAL):
            bucket = self._columns[col]
            while len(bucket) >= 3:
                if col == SELECTED_COL:
                    x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)
                else:
                    x, y, z = bucket.pop(), bucket.pop(), bucket.pop()
                total, carry = self._add3(x, y, z)
                bucket.append(total)
                if col + 1 < OUT_TOTAL:
                    self._columns[col + 1].append(carry)'''
assert base.count(reference) == 1
for col in (6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
    variants[f'order_{col}'] = base.replace(reference, local.replace('SELECTED_COL',str(col)))
for name, code in variants.items():
    (out/f'{name}.py').write_text(code)
