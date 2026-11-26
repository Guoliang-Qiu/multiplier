"""Try controlled approximate single-bit output sum using B's OR idea."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
old='''            elif len(bucket) == 1:
                total, carry = self._ha(bucket[0], carry)
                outputs.append(total)'''
assert old in src
for col in (6,7,9,10,13,15):
 for mode in ('or','and','xor'):
  new=f'''            elif len(bucket) == 1:
                left = bucket[0]
                incoming = carry
                total, carry = self._ha(left, incoming)
                if col == {col}:
                    total = self._{mode}(left, incoming)
                outputs.append(total)'''
  (p/f'out_{col}_{mode}.py').write_text(src.replace(old,new))
