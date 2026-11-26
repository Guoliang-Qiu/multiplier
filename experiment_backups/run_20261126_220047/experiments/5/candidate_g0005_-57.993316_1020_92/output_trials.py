"""Try parent's selective approximate output adder on A layout."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
for col in (6,7,8):
 for mode in ('or','and','notor'):
  text=src.replace('                total, carry = self._ha(bucket[0], carry)\n                outputs.append(total)', f'''                total, carry = self._ha(bucket[0], carry)
                if col == {col}:
                    total = self._{'or' if mode=='or' else 'and' if mode=='and' else 'not'}(bucket[0], carry)''' if mode!='notor' else f'''                total, carry = self._ha(bucket[0], carry)
                if col == {col}:
                    total = self._not(self._or(bucket[0], carry))''')
  (p/f'output_{col}_{mode}.py').write_text(text)
