"""Explore selective carry truncation and selective rounding in output adder."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
for col in range(2,8):
 for mode in ('zero','one','onebit'):
  text=src.replace('        for col, bucket in enumerate(all_columns):\n            bucket = bucket or [zero]',f'''        for col, bucket in enumerate(all_columns):
            bucket = bucket or [zero]
            if col == {col}:
                carry = {('zero' if mode=='zero' else 'one' if mode=='one' else 'bucket[0]')}
''')
  (p/f'carry_{col}_{mode}.py').write_text(text)
