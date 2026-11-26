"""Screen genuine pre-compression deletion and compensation choices."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
for ca in range(3,7):
 for cb in range(2,6):
  for cols in ((10,11,13,15),(10,11,13,15,18),(10,11,13),(10,11,13,15,17)):
   name=f'cut_{ca}_{cb}_{len(cols)}_{cols[-1]}'
   text=src.replace('PROD_CUT_A = 4',f'PROD_CUT_A = {ca}').replace('PROD_CUT_B = 3',f'PROD_CUT_B = {cb}').replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = {cols!r}')
   try:
    (p/(name+'.py')).write_text(text)
   except Exception:
    raise
