"""Construct hybrid parent B accurate columns with A optimized low columns."""
from pathlib import Path
p=Path(__file__).resolve().parent
base=(p/'a_special0_cheap.py').read_text()
# Parent B preserves column 2 via explicit constants, modifies a column-3
# OR into its AND input. Here retain A's row builder but selectively restore
# the locally more accurate B low-column cut and compensation only where valid.
for which in ('drop_g','keep3','replace3','add18','drop15','drop13'):
 src=base
 if which=='drop_g':
  src=src.replace('columns[4].append(self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),\n                                  self._and(d[0], c[3])))','columns[4].append(zero)')
 elif which=='keep3': src=src.replace('        del columns[3][1]\n        del columns[3][0]','        del columns[3][1]')
 elif which=='replace3': src=src.replace('        del columns[3][1]\n        del columns[3][0]','        del columns[3][1]\n        columns[3][0] = zero')
 elif which=='add18': src=src.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 11, 13, 15, 18)')
 elif which=='drop15':src=src.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 11, 13)')
 elif which=='drop13':src=src.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 11, 15)')
 (p/(f'fusion_{which}.py')).write_text(src)
