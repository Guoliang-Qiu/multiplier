"""Test per-slot correction removal without changing complete Booth architecture."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/14/candidate_g0014_0010')
s=Path('/home/guoliang/multiplier/generations/14/candidate_g0014_-58.286089_1020_98.py').read_text()
needle='        return all_columns\n\n    def _compress_columns(self):'
assert s.count(needle)==1
for pos in range(4):
 (p/f'p1col2del{pos}.py').write_text(s.replace(needle,f'        # Delete a single weight-two correction slot after low Booth trimming.\n        del all_columns[2][{pos}]\n'+needle))
for col in (2,3,4,5,6,7,8):
 (p/f'p1col{col}del0.py').write_text(s.replace(needle,f'        # Delete one low-weight Booth slot, retaining other column order.\n        del all_columns[{col}][0]\n'+needle))
