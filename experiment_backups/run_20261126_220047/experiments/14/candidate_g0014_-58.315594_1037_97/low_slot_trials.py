"""Explore distinct parent two low-column slot placement without mixing compressor order."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/14/candidate_g0014_0010')
src=Path('/home/guoliang/multiplier/generations/14/candidate_g0014_-58.361045_1040_98.py').read_text()
needle='        return all_columns\n\n    def _compress_columns(self):'
assert src.count(needle)==1
for pos in range(4):
 (p/f'p2del3_{pos}.py').write_text(src.replace(needle,f'        # Remove one low-weight row bit after parent-two zero cleanup.\n        del all_columns[3][{pos}]\n'+needle))
for pos in range(4):
 for pos2 in range(pos+1,4):
  s=src.replace(needle,f'        # Remove two low-weight row bits, preserving order of remaining slots.\n        for position in ({pos2}, {pos}):\n            del all_columns[3][position]\n'+needle)
  (p/f'p2del3_{pos}{pos2}.py').write_text(s)
