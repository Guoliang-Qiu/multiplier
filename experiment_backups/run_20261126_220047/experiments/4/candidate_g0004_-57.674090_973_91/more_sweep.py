"""Explore low-column carry removal with exact high-column computation."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
for col in range(4,9):
 t=s.replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, '+str(col)+')')
 (folder/f'maj_{col}.py').write_text(t)
for col in (5,6,7):
 t=s.replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, '+str(col)+')')
 t=t.replace('COMP_COLS = (10, 11, 13, 15)', 'COMP_COLS = (10, 11, 13)')
 (folder/f'maj_{col}_comp3.py').write_text(t)
