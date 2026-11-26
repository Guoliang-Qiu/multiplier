"""Explore targeted compressor, compensation, and G trade-offs."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
for cols in ['(0, 1, 2, 3, 4)', '(0, 1, 2, 3, 5)', '(0, 1, 2, 3, 4, 5)', '(0, 1, 2, 3, 6)']:
    name='maj_'+cols.replace('(','').replace(')','').replace(', ','_')
    (folder/(name+'.py')).write_text(s.replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = '+cols))
for comp in ['(10, 11, 13)', '(10, 11, 13, 14, 15)', '(10, 11, 13, 15, 16)', '(10, 11, 13, 14)', '(10, 11, 13, 15, 17)']:
    name='comp_'+comp.replace('(','').replace(')','').replace(', ','_')
    (folder/(name+'.py')).write_text(s.replace('COMP_COLS = (10, 11, 13, 15)', 'COMP_COLS = '+comp))
