"""Sweep local approximation fusions around the verified weight-three rounding trial."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/14/candidate_g0014_0010')
src=(p/'round3.py').read_text()
for index in range(4):
 for shift in (-1,1):
  cols=[10,11,13,15];cols[index]+=shift
  name=f'r3c{index}{"u" if shift>0 else "d"}'
  (p/(name+'.py')).write_text(src.replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = {tuple(cols)}'))
for col in (10,11,13,15):
 (p/(f'r3minus{col}.py')).write_text(src.replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = {tuple(x for x in (10,11,13,15) if x!=col)}'))
for k in (2,4,5,6,7,8):
 (p/(f'r3plus{k}.py')).write_text(src.replace('ROUND_COLS: tuple[int, ...] = (3,)',f'ROUND_COLS: tuple[int, ...] = (3, {k})'))
