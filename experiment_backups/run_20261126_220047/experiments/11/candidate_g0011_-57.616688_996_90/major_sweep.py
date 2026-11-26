from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'carry_or8.py').read_text()
for cols in ((0,1,2,3,4),(0,1,2,3,5),(0,1,2,3,6),(0,1,2,3,7),(0,1,2,3,4,5),(0,1,2,3,5,6)):
 name='maj_'+'_'.join(map(str,cols[4:]))
 (r/(name+'.py')).write_text(s.replace('MAJ_COLS = (0, 1, 2, 3)',f'MAJ_COLS = {cols!r}'))
