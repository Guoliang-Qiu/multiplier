"""Screen compression and output-carry choices via full circuit costs."""
from pathlib import Path
import subprocess, sys
root=Path('/home/guoliang/multiplier'); directory=root/'experiments/4/candidate_g0004_0009'
base=(directory/'trial_a.py').read_text()
for threshold in (4,5,6,8,9,10):
    text=base.replace('col < 7 else','col < '+str(threshold)+' else')
    path=directory/f'trial_carry_{threshold}.py'; path.write_text(text)
    p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print('carry',threshold,p.stdout.strip(),p.stderr[-200:],flush=True)
for cols in ('()', '(3,)', '(0, 1, 2)', '(0, 1, 2, 3, 4)', '(0, 1, 2, 3, 4, 5, 6)'):
    text=base.replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = '+cols)
    suffix=cols.replace(' ','').replace('(','').replace(')','').replace(',','_') or 'none'
    path=directory/f'trial_maj_{suffix}.py'; path.write_text(text)
    p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print('majority',cols,p.stdout.strip(),p.stderr[-200:],flush=True)
