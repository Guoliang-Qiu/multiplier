"""Restore selected low-weight partial products from the accurate parent A."""
from pathlib import Path
import subprocess,sys
root=Path('/home/guoliang/multiplier'); directory=root/'experiments/4/candidate_g0004_0009'
base=(directory/'trial_a.py').read_text()
for name,old,new in [
 ('side_ab','SIDE_MASK = 0','SIDE_MASK = 1'),
 ('side_cd','SIDE_MASK = 0','SIDE_MASK = 2'),
 ('side_both','SIDE_MASK = 0','SIDE_MASK = 3'),
 ('extra_off','EXTRA_ONE = {4: 1}','EXTRA_ONE = {}'),
 ('comp10off','COMP_COLS = (10, 11, 13, 15, 18)','COMP_COLS = (11, 13, 15, 18)'),
 ('comp11off','COMP_COLS = (10, 11, 13, 15, 18)','COMP_COLS = (10, 13, 15, 18)'),
 ('comp13off','COMP_COLS = (10, 11, 13, 15, 18)','COMP_COLS = (10, 11, 15, 18)'),
 ('comp15off','COMP_COLS = (10, 11, 13, 15, 18)','COMP_COLS = (10, 11, 13, 18)'),
]:
    path=directory/f'trial_{name}.py';path.write_text(base.replace(old,new))
    p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print(name,p.stdout.strip(),p.stderr[-200:],flush=True)
