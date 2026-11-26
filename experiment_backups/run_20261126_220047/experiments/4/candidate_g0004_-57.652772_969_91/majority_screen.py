"""Screen majority column selections around quantization boundary."""
from pathlib import Path
import subprocess,sys
root=Path('/home/guoliang/multiplier'); directory=root/'experiments/4/candidate_g0004_0009'
base=(directory/'trial_a.py').read_text()
for end in range(5,12):
    cols=tuple(range(end))
    path=directory/f'trial_majority_{end}.py'
    path.write_text(base.replace('MAJ_COLS = (0, 1, 2, 3)',f'MAJ_COLS = {cols!r}'))
    p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print(end,p.stdout.strip(),p.stderr[-200:],flush=True)
