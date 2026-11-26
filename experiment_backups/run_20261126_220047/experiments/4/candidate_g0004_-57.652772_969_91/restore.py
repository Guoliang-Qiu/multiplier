"""Explore restoring individual column-five partial products in parent B."""
from pathlib import Path
import subprocess, sys
root = Path('/home/guoliang/multiplier')
directory = root/'experiments/4/candidate_g0004_0009'
base = (directory/'trial_b.py').read_text()
for index in (0,6,7):
    text = base.replace(f'        del columns[5][{index}]',f'        # Restore original column-five slot {index}.')
    path = directory/f'trial_restore_{index}.py'
    path.write_text(text)
    result = subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
    print(index,result.stdout.strip(),result.stderr[-350:],flush=True)
