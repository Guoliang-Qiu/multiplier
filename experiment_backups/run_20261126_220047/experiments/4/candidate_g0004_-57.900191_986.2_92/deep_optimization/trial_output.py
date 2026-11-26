"""Exact bounded output ripple-cone trial: use shared XOR component only at selected retained bits."""
from pathlib import Path
import subprocess
root = Path('/home/guoliang/multiplier')
base = (root/'experiments/4/candidate_g0004_0007/parent.py').read_text()
folder = root/'experiments/4/candidate_g0004_0007/deep_optimization'
old = 'self._xor(bucket[0], carry)'
assert base.count(old) == 1
for lo,hi in ((7,9),(7,13),(7,18),(10,18)):
    name=f'xor_cell_{lo}_{hi}'
    path=folder/f'{name}.py'
    replacement=f'(self._gate("XOR", bucket[0], carry) if {lo} <= col < {hi} else self._xor(bucket[0], carry))'
    path.write_text(base.replace(old,replacement))
    cost=subprocess.run(['python','gate_cost.py',str(path)],cwd=root,text=True,capture_output=True,check=True)
    print(name,'cost',cost.stdout.strip(),flush=True)
