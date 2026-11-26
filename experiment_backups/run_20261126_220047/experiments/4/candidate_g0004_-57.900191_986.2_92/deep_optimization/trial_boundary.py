"""One retained-boundary output-adder approximation trial, no layout changes."""
from pathlib import Path
import subprocess
root=Path('/home/guoliang/multiplier')
folder=root/'experiments/4/candidate_g0004_0007/deep_optimization'
base=(root/'experiments/4/candidate_g0004_0007/parent.py').read_text()
old='self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry)'
assert base.count(old)==1
for threshold in (8,9):
    path=folder/f'output_or_through_{threshold-1}.py'
    path.write_text(base.replace(old,f'self._or(bucket[0], carry) if col < {threshold} else self._xor(bucket[0], carry)'))
    for program,extra in [('gate_cost.py',[]),('eval.py',['--stimulus-file',str(root/'stimulus.npy')])]:
        r=subprocess.run(['python',program,str(path),*extra],cwd=root,text=True,capture_output=True,check=True)
        print(path.name,program,r.stdout.strip(),flush=True)
