"""Bounded exact majority carry construction inside existing compressor stage."""
from pathlib import Path
import subprocess
root=Path('/home/guoliang/multiplier')
folder=root/'experiments/4/candidate_g0004_0007/deep_optimization'
base=(root/'experiments/4/candidate_g0004_0007/parent.py').read_text()
old='''                    x0x2 = self._and(x0, x2)
                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)'''
new='''                    # Exact majority: (x0 & x2) | (x1 & (x0 | x2)).
                    # Three gates instead of the original four-gate POS cone.
                    carry = self._or(self._and(x0, x2),
                                     self._and(x1, self._or(x0, x2)))'''
assert base.count(old)==1
path=folder/'majority_exact_three_gates.py'
path.write_text(base.replace(old,new))
for program,more in [('gate_cost.py',[]),('eval.py',['--stimulus-file',str(root/'stimulus.npy')])]:
    result=subprocess.run(['python',program,str(path),*more],cwd=root,text=True,capture_output=True,check=True)
    print(program,result.stdout.strip(),flush=True)
