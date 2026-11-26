"""Measure local Booth guard factoring and XOR absorption independently and together."""
from pathlib import Path
import subprocess, os
root=Path('/home/guoliang/multiplier')
here=root/'experiments/1/candidate_g0001_0000/deep_optimization'
base=(root/'generations/1/candidate_g0001_0000.py').read_text()
factor=(here/'factor.py').read_text()
guard_old='''cell_neg = self._and(negative, self._or(generated_one, two))'''
guard_new='''cell_neg = self._and(negative, self._not(self._and(generated_m, low)))'''
xor_old='''return self._and(either, self._not(both))'''
xor_new='''return self._and_absorb(either, self._not(both))'''
assert base.count(guard_old)==1 and base.count(xor_old)==1
sources={'guard':base.replace(guard_old,guard_new),'xor_absorb':base.replace(xor_old,xor_new),'factor_guard':factor.replace(guard_old,guard_new),'factor_xor':factor.replace(xor_old,xor_new),'factor_guard_xor':factor.replace(guard_old,guard_new).replace(xor_old,xor_new)}
env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
for name,src in sources.items():
    path=here/(name+'.py');path.write_text(src)
    for command in (['python',str(root/'gate_cost.py'),str(path)],['python',str(root/'eval.py'),str(path),'--stimulus-file',str(root/'stimulus.npy')]):
        p=subprocess.run(command,env=env,capture_output=True,text=True)
        print(name,command[1],p.returncode,p.stdout.strip(),p.stderr.strip(),flush=True)
        if p.returncode:raise RuntimeError(name)
