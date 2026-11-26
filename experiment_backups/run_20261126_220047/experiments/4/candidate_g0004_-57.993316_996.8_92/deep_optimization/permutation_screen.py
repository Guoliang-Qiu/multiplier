"""Screen local full-adder operand permutation with unchanged arithmetic."""
from pathlib import Path
import subprocess,json,os
R=Path('/home/guoliang/multiplier');D=R/'experiments/4/candidate_g0004_0006/deep_optimization';src=(R/'experiments/4/candidate_g0004_0006/parent.py').read_text()
old='total, carry = self._add3(x, y, z)';assert src.count(old)==1
rows=[];env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
for col in range(4,18):
 for permutation in [('x','z','y'),('y','z','x')]:
  tag=''.join(permutation);path=D/f'perm{col}_{tag}.py'
  repl=f'total, carry = self._add3({", ".join(permutation)}) if col == {col} else self._add3(x, y, z)'
  path.write_text(src.replace(old,repl))
  p=subprocess.run(['python','gate_cost.py',str(path)],cwd=R,env=env,capture_output=True,text=True)
  if p.returncode:raise RuntimeError((path,p.stderr))
  row={'name':path.name,'cost':json.loads(p.stdout)['gate_cost']};rows.append(row)
  if row['cost']<996.8: print(row,flush=True)
(D/'permutation_costs.json').write_text(json.dumps(rows,indent=2)+'\n')
print('best',sorted(rows,key=lambda x:x['cost'])[:12])
