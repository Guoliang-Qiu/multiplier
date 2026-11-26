"""Cost-screen exact local triplet selection in one compressor column."""
from pathlib import Path
import subprocess,json,os
R=Path('/home/guoliang/multiplier'); D=R/'experiments/4/candidate_g0004_0006/deep_optimization'; src=(D/'compress5_last.py').read_text()
old='x, y, z = (bucket.pop(), bucket.pop(), bucket.pop()) if col == 5 else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'
assert src.count(old)==1
variants={
 'last': 'bucket.pop(), bucket.pop(), bucket.pop()',
 'mixed': 'bucket.pop(0), bucket.pop(0), bucket.pop()',
 'mixed2': 'bucket.pop(), bucket.pop(0), bucket.pop(0)',
 'middle': 'bucket.pop(0), bucket.pop(1), bucket.pop(0)',
}
rows=[];env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
for col in range(4,18):
 for name,expr in variants.items():
  if col==5 and name=='last':continue
  path=D/f'col{col}_{name}.py'; path.write_text(src.replace(old,f'x, y, z = ({expr}) if col == {col} else (bucket.pop(0), bucket.pop(0), bucket.pop(0))'))
  p=subprocess.run(['python','gate_cost.py',str(path)],cwd=R,env=env,capture_output=True,text=True)
  if p.returncode: raise RuntimeError((path,p.stderr))
  row={'name':path.name,'cost':json.loads(p.stdout)['gate_cost']};rows.append(row)
  if row['cost']<996.8:print(row,flush=True)
(D/'compress_costs.json').write_text(json.dumps(rows,indent=2)+'\n')
print('best',sorted(rows,key=lambda x:x['cost'])[:20])
