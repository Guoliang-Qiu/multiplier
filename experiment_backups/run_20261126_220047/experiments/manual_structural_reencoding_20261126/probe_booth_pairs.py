"""Recode adjacent Booth-row boundary bits across columns 4/5/6.

Only same-product, neighboring-row pairs are selected. Each pair is mapped
to a sum in its original column and a carry in the next column (two slots).
Approximate union-sum cases intentionally add the overlap weight.
"""
from pathlib import Path
import concurrent.futures
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import gate_cost
OUT=Path(__file__).resolve().parent/'booth_pairs'
OUT.mkdir(exist_ok=True)
base=(OUT.parent/'parent.py').read_text()
needle='        columns[4].append(one)\n        return columns'
plans=[]
# Column 4 has only two surviving nonconstant inputs from each product.
# Column 5 has one input from each of rows 0, 1, 2 on each product.
for col,pairs in [(4,[(0,1),(2,4)]),(5,[(0,1),(1,2),(3,4),(4,5)])]:
    for pair in pairs:
        for op in ('xor','or'):
            plans.append((col,[pair],op))
# Symmetric paired boundary transformations, informed by shared row layout.
for col,pairs in [(4,[(0,1),(2,4)]),(5,[(0,1),(3,4)]),(5,[(1,2),(4,5)])]:
    for op in ('xor','or'):
        plans.append((col,pairs,op))
jobs=[]
for col,pairs,op in plans:
    name=f'col{col}_{op}_'+ '_'.join(f'{i}-{j}' for i,j in pairs)
    code='        columns[4].append(one)\n'
    code+=f'        old = list(columns[{col}])\n        replacements = {{}}\n        removed = set()\n'
    for i,j in pairs:
        code+=f'''        x, y = old[{i}], old[{j}]
        replacements[{i}] = self._{op}(x, y)
        removed.add({j})
        columns[{col+1}].append(self._and(x, y))
'''
    code+=f'        columns[{col}] = [replacements.get(i, x) for i, x in enumerate(old) if i not in removed]\n        return columns'
    path=OUT/(name+'.py');path.write_text(base.replace(needle,code))
    cost=gate_cost.evaluate(gate_cost.load_module(path))
    jobs.append((path,cost))

def evaluate(job):
    path,cost=job
    p=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=240)
    record=dict(name=path.stem,**cost)
    if p.returncode:record['failure']=p.stderr
    else:record['evaluation']=json.loads(p.stdout)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record),flush=True)
    return record

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    records=list(pool.map(evaluate,jobs))
(OUT/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
