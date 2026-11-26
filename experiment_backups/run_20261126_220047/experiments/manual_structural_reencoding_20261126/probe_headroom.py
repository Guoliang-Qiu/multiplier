"""Guard-priority re-encoding of adjacent Booth rows on headroom parents."""
from pathlib import Path
import concurrent.futures
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import gate_cost
OUT=Path(__file__).resolve().parent/'headroom'
OUT.mkdir(exist_ok=True)
jobs=[]
for cost in (959,969):
    source=next((ROOT/'future_solutions').glob(f'candidate_pareto_{cost}_*'))
    base=source.read_text()
    (OUT/f'parent_{cost}.py').write_text(base)
    # Override only the construction-time matrix interface. Source carries its
    # complete parent class; every selected slot is checked before mutation.
    plans=[('AB_row01',5,[(0,1)]),('AB_row12',5,[(1,2)]),
           ('CD_row01',5,[(3,4)]),('CD_row12',5,[(4,5)]),
           ('both_row01',5,[(0,1),(3,4)]),
           ('both_row12',5,[(1,2),(4,5)])]
    if cost==969:
        plans += [('AB_low01',4,[(0,1)]),('AB_low12',4,[(1,2)]),
                  ('CD_low01',4,[(3,4)]),('CD_low12',4,[(4,5)]),
                  ('both_low01',4,[(0,1),(3,4)]),('both_low12',4,[(1,2),(4,5)])]
    for name,col,pairs in plans:
        suffix=f'''
class ReencodedCandidate(Candidate):
    def _product_columns(self, a, b, c, d, zero, one):
        columns = super()._product_columns(a, b, c, d, zero, one)
        old = list(columns[{col}])
        removed = set()
'''
        for i,j in pairs:
            suffix+=f'''        x, y = old[{i}], old[{j}]
        assert x not in (zero, one) and y not in (zero, one)
        # Same-slot re-encoding: x, (~x & y), now exactly mutually exclusive.
        # This is APPROXIMATE relative to parent: overlap weight is omitted.
        # Exact merge of these re-encoded slots simplifies to x OR y.
        columns[{col}][{i}] = self._or(x, y)
        removed.add({j})
'''
        suffix+=f'''        columns[{col}] = [x for i, x in enumerate(columns[{col}]) if i not in removed]
        return columns

def build_circuit():
    return ReencodedCandidate()._build_circuit()
'''
        path=OUT/f'p{cost}_{name}.py';path.write_text(base+suffix)
        metric=gate_cost.evaluate(gate_cost.load_module(path))
        jobs.append((path,metric))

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
