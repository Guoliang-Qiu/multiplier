"""Four live column-4 bits jointly encoded into weighted carry slots."""
from pathlib import Path
import concurrent.futures
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gate_cost
OUT = Path(__file__).resolve().parent / 'carry_encoding'
OUT.mkdir(exist_ok=True)
base = (OUT.parent / 'parent.py').read_text()
needle = '        columns[4].append(one)\n        return columns'
# Parent's column-4 schedule produces ONE, (w&t), MAJ(u,v,w XOR t).
# Recode this whole four-bit block, preserving the parent approximation first.
variants = {
    'exact': ('self._xor(w, t)', 'self._and(w, t)'),
    'union_parity': ('self._or(w, t)', 'self._and(w, t)'),
    'intersection_parity': ('self._and(w, t)', 'self._and(w, t)'),
    # OR parity overcounts only when w=t=1 and u=v=0. Suppress that overlap
    # in the other carry to recover the exact integer carry count.
    'redistributed_exact': ('self._or(w, t)', 'self._and(self._and(w, t), self._or(u, v))'),
}
jobs=[]
for name,(parity,overlap) in variants.items():
    for stage in ('reencoded','merged'):
        code='''        columns[4].append(one)
        u, v, w, z, t, k0, k1 = columns[4]
        assert z == zero and k0 == k1 == one
'''
        code+=f'        parity = {parity}\n        overlap = {overlap}\n'
        code+='''        majority = self._or(self._and(u, v), self._and(self._or(u, v), parity))
'''
        code+= '        columns[4] = '+ ('[zero] * 4' if stage=='reencoded' else '[]')+'\n'
        code+='        columns[5].extend([one, overlap, majority])\n        return columns'
        path=OUT/(name+'_'+stage+'.py')
        path.write_text(base.replace(needle,code))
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
