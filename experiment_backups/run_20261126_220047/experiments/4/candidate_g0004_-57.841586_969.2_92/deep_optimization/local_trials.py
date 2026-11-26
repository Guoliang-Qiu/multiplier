"""Construction-time low-boundary carry variants; never edits completed DAGs."""
from pathlib import Path
import json, subprocess, sys, importlib.util
import numpy as np
ROOT=Path('/home/guoliang/multiplier')
D=ROOT/'experiments/4/candidate_g0004_0001/deep_optimization'
P=ROOT/'experiments/4/candidate_g0004_0001/parent.py'
source=P.read_text()
old='''            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
        self.output_ids'''
assert source.count(old)==1
variants={
'majority_or':'''                if col < 6:
                    x, y = bucket
                    carry = self._or(self._and(x, y), self._and(self._or(x, y), carry))
                    outputs.append(zero)  # bits 0..5 are not observed
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                    outputs.append(total)
''',
'majority_mux':'''                if col < 6:
                    x, y = bucket
                    carry = self._or(self._and(x, y), self._and(self._or(x, y), carry))
                    outputs.append(zero)
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                    outputs.append(total)
''',
'majority_dual':'''                if col < 6:
                    x, y = bucket
                    carry = self._and(self._or(x, y), self._or(self._and(x, y), carry))
                    outputs.append(zero)
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                    outputs.append(total)
''',
'predict_from_buckets':'''                if col < 6:
                    x, y = bucket
                    carry = self._or(self._and(x, y), self._and(self._or(x, y), carry))
                    outputs.append(zero)
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                    outputs.append(total)
''',
}

def load(p):
    spec=importlib.util.spec_from_file_location('trial_'+p.parent.name,p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.Candidate()._build_circuit()

samples=np.asarray(np.load(ROOT/'stimulus.npy',mmap_mode='r')[::257][:4096]);parent=load(P)
parent_raw=parent.simulate_many(samples.tolist())
rows=[]
for name, branch in variants.items():
    text=source.replace(old,'            else:\n'+branch+'        self.output_ids')
    path=D/name/'candidate.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
    try:
        c=load(path);c.validate();raw=c.simulate_many(samples.tolist())
        row={'name':name,'cost':c.gatecost().total,'slots':c.partial_product_count,'sample_raw_mismatch':sum(x!=y for x,y in zip(raw,parent_raw))}
        if row['sample_raw_mismatch']==0 and row['cost']<parent.gatecost().total:
            for tool,extra in [('gate_cost.py',[]),('eval.py',['--stimulus-file',str(ROOT/'stimulus.npy')])]:
                proc=subprocess.run([sys.executable,str(ROOT/tool),str(path),*extra],capture_output=True,text=True,check=True)
                row[tool]=json.loads(proc.stdout)
        rows.append(row)
    except Exception as e: rows.append({'name':name,'error':repr(e)})
(D/'local_trials.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
