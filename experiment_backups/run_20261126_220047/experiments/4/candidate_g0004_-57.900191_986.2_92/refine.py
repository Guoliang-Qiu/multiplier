"""Final 12-trial refinement of the deterministic search, using its fixed workload."""
import json, time
from pathlib import Path
import numpy as np
here=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0007')
script=(here/'search.py').read_text().split(' # Greedy expansions')[0]
exec(compile(script,str(here/'search.py'),'exec'))
d=json.loads((here/'manifest.json').read_text()); prior={tuple(map(tuple,t['deletions'])) for t in d['trials']}
ranked=sorted(((proxy((k,),[]),k) for k in keys if k[0]<=7),key=lambda q:q[0])
print('top singleton deletion proxies',ranked[:20],flush=True)
for _,key in ranked:
 if len(d['trials'])>=80 or time.monotonic()>=deadline:break
 ds=(key,)
 if ds in prior:continue
 prior.add(ds);cs=[]
 path=here/'trials'/f'{len(d["trials"])+1:03d}';path.mkdir(exist_ok=True)
 candidate=path/'candidate.py';candidate.write_text(emit(ds,cs))
 mod={};exec(compile(candidate.read_text(),str(candidate),'exec'),mod)
 circuit=mod['build_circuit']();circuit.validate()
 raw=np.asarray(circuit.simulate_many(s.tolist()));mse=float(np.mean((ref-np.floor(raw/128+.5))**2))
 rec={'deletions':ds,'observations':[],'compensations':cs,'proxy':proxy(ds,cs),'path':str(candidate),'gate_cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'validation_mse':mse,'validation_evm_db':float(10*np.log10(mse/denominator))}
 d['trials'].append(rec);print(len(d['trials']),rec,flush=True)
d['refinement_end_monotonic']=time.monotonic();(here/'manifest.json').write_text(json.dumps(d,indent=2))
