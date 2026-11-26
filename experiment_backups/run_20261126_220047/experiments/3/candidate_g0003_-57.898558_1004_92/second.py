"""Second progressive beam: 30 additional configurations, exact graph screening."""
import json
from pathlib import Path
import numpy as np
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
source_text=(p/'search.py').read_text().split('# Progressive beam and seeded restarts')[0]
exec(compile(source_text,str(p/'search.py'),'exec'))
manifest=json.loads((p/'manifest.json').read_text())
start=manifest['start_monotonic'];deadline=manifest['deadline_monotonic']
previous={tuple(tuple(k) for k in t['deletions']) for t in manifest['trials']}
all_keys = [(c,position) for c,position,_ in slots]
ranked=sorted(((proxy((k,))[0],k,float(contribution[k].mean())) for k in all_keys if k!=(4,6)),key=lambda x:x[0])
print('singleton ranking',ranked[:35],flush=True)
# 30 trial cap remaining. Weighted-prioritized singletons with different real
# compression behavior; append inert zero deletion when useful to reduce slots.
candidates=[]
for _,key,_ in ranked[:27]:
 for grouping in ((key,),tuple(sorted((key,(4,6))))):
  if grouping not in previous and grouping not in candidates:
   candidates.append(grouping)
for key in [(4,4),(4,1),(5,0),(5,1),(6,0),(10,10)]:
 s=tuple(sorted((key,(4,6))))
 if s not in previous and s not in candidates: candidates.append(s)
for i,deleted in enumerate(candidates[:30],start=len(manifest['trials'])):
 if time.monotonic() >= deadline - 75: break
 pr,delta,bias,var=proxy(deleted)
 comp,estimated=compensate(deleted,delta)
 if time.monotonic() >= deadline - 75: break
 directory=p/'trials'/f'{i:03d}';directory.mkdir(parents=True,exist_ok=True)
 path=directory/'candidate.py';path.write_text(source(deleted,comp))
 mod=load(path,f'wide_more_{i}');circuit=mod.build_circuit();circuit.validate()
 cost=circuit.gatecost().total;count=circuit.partial_product_count
 smalle=approximate(np.asarray(circuit.simulate_many(small.tolist()),dtype=np.float64))
 row={'index':i,'path':str(path),'deletions':[list(k) for k in deleted],
 'observations':[list(obs) for _,kind,obs in comp if kind=='node'],
 'compensation':[{'column':c,'kind':kind,'observation':obs} for c,kind,obs in comp],
 'proxy_evm_db':pr,'proxy_compensated_evm_db':estimated,'residual_bias':bias,
 'residual_variance':var,'small_evm_db':smalle,'gate_cost':cost,'partial_product_count':count}
 if smalle< -57.55 and cost < 1000:
  raw=np.asarray(circuit.simulate_many(large.tolist()),dtype=np.float64)
  reference=(large[:,0].astype(np.int64)*large[:,1]+large[:,2].astype(np.int64)*large[:,3])/128
  rounded=np.floor(raw/128+.5)
  row['large_evm_db']=float(10*np.log10(np.dot(reference-rounded,reference-rounded)/np.dot(reference,reference)))
 manifest['trials'].append(row)
 print(i,len(deleted),round(smalle,5),cost,count,row.get('large_evm_db'),flush=True)
 (p/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['search_end_monotonic']=time.monotonic()
(p/'manifest.json').write_text(json.dumps(manifest,indent=2))
