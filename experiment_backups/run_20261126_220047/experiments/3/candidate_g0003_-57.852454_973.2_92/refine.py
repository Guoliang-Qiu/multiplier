"""Follow-up seeded local search: exact circuit screens for small deletions."""
import importlib.util,json,time,random
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier');H=R/'experiments/3/candidate_g0003_0000';M=H/'manifest.json';manifest=json.loads(M.read_text());deadline=manifest['deadline_monotonic'];rng=random.Random(30772)
source=(H/'parent.py').read_text();spec=importlib.util.spec_from_file_location('parent',H/'parent.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
c=mod.Candidate();a,b,cc,d,z,o=c.setup();cols=c._product_columns(a,b,cc,d,z,o)
slots=[(k,i) for k in range(4,11) for i,n in enumerate(cols[k]) if n not in (z,o)]
work=np.load(R/'stimulus.npy',mmap_mode='r');indices=np.random.default_rng(30771).choice(len(work),32768,replace=False);small=np.asarray(work[indices[:4096]],dtype=np.int64);large=np.asarray(work[indices],dtype=np.int64)
# Beam seeded by observed best screens, backward elimination and diverse upper columns.
previous=sorted((t for t in manifest['trials'] if 'screen_evm_db' in t),key=lambda t:t['screen_evm_db'])
sets=[]
for row in previous[:12]:
 deletion=[tuple(x) for x in row['deletion_slots']]
 sets.append(deletion)
 sets += [[p for p in deletion if p!=x] for x in deletion]
for k in (4,5,6,7,8,9,10):sets.extend([[(k,i)] for i in range(len(cols[k])) if cols[k][i] not in (z,o)])
sets.extend([rng.sample(slots,n) for n in (2,3,4,5,6,8,12,16,20,24) for j in range(3)])
seen=set()
for deletion in sets:
 if len(manifest['trials'])>=80 or time.monotonic()>=deadline:break
 deletion=tuple(sorted(set(deletion)))
 if not deletion or len(deletion)>24 or deletion in seen:continue
 seen.add(deletion)
 # Compensation-free tests explicitly evaluate the unbiased rounded-error impact.
 snippet='        # Local mutation: original parent slots removed in reverse order.\n'
 for k,i in sorted(deletion,reverse=True):snippet+=f'        del cols[{k}][{i}]\n'
 text=source.replace('        return cols\n\n    def _compress_columns',snippet+'        return cols\n\n    def _compress_columns')
 i=len(manifest['trials']);path=H/'trials'/f'trial_{i:03d}.py';path.write_text(text)
 entry={'id':i,'deletion_slots':deletion,'compensation':[],'observations':[],'seed':30772,'proxy':'backward-beam exact small-subset screen'}
 try:
  spec=importlib.util.spec_from_file_location('trial',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  circuit=module.build_circuit();circuit.validate();entry['cost']=circuit.gatecost().total;entry['pp_count']=circuit.partial_product_count
  raw=np.asarray(circuit.simulate_many(small.tolist()));ref=small[:,0]*small[:,1]+small[:,2]*small[:,3];error=ref/128-np.floor(raw/128+.5)
  entry['screen_evm_db']=float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref/128)))
  if entry['screen_evm_db']<-57.45 and time.monotonic()+15<deadline:
   raw=np.asarray(circuit.simulate_many(large.tolist()));ref=large[:,0]*large[:,1]+large[:,2]*large[:,3];error=ref/128-np.floor(raw/128+.5)
   entry['validation_evm_db']=float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref/128)))
 except Exception as exc:entry['failure']=repr(exc)
 manifest['trials'].append(entry);M.write_text(json.dumps(manifest,indent=2));print('trial',i,'removed',len(deletion),'cost',entry.get('cost'),'evm',entry.get('screen_evm_db'),'validation',entry.get('validation_evm_db'),flush=True)
manifest['stop_monotonic']=time.monotonic();M.write_text(json.dumps(manifest,indent=2))
