"""Recheck the already-created eighty trials without creating configurations."""
import json, math, time, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
import importlib.util
clock=json.loads((HERE/'search_clock.json').read_text())
deadline=clock['deadline']
manifest=HERE/'search_manifest.json'
records=json.loads(manifest.read_text())
work=np.load(ROOT/'stimulus.npy',mmap_mode='r')
pop=[v['objectives'] for v in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]

def evm(circ, x):
    y=np.asarray(circ.simulate_many(x.tolist()),dtype=np.int64)
    ref=(x[:,0]*x[:,1]+x[:,2]*x[:,3]).astype(float)/128
    return float(10*math.log10(np.mean((ref-np.floor(y/128+.5))**2)/np.mean(ref**2)))

def load(path):
    spec=importlib.util.spec_from_file_location('existing_trial',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.build_circuit()

for record in records:
    if record['gate_cost']>959 or record['partial_product_count']>92: continue
    if time.monotonic()>=deadline-100: break
    if 'screen_evm' in record and record['screen_evm'] > -57.57: continue
    p=HERE/('trial_%03d'%record['index'])/'candidate.py'
    c=load(p)
    if 'screen_evm' not in record:
        record['screen_evm']=evm(c,np.asarray(work[::256]).copy())
    if record['screen_evm']<-57.57 and time.monotonic()<deadline-100:
        record['validation_evm']=evm(c,np.asarray(work[::32]).copy())
    record['status']='shortlisted' if record.get('validation_evm',0)<-57.60 else 'rejected_validation'
    (p.parent/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    manifest.write_text(json.dumps(records,indent=2)+'\n')
    print(record['index'],record['gate_cost'],record['partial_product_count'],record['screen_evm'],record.get('validation_evm'),flush=True)
print('shortlisted',[(r['index'],r['gate_cost'],r.get('validation_evm')) for r in records if r['status']=='shortlisted'],flush=True)
