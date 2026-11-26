"""Finish the 80-trial cap with small, accuracy-aware deletion groups."""
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
ROOT=Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/4/candidate_g0004_0000'
manifest=json.loads((EXP/'manifest.json').read_text()); parent=(EXP/'parent.py').read_text()
stim=np.load(ROOT/'stimulus.npy',mmap_mode='r'); small=np.asarray(stim[::257][:4096]); medium=np.asarray(stim[::47][:16384]);
from importlib.util import spec_from_file_location,module_from_spec

def load(p):
    s=spec_from_file_location('trial',p);m=module_from_spec(s);s.loader.exec_module(m);return m.build_circuit()
def ev(c,subset):
    raw=np.asarray(c.simulate_many(subset.tolist()),dtype=float)
    truth=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]).astype(float)/128
    return float(20*np.log10(np.linalg.norm(truth-np.floor(raw/128+.5))/np.linalg.norm(truth)))
sets=[[(4,2)],[(4,0)],[(4,1)],[(5,6)]]
for index,group in enumerate(sets,start=77):
    directory=EXP/f'trial_{index:03d}';directory.mkdir(exist_ok=True);path=directory/'candidate.py'
    patch='\n'.join(f'        del cols[{col}][{pos}]' for col,pos in sorted(group,reverse=True))+'\n        return cols'
    path.write_text(parent.replace('        return cols\n\n    def _compress_columns',patch+'\n\n    def _compress_columns',1))
    entry=dict(id=index,source=str(path),deleted_original_slots=[list(s) for s in group],compensation=[],observations=[],seed=40917,proxy='small-deletion safeguard')
    c=load(path);entry['cost']=c.gatecost().total;entry['partial_product_count']=c.partial_product_count;entry['small_evm_db']=ev(c,small)
    if entry['small_evm_db']< -57.40:
        entry['medium_evm_db']=ev(c,medium)
        if entry['medium_evm_db'] < -57.50:
            env={**os.environ,'PYTHONPATH':'/home/guoliang/open_question_solver'}
            for key,cmd in [('complete_cost',['python',str(ROOT/'gate_cost.py'),str(path)]),('complete_eval',['python',str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')])]:
                p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,check=True)
                entry[key]=json.loads(p.stdout)
            objective=(entry['complete_cost']['gate_cost'],entry['complete_eval']['evm_db'],entry['complete_cost']['partial_product_count'])
            entry['eligible']=objective[1]<-57.6 and not any(all(a<=b for a,b in zip(other,objective)) and any(a<b for a,b in zip(other,objective)) for other in manifest['population_objectives'])
    entry['status']='screened';manifest['trials'].append(entry)
    print(index,entry['cost'],entry['small_evm_db'],entry.get('medium_evm_db'),entry.get('complete_eval',{}).get('evm_db'),entry.get('eligible'),flush=True)
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
eligible=[t for t in manifest['trials'] if t.get('eligible')]
if eligible:
    best=min(eligible,key=lambda x:(x['complete_cost']['gate_cost'],x['complete_eval']['evm_db'],x['complete_cost']['partial_product_count']))
    target=ROOT/'generations/4/candidate_g0004_0000.py';target.write_text(Path(best['source']).read_text());manifest['selected_source']=best['source'];manifest['selected_metrics']={k:best[k] for k in ('complete_cost','complete_eval')}
manifest['trial_count']=len(manifest['trials'])
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
