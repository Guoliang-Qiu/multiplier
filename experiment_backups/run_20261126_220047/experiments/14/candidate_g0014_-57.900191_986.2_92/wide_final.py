"""Final diverse large deletion sets, strictly respecting the 80-trial cap."""
import json,sys,time
import numpy as np
from search import ROOT,within_budget
sys.path.insert(0,'/home/guoliang/open_question_solver')
source=(ROOT/'measured.py').read_text()
ns={'__file__':str(ROOT/'measured.py'),'__name__':'wide_final'}
exec(compile(source[:source.index('# Probe each individual original slot')],str(ROOT/'measured.py'),'exec'),ns)
manifest=json.loads((ROOT/'compensated_manifest.json').read_text())
N=manifest['total_trials']
slots=ns['slots']; create=ns['create'];load=ns['load'];metrics=ns['metrics'];small=ns['small'];large=ns['large']
rng=np.random.default_rng(140004)
low=[p for p in slots if p[0]<=7]
sets=[low[:8],low[5:17],low[10:26],low[:20],low[:24],
      [low[int(i)] for i in rng.choice(len(low),size=24,replace=False)]]
for ds in sets:
    if N>=80 or not within_budget(90):break
    # Retained same-column observations share producer cones and correct part of removed weight.
    chosen=sorted(set(ds));retained=[p for p in low if p not in chosen]
    actions=[(p,p[0]) for p in retained[:min(8,max(2,len(chosen)//3))]]
    folder=ROOT/'large_sets'/f'{N:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'candidate.py';path.write_text(create(chosen,actions))
    item={'path':str(path),'deletions':chosen,'compensation':[{'observation':p,'column':col} for p,col in actions],
          'seed':140004}
    try:
        circuit=load(path).build_circuit();circuit.validate()
        item['gate_cost']=circuit.gatecost().total;item['partial_product_count']=circuit.partial_product_count
        item['screen_evm_db']=metrics(circuit,small)
        if item['screen_evm_db']<-57.0 and within_budget(80):item['validation_evm_db']=metrics(circuit,large)
    except Exception as ex:item['error']=repr(ex)
    manifest['trials'].append(item);N+=1
    manifest['total_trials']=N
    (ROOT/'compensated_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(N,len(chosen),len(actions),item.get('gate_cost'),item.get('screen_evm_db'),flush=True)
manifest['end']=time.monotonic()
(ROOT/'compensated_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
