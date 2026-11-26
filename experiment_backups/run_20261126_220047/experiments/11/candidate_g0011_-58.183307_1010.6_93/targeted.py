"""Final eight targeted low-frequency and boundary-aware deletions, original deadline."""
import sys,json,time,importlib.util
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver');sys.path.insert(0,'/home/guoliang/multiplier')
import search as s
from eval import _tap2_metrics
m=json.loads((s.EXP/'manifest.json').read_text())
pairs=[([(10,9)],[]), ([(10,9),(4,5)],[('one',4,None)]),
       ([(10,9),(4,2)],[('one',4,None)]), ([(10,9),(4,5),(4,2)],[('one',5,None)]),
       ([(10,9)], [('slot',10,(10,9))]),
       ([(10,9),(4,5)], [('slot',10,(10,9)),('one',4,None)]),
       ([(4,5)], [('slot',4,(4,5))]),
       ([(10,9),(5,2)],[('one',5,None)])]
for ds,terms in pairs:
    if not s.alive(75):break
    n=len(m['trials']);folder=s.EXP/'trials'/f'{n:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'candidate.py';path.write_text(s.source(ds,terms))
    rec={'id':n,'path':str(path),'deletions':ds,'compensation':terms,'seed':s.SEED,'targeted':True}
    spec=importlib.util.spec_from_file_location('targeted_candidate',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    c=mod.build_circuit();c.validate();cost=c.gatecost().total
    for tag,subset in [('screen',s.SCREEN),('validation',s.VALID)]:
        raws=c.simulate_many(s.inputs(subset));metrics=_tap2_metrics(raws,*subset.T)
        rec[tag]={'gate_cost':cost,'partial_product_count':c.partial_product_count,'evm_db':metrics['evm_db'],'mae':metrics['mae']}
    m['trials'].append(rec);(s.EXP/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    print(n,ds,terms,rec['validation'],'remaining',s.DEADLINE-time.monotonic(),flush=True)
