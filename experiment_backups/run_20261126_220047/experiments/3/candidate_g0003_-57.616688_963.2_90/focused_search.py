"""Focused deterministic incremental/bias search, sharing wide_search trial cap."""
import json, sys, time
from pathlib import Path
import numpy as np
EXP=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0006')
sys.path.insert(0,str(EXP))
import wide_search as w
start=time.monotonic(); deadline=start+1800
manifest=json.loads((EXP/'manifest.json').read_text()); manifest['focused_start_monotonic']=start
samples=w.stimulus; broad=samples[::256][:4104]; validation=samples[::64][:16416]
plans=[]
# Contiguous, sparse and paired product deletions with constant rounding offsets.
for c in (4,5,6):
    count=len(manifest['original_columns'][str(c)])
    for pos in range(count):
        plans.append(([(c,pos)],[]))
        plans.append(([(c,pos)],[(4,('ONE',))]))
for ds in ([(4,0),(4,1)],[(4,0),(4,2)],[(4,1),(4,2)],[(5,0),(5,1)],[(5,0),(5,2)],[(5,2),(5,3)]):
    for col in (4,5,6):plans.append((ds,[(col,('ONE',))]))
# Fixed random restart of pairs creates independent directions.
seen=set(); candidates=[]
for ds,comp in plans:
    key=(tuple(ds),tuple(comp))
    if key not in seen:seen.add(key);candidates.append((ds,comp))
parent=w.load(w.parent_path,'focused_parent').build_circuit()
parent_evm=w.evaluate(parent,broad)[0]
for ds,comp in candidates:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    idx=len(manifest['trials']); directory=EXP/'trials'/('trial_%03d'%idx);directory.mkdir(exist_ok=True)
    path=directory/'candidate.py';path.write_text(w.emit(ds,comp))
    row={'source':str(path),'deletions':ds,'compensation':comp,'focused':True}
    try:
        circuit=w.load(path,'focused_%03d'%idx).build_circuit();circuit.validate()
        row['gate_cost']=circuit.gatecost().total;row['partial_product_count']=circuit.partial_product_count
        row['broad_evm_db'],row['broad_mse']=w.evaluate(circuit,broad)
        if row['broad_evm_db']<parent_evm+.06 and row['gate_cost']<parent.gatecost().total:
            row['validation_evm_db'],row['validation_mse']=w.evaluate(circuit,validation)
            manifest['shortlist'].append(row)
    except Exception as e:row['exception']=repr(e)
    manifest['trials'].append(row)
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
manifest['focused_elapsed_seconds']=time.monotonic()-start
manifest['shortlist'].sort(key=lambda x:(x.get('validation_evm_db',99),x['gate_cost']))
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'trials':len(manifest['trials']),'focused_elapsed':manifest['focused_elapsed_seconds'],'parent_broad':parent_evm,'top':manifest['shortlist'][:8]}))
