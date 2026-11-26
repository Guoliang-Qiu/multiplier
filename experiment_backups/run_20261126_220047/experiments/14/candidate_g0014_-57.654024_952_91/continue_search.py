"""Continue bounded search with actual-circuit screening, original immutable deadline."""
import json,pathlib,time,sys,importlib.util
import numpy as np
D=pathlib.Path('/home/guoliang/multiplier/experiments/14/candidate_g0014_0006')
# Reuse the deterministic semantic model and source emitter, not its previous trial loop.
text=(D/'search.py').read_text().split('\nranking=[]\n')[0]
exec(compile(text,str(D/'search.py'),'exec'))
manifest=json.loads((D/'search_manifest.json').read_text())
original_count=len(manifest['trials'])
# A single deletion can be compensated by a correlated already generated slot at
# the same weight, or by a Boolean input feature; such local substitutions are
# evaluated on the real compressor (which is intentionally approximate).
rank=[]
for s in available:
    x=semantic[slot_nodes[s]].astype(np.int16)
    choices=[('one',None,np.ones(len(x),dtype=np.int16))]
    for t in available:
        if t==s or t in base_deletes:continue
        y=semantic[slot_nodes[t]].astype(np.int16)
        choices.append(('slot',t,y))
        choices.append(('not_slot',t,1-y))
    for i,n in enumerate(layout.input_ids):
        y=semantic[n].astype(np.int16)
        choices.append(('input',i,y))
    choices.sort(key=lambda v:(np.mean((x-v[2])**2),v[0]!='slot'))
    for kind,key,y in choices[:2]:
        # Slots may have identical nodes; try genuine deletion without replacing them.
        dels=tuple(sorted((*base_deletes,s)))
        acts=base_comps+((s[0],kind,key),)
        rank.append((float(np.mean((x-y)**2)),dels,acts))
    rank.append((float(np.mean(x*x)),tuple(sorted((*base_deletes,s))),base_comps))
rank.sort(key=lambda item:item[0])
seen=set()
for heuristic,dels,acts in rank:
    ident=(dels,acts)
    if ident in seen:continue
    seen.add(ident)
    if len(manifest['trials'])>=80 or not live(25):break
    number=len(manifest['trials'])
    trial_dir=D/'trials'/f'{number:03d}'
    trial_dir.mkdir(parents=True,exist_ok=True)
    path=trial_dir/'candidate.py'
    path.write_text(source_for(dels,acts))
    record={'number':number,'source':str(path),'deletions':dels,'observations':[v for v in acts if v[1]!='one'],'compensation':acts,'proxy_score':heuristic,'seed':SEED,'mode':'actual_compressor_local'}
    try:
        circuit=load_trial(path,number+1000)
        record['gate_cost']=circuit.gatecost().total
        record['partial_product_count']=circuit.partial_product_count
        record['screen_mse']=error(raw_for(circuit,samples[screen_idx]),reference)
        if record['screen_mse']<parent_mse*1.04 and live(12):record['validation_mse']=error(raw_for(circuit,samples[valid_idx]),reference_val)
    except Exception as exc:record['failure']=repr(exc)
    manifest['trials'].append(record)
    (trial_dir/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    (D/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(number,record.get('gate_cost'),record.get('screen_mse'),record.get('validation_mse'),flush=True)
valid=[r for r in manifest['trials'] if 'validation_mse' in r]
valid.sort(key=lambda r:(r['validation_mse'],r['gate_cost'],r['partial_product_count']))
manifest['shortlist']=[r['number'] for r in valid[:12]]
manifest['search_finished_monotonic']=time.monotonic()
(D/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('shortlist',manifest['shortlist'],'remaining',DEADLINE-time.monotonic(),flush=True)
