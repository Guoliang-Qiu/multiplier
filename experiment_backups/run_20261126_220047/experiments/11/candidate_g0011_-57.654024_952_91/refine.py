"""Resume the original monotonic deadline for deterministic local refinement."""
import pathlib,time,json,sys,itertools,numpy as np
R=pathlib.Path('/home/guoliang/multiplier');D=R/'experiments/11/candidate_g0011_0006'
script=(D/'search.py').read_text();prefix=script[:script.index('rank=sorted(keys,')];exec(compile(prefix,str(D/'search.py'),'exec'))
manifest=json.loads((D/'manifest.json').read_text());remaining=80-len(manifest['trials']);best=manifest.get('best')
# Screen around the parent and the best completed verified trial. All deletion
# coordinates refer to the unmodified parent original layout.
anchors=[((4,1),),((4,4),(10,10)),((4,1),(4,4)),((4,1),(10,10))]
pool=[k for k in keys if k[0] in (4,5,6,7,8,9,10)]
sets=[]
for anchor in anchors:
    for k in pool:
        if k not in anchor:sets.append(tuple(sorted(anchor+(k,))))
    for k in pool:
        if k not in anchor and k[0]<=7:
            for j in pool:
                if j>k and j not in anchor and j[0]>=8:sets.append(tuple(sorted(anchor+(k,j))))
# Bias-ranked and nearby coefficient compensation, but impose a local realistic
# screening based on actual output evaluation, never on the additive proxy.
sets=sorted(set(sets),key=lambda s:(proxy(s,compensation(s)),-len(s)))
# Mix the ranked and deliberately diverse larger local neighborhoods.
sets=list(dict.fromkeys(sets[:22]+sets[22::max(1,len(sets)//12)][:12]))
for deleted in sets:
    if time.monotonic()+65>=deadline or len(manifest['trials'])>=80:break
    actions=compensation(deleted)
    index=len(manifest['trials']);folder=D/'trials'/f'{index:03d}';folder.mkdir(exist_ok=True);path=folder/'candidate.py';path.write_text(source(deleted,actions))
    result={'id':index,'deletions':[list(k) for k in deleted],'observations':[list(k) for k in sorted({t for c,t in actions if t!='one'})],'compensation':[[c,list(t) if t!='one' else 'one'] for c,t in actions],'proxy':proxy(deleted,actions),'source':str(path),'seed':seed,'phase':'local_refinement'}
    try:
        candidate=gate_cost.load_module(path);cost=gate_cost.evaluate(candidate);circuit=candidate.build_circuit();circuit.validate();result.update(cost)
        r=raw(circuit,small);e=reference-np.floor(r/128+0.5);screen=float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(reference)));result['screen_evm_db']=screen
        if screen< -57.37 and time.monotonic()+12<deadline:
            r=raw(circuit,large);e=ref_large-np.floor(r/128+0.5);validation=float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(ref_large)));result['validation_evm_db']=validation
            if validation< -57.57 and time.monotonic()+55<deadline:
                full=ev.evaluate(candidate,stimulus_file=R/'stimulus.npy');result['full']=full;obj=(float(cost['gate_cost']),full['evm_db'],cost['partial_product_count']);result['objectives']=obj
                result['eligible']=full['evm_db']< -57.6 and not any(all(x<=y for x,y in zip(p,obj)) for p in population)
                if result['eligible'] and (best is None or (obj[0],obj[2],obj[1])<(best['objectives'][0],best['objectives'][2],best['objectives'][1])):best=result
    except Exception as exc:result['error']=repr(exc)
    manifest['trials'].append(result);(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');manifest['best']=best;(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(index,len(deleted),len(actions),result.get('gate_cost'),result.get('screen_evm_db'),result.get('validation_evm_db'),result.get('objectives'),result.get('error'),flush=True)
manifest['search_end']=time.monotonic();manifest['best']=best;(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('REFINEMENT_COMPLETE',len(manifest['trials']),'BEST',best and best['id'],flush=True)
