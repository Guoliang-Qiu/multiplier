"""Deterministic fixed-stimulus wide deletion and local compensation search."""
import json,time,pathlib,sys,random,numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); D=R/'experiments/11/candidate_g0011_0006'
timing=json.loads((D/'deadline.json').read_text()); start=timing['start']; deadline=timing['deadline']; seed=timing['seed']; rng=random.Random(seed)
sys.path[:0]=[str(R),'/home/guoliang/open_question_solver']
import gate_cost,eval as ev
parent=D/'parent.py'; text=parent.read_text(); anchor=text.index('    def _product_columns(self, a, b, c, d, zero, one):',text.index('    def _and(self, a, b):')); head=text[:anchor]; tail='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
population=[tuple(r['objectives']) for r in json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']]
for path in (R/'generations/10').glob('candidate_*.json'):
    try:
        obj=json.loads(path.read_text()).get('objectives')
        if obj: population.append(tuple(obj))
    except ValueError: pass
samples=np.load(R/'stimulus.npy',allow_pickle=False); small=samples[::max(1,len(samples)//4096)][:4096]; large=samples[::max(1,len(samples)//24576)][:24576]
mod=gate_cost.load_module(parent); builder=mod.Candidate(); buses=builder.setup(); columns=builder._product_columns_before_compensation(*buses)
slots={(c,p):n for c in range(4,11) for p,n in enumerate(columns[c])}; keys=list(slots)

def values(circuit,data):
    v=[None]*len(circuit.nodes);v[circuit._zero]=np.zeros(len(data),dtype=np.uint8);v[circuit._one]=np.ones(len(data),dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):v[circuit.input_ids[bus*9+bit]]=((data[:,bus]>>bit)&1).astype(np.uint8)
    for i,n in enumerate(circuit.nodes):
        if v[i] is not None:continue
        x=[v[j] for j in n.inputs]
        if n.kind=='AND':v[i]=x[0]&x[1]
        elif n.kind=='OR':v[i]=x[0]|x[1]
        elif n.kind=='XOR':v[i]=x[0]^x[1]
        elif n.kind=='NOT':v[i]=1-x[0]
        elif n.kind=='MUX_XOR':v[i]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else:raise ValueError(n.kind)
    return v

def raw(circuit,data):
    v=values(circuit,data);r=sum(v[n].astype(np.int64)*(1<<i) for i,n in enumerate(circuit.output_ids));return r-((r>>18)&1)*(1<<19)
base=mod.build_circuit(); base_small=raw(base,small); reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128; ref_large=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128
v=values(builder,small); signals={k:v[node].astype(np.int32) for k,node in slots.items()}; weighted={k:signals[k]*(1<<k[0]) for k in keys}
parent_cost=gate_cost.evaluate(mod);parent_evm=-57.65402447296011
(D/'original_columns.json').write_text(json.dumps({'columns':columns,'slots':[{'column':k[0],'position':k[1],'node':slots[k],'mean_weighted':float(weighted[k].mean()),'variance_weighted':float(weighted[k].var())} for k in keys],'parent_cost':parent_cost,'parent_evm_db':parent_evm,'population':population,'start':start,'deadline':deadline,'seed':seed},indent=2)+'\n')

def proxy(deleted,actions=()):
    delta=np.zeros(len(small),dtype=np.int32)
    for k in deleted:delta-=weighted[k]
    for col,tag in actions:delta+=(1<<col)*(1 if tag=='one' else signals[tag])
    err=reference-np.floor((base_small+delta)/128+0.5)
    sharing=sum(1/sum(slots[j]==slots[k] for j in keys) for k in deleted)
    return float(np.mean(err*err)+0.000003*len(actions)+0.0000003*abs(delta.mean())-0.000008*sharing)

def compensation(deleted):
    observations=sorted((k for k in keys if k not in deleted),key=lambda k:(abs(signals[k].mean()-.5),k))[:10]
    choices=[(c,'one') for c in range(4,11)]+[(c,k) for c in range(4,11) for k in observations if abs(c-k[0])<=2]
    actions=[];score=proxy(deleted)
    for i in range(4):
        if time.monotonic()>=deadline:break
        trial=min(((proxy(deleted,actions+[x]),x) for x in choices if x not in actions),default=None)
        if trial is None or trial[0]>=score-0.000002:break
        score,action=trial;actions.append(action)
    return tuple(actions)

def source(deleted,actions):
    body='    def _product_columns(self, a, b, c, d, zero, one):\n        """Remove original weighted slots and insert explicit local compensation."""\n        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)\n'
    obs=sorted({tag for _,tag in actions if tag!='one'})
    if obs:
        body+='        observations = {\n'
        for k in obs:body+=f'            {k!r}: columns[{k[0]}][{k[1]}],\n'
        body+='        }\n'
    body+='        # Reverse-position deletion preserves original slot coordinates.\n'
    for c,p in sorted(deleted,reverse=True):body+=f'        del columns[{c}][{p}]\n'
    for c,tag in actions:body+=f'        columns[{c}].append('+('one' if tag=='one' else f'observations[{tag!r}]')+')\n'
    return head+body+'        return columns\n'+tail

rank=sorted(keys,key=lambda k:(proxy((k,)),k)); seeds=[(k,) for k in rank[:15]]
for low in range(4,10):seeds.append(tuple(k for k in keys if low<=k[0]<=min(low+1,10))[:24])
for node in sorted(set(slots.values())):
    same=tuple(k for k in keys if slots[k]==node)
    if len(same)>1:seeds.append(same)
for n in (4,8,12,16,20,24):
    for i in range(3):seeds.append(tuple(rng.sample(keys,min(n,len(keys)))))
beam=sorted({tuple(sorted(s)) for s in seeds if len(s)<=24},key=proxy)[:22]
for target in (4,7,10,14,18,24):
    if time.monotonic()>=deadline:break
    expanded=set(beam)
    for s in beam[:12]:
        if time.monotonic()>=deadline:break
        if len(s)<target:
            for k in rank[:28]:
                if k not in s:expanded.add(tuple(sorted(s+(k,))))
        if len(s)>2:
            for k in s:expanded.add(tuple(x for x in s if x!=k))
    beam=sorted((s for s in expanded if len(s)<=24),key=proxy)[:22]
for i in range(14):
    if time.monotonic()>=deadline:break
    s=tuple(sorted(rng.sample(keys,rng.randint(4,22))))
    for j in range(12):
        if time.monotonic()>=deadline:break
        k=rng.choice(keys);t=tuple(sorted(set(s)^{k}))
        if len(t)<=24 and proxy(t)<proxy(s):s=t
    beam.append(s)
shortlist=list(dict.fromkeys(sorted(set(beam+seeds),key=proxy)[:52]+sorted((s for s in seeds if len(s)>=8),key=proxy)[:12]))
manifest={'start':start,'deadline':deadline,'seed':seed,'parent':{'cost':parent_cost,'evm_db':parent_evm},'population':population,'trials':[]};trialroot=D/'trials';trialroot.mkdir(exist_ok=True);best=None
for deleted in shortlist:
    if time.monotonic()+55>=deadline or len(manifest['trials'])>=80:break
    if not deleted or len(deleted)>24:continue
    actions=compensation(deleted);index=len(manifest['trials']);folder=trialroot/f'{index:03d}';folder.mkdir(exist_ok=True);path=folder/'candidate.py';path.write_text(source(deleted,actions))
    result={'id':index,'deletions':[list(k) for k in deleted],'observations':[list(k) for k in sorted({t for c,t in actions if t!='one'})],'compensation':[[c,list(t) if t!='one' else 'one'] for c,t in actions],'proxy':proxy(deleted,actions),'source':str(path),'seed':seed}
    try:
        candidate=gate_cost.load_module(path);cost=gate_cost.evaluate(candidate);circuit=candidate.build_circuit();circuit.validate();result.update(cost)
        r=raw(circuit,small);err=reference-np.floor(r/128+0.5);screen=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(reference)));result['screen_evm_db']=screen
        if screen< -57.36 and time.monotonic()+10<deadline:
            r=raw(circuit,large);err=ref_large-np.floor(r/128+0.5);validation=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref_large)));result['validation_evm_db']=validation
            if validation< -57.58 and time.monotonic()+55<deadline:
                metrics=ev.evaluate(candidate,stimulus_file=R/'stimulus.npy');result['full']=metrics; obj=(float(cost['gate_cost']),metrics['evm_db'],cost['partial_product_count']);result['objectives']=obj
                result['eligible']=metrics['evm_db']< -57.6 and not any(all(x<=y for x,y in zip(p,obj)) for p in population)
                if result['eligible'] and (best is None or (obj[0],obj[2],obj[1])<(best['objectives'][0],best['objectives'][2],best['objectives'][1])):best=result
    except Exception as exc:result['error']=repr(exc)
    manifest['trials'].append(result);(folder/'result.json').write_text(json.dumps(result,indent=2)+'\n');(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(index,len(deleted),len(actions),result.get('gate_cost'),result.get('screen_evm_db'),result.get('validation_evm_db'),result.get('objectives'),result.get('error'),flush=True)
manifest['search_end']=time.monotonic();manifest['best']=best;(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('SEARCH_COMPLETE',len(manifest['trials']),'BEST',best and best['id'],flush=True)
