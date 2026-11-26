"""Deadline-limited deterministic wide partial-product heuristic search.

All screening uses subsets of the configured stimulus.npy, not generated data.
"""
import json, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic()
deadline=start+30*60
seed=2917
rng=random.Random(seed)
root=Path('/home/guoliang/multiplier')
here=root/'experiments/1/candidate_g0001_0002'
sys.path.insert(0,str(root))
import eval as ev
import gate_cost as gc
parent=here/'parent.py'
source=parent.read_text()
module=gc.load_module(parent)
model=module.Candidate()
a,b,c,d,z,o=model.setup()
columns=model._product_columns(a,b,c,d,z,o)
slots=[(col,pos,node) for col in range(11) for pos,node in enumerate(columns[col])]
assert sum(map(len,columns))==93
stim=ev.load_stimulus(root/'stimulus.npy',num_inputs=4)
small=stim[::max(1,len(stim)//8192)][:8192]
medium=stim[::max(1,len(stim)//32768)][:32768]
reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(float)/128
reference_medium=(medium[:,0]*medium[:,1]+medium[:,2]*medium[:,3]).astype(float)/128
# Evaluate the original pre-compression DAG in packed NumPy arrays.
values=[]
leaf_count={k:0 for k in ('IN_A','IN_B','IN_C','IN_D')}
for node in model.nodes:
    k=node.kind
    if k=='ZERO': v=np.zeros(len(small),dtype=np.int64)
    elif k=='ONE': v=np.ones(len(small),dtype=np.int64)
    elif k in leaf_count:
        v=((small[:,('IN_A','IN_B','IN_C','IN_D').index(k)]>>leaf_count[k])&1).astype(np.int64)
        leaf_count[k]+=1
    else:
        q=[values[i] for i in node.inputs]
        if k=='AND': v=q[0]&q[1]
        elif k=='OR': v=q[0]|q[1]
        elif k=='XOR': v=q[0]^q[1]
        elif k=='NOT': v=1^q[0]
        elif k=='MUX_XOR': v=q[4]^((q[0]&q[1])|(q[2]&q[3]))
        else: raise ValueError(k)
    values.append(v)
weighted={(c,p):values[node]*(1<<c) for c,p,node in slots}
base=sum((values[node]*(1<<c) for c,bucket in enumerate(columns) for node in bucket),np.zeros(len(small),dtype=np.int64))

def score(deletions,comp=()):
    removed=sum((weighted[s] for s in deletions),np.zeros(len(small),dtype=np.int64))
    correction=sum((values[node]*(1<<c) for c,node in comp),np.zeros(len(small),dtype=np.int64))
    raw=(base-removed+correction)&((1<<18)-1)
    raw=((raw^(1<<17))-(1<<17))//64*64
    err=reference-np.floor(raw/128+0.5)
    return float(np.mean(err*err)),float(np.mean(removed)),float(np.var(removed))

frequency={n:sum(x==n for _,_,x in slots) for _,_,n in slots}
priority={ (c,p):float(np.mean(weighted[c,p]))+.03*float(np.std(weighted[c,p]))-2/frequency[n] for c,p,n in slots}
allslots=list(weighted)
seeds=[]
for c in range(3,11):
    group=[(x,p) for x,p,_ in slots if x==c]
    for size in (1,2,4,8): seeds.append(tuple(group[:size]))
for node in frequency:
    group=tuple((c,p) for c,p,n in slots if n==node)
    if len(group)>1: seeds.append(group)
for n in (2,4,8,12,16,20,24):
    seeds.append(tuple(sorted(priority,key=priority.get)[:n]))
for _ in range(25): seeds.append(tuple(rng.sample(allslots,rng.randint(2,16))))
beam=[tuple()]
ranked=[]
seen=set()
for size in (1,2,3,4,6,8,10,12,16,20,24):
    if time.monotonic()>=deadline: break
    pool=[]
    for current in seeds+beam:
        if time.monotonic()>=deadline: break
        current=tuple(sorted(set(current)))[:24]
        if current and len(current)<=size: pool.append(current)
        if len(current)<size:
            for slot in sorted(priority,key=priority.get)[:28]:
                if slot not in current: pool.append(tuple(sorted(current+(slot,))))
        if len(current)>2: pool.append(current[:-1]) # backward deletion
    for _ in range(24): # random-restart hill climbing
        if time.monotonic()>=deadline: break
        current=rng.choice(pool) if pool else tuple()
        mutated=tuple(sorted(set(current)^{rng.choice(allslots)}))
        if 0<len(mutated)<=24: pool.append(mutated)
    results=[]
    for trial in pool:
        if time.monotonic()>=deadline: break
        if not trial or trial in seen: continue
        seen.add(trial)
        mse,bias,var=score(trial)
        results.append((mse+.0000000003*abs(bias)+.00000000002*var,trial))
    results.sort()
    beam=[s for _,s in results[:10]]
    ranked+=results[:7]
ranked += [(score(s)[0],tuple(sorted(set(s)))) for s in seeds if s and len(s)<=24]
ranked=sorted(set((round(v,11),s) for v,s in ranked),key=lambda x:(x[0],-len(x[1])))
buckets={}
for item in ranked: buckets.setdefault(min(len(item[1])//4,6),[]).append(item)
queue=[]
for i in range(13):
    for bucket in sorted(buckets):
        if i<len(buckets[bucket]): queue.append(buckets[bucket][i])

# Coordinate-descent over weighted action columns using retained observation
# bits; repeated and nonconsecutive actions are allowed. No sampled don't-cares.
def compensate(deletions):
    retained=[(c,p,n) for c,p,n in slots if (c,p) not in deletions and c<=7]
    actions={(c,o):'ONE' for c in range(3,11)}
    for col,pos,n in retained:
        for dst in range(max(3,col-1),min(11,col+3)):
            actions[dst,n]=(col,pos)
    selected=[]
    target=score(deletions)[0]
    for _ in range(8):
        if time.monotonic()>=deadline: break
        winner=None
        for (col,node),observation in sorted(actions.items()):
            if time.monotonic()>=deadline: break
            trial=selected+[(col,node)]
            metric=score(deletions,trial)[0]+.00012*len(trial)+.00002*(node!=o)
            if metric<target-.00013 and (winner is None or metric<winner[0]):
                winner=(metric,col,node)
        if winner is None: break
        target=winner[0]
        selected.append((winner[1],winner[2]))
    return selected,target

before,tail=source.split('    def _product_columns(self, a, b, c, d, zero, one):',1)
after='\ndef build_circuit():'+tail.split('\ndef build_circuit():',1)[1]
def export(deletions,comp):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted slots and add local pre-compression compensation."""',
           '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
           '        # Preserve the original parent local approximation.',
           '        del columns[3][1]','        del columns[3][0]',
           '        columns[4].append(self._mux_xor(d[1], d[0], d[1],',
           '                                        self._not(c[2]), self._and(d[0], c[3])))',
           '        del columns[4][6]','        columns[4].append(one)',
           '        del columns[4][1]','        columns[4].append(zero)',
           '        # Snapshot observations BEFORE reverse-order deletion.',
           '        observations = {(col, pos): node for col, bucket in enumerate(columns)',
           '                        for pos, node in enumerate(bucket)}']
    for col,pos in sorted(deletions,reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    info=[]
    for col,node in comp:
        if node==o: expression='one'; observed='ONE'
        else:
            observed=next((c,p) for c,p,n in slots if n==node and (c,p) not in deletions)
            expression=f'observations[{observed!r}]'
        lines.append(f'        columns[{col}].append({expression})')
        info.append((col,observed))
    return before+'\n'.join(lines)+'\n        return columns\n'+after,info

archive=json.loads((root/'generations/pareto_archive/archive.json').read_text())
population=[r['objectives'] for r in archive['records']]
def dominates(a,b):
    return all(x<=y+1e-8 for x,y in zip(a,b)) and any(x<y-1e-8 for x,y in zip(a,b))
manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,'cap':80,
          'parent':{'gate_cost':997.8,'evm_db':-57.99331559074916,'partial_product_count':93,'proxy_mse':score(())[0]},
          'original_columns':[[{'position':p,'node':n,'kind':model.nodes[n].kind} for p,n in enumerate(bucket)] for bucket in columns],
          'population':population,'trials':[],'finalists':[]}
for number,(proxy,chosen) in enumerate(queue[:80],1):
    if time.monotonic()+9>=deadline: break
    comp,adjusted=compensate(chosen)
    if time.monotonic()+9>=deadline: break
    trial=here/f'trial_{number:03d}'
    trial.mkdir(exist_ok=True)
    path=trial/'candidate.py'
    text,observations=export(chosen,comp)
    path.write_text(text)
    record={'trial':number,'deletions':chosen,'observations_and_compensation_columns':observations,
            'seed':seed,'proxy_score':proxy,'compensated_proxy':adjusted,'path':str(path)}
    try:
        mod=gc.load_module(path)
        cost=gc.evaluate(mod)
        record['gate_cost']=cost
        circuit=mod.build_circuit()
        raw=np.asarray(circuit.simulate_many(small.tolist()))
        err=reference-np.floor(raw/128+.5)
        screen=float(20*np.log10(np.sqrt(np.sum(err*err)/np.sum(reference*reference))))
        record['screen_evm_db']=screen
        if screen < -57.55 and not any(dominates(p,[cost['gate_cost'],screen-.2,cost['partial_product_count']]) for p in population):
            raw=np.asarray(circuit.simulate_many(medium.tolist()))
            err=reference_medium-np.floor(raw/128+.5)
            validation=float(20*np.log10(np.sqrt(np.sum(err*err)/np.sum(reference_medium*reference_medium))))
            record['validation_evm_db']=validation
            if validation < -57.58 and time.monotonic()+50<deadline:
                result=ev.evaluate(ev.load_module(path),root/'stimulus.npy')
                record['complete_eval']=result
                point=[cost['gate_cost'],result['evm_db'],cost['partial_product_count']]
                if result['evm_db'] < -57.6 and not any(dominates(p,point) for p in population):
                    manifest['finalists'].append(record)
    except Exception as exc: record['error']=repr(exc)
    manifest['trials'].append(record)
    (here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('trial',number,'deleted',len(chosen),'cost',record.get('gate_cost',record.get('error')),'evm',record.get('complete_eval',{}).get('evm_db',record.get('screen_evm_db')),flush=True)
manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['search_deadline_reached']=time.monotonic()>=deadline
(here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('FINISHED',len(manifest['trials']),'FINALISTS',len(manifest['finalists']),flush=True)
