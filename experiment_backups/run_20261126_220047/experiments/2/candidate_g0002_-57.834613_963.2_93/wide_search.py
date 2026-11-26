"""Deadline-limited deterministic deletion and compensation search on fixed stimulus."""
import importlib.util, json, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/2/candidate_g0002_0001'
PARENT=HERE/'parent.py'
STIM=ROOT/'stimulus.npy'
SEED=420021
rng=random.Random(SEED)
start=time.monotonic()
deadline=start+30*60
sys.path.insert(0,'/home/guoliang/open_question_solver')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod
    spec.loader.exec_module(mod); return mod
parent_source=PARENT.read_text()
mod=load(PARENT,'wide_parent')
base=mod.Candidate(); a,b,c,d,z,o=base.setup()
original=base._product_columns(a,b,c,d,z,o)
assert sum(map(len,original))==93
stim=np.load(STIM,mmap_mode='r')
subset=np.asarray(stim[::343][:3072],dtype=np.int64)
validation=np.asarray(stim[::53][:20000],dtype=np.int64)
# Graph interpretation is only a proxy for local original slot signals.
def signals(circ,data):
    v=[None]*len(circ.nodes); zero=np.zeros(len(data),dtype=np.uint8)
    for bus in range(4):
        for bit in range(9): v[circ.input_ids[bus*9+bit]]=((data[:,bus]>>bit)&1).astype(np.uint8)
    for i,node in enumerate(circ.nodes):
        if v[i] is not None: continue
        kind=node.kind; x=[v[j] for j in node.inputs]
        if kind=='ZERO': v[i]=zero
        elif kind=='ONE': v[i]=1^zero
        elif kind=='NOT': v[i]=1^x[0]
        elif kind=='AND': v[i]=x[0]&x[1]
        elif kind=='OR': v[i]=x[0]|x[1]
        elif kind=='XOR': v[i]=x[0]^x[1]
        elif kind=='MUX_XOR': v[i]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else: raise ValueError(kind)
    return v
values=signals(base,subset)
slots=[(col,pos) for col in range(4,11) for pos,n in enumerate(original[col]) if n not in (z,o)]
sv={p:values[original[p[0]][p[1]]].astype(np.int32)*(1<<p[0]) for p in slots}
parent=mod.build_circuit()
parent_raw=np.asarray(parent.simulate_many(subset.tolist()),dtype=np.int32)
reference=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3])/128
norm=np.linalg.norm(reference)
def proxy(D,acts=()):
    delta=-sum((sv[p] for p in D),np.zeros(len(subset),dtype=np.int32))
    for col,node in acts: delta=delta+(1<<col)*(values[node].astype(np.int32) if node is not None else 1)
    err=reference-np.floor((parent_raw+delta)/128+.5)
    return float(np.mean(err*err))
def rank(D):
    return proxy(D)-.0003*len(D)
# Contiguous, sparse, bias-ranked, same-position and randomized greedy expansions.
patterns=[]
for strategy in range(14):
    pool=slots[:]; rng.shuffle(pool)
    if strategy==0: pool.sort()
    if strategy==1: pool.sort(reverse=True)
    if strategy==2: pool.sort(key=lambda p:(-p[0],p[1]))
    if strategy==3: pool.sort(key=lambda p:(p[1],p[0]))
    if strategy==4: pool.sort(key=lambda p:(np.mean(sv[p]),p))
    if strategy==5: pool.sort(key=lambda p:(p[0]%2,p[0],p[1]))
    if strategy>=6: pool.sort(key=lambda p:rank((p,))+rng.random()*.001)
    D=[]
    for p in pool[:24]:
        D.append(p)
        if len(D) in (3,5,7,9,12,16,20,24): patterns.append(tuple(sorted(D)))
for r in range(10):
    D=list(patterns[r][:3])
    while len(D)<24 and time.monotonic()<deadline:
        pool=[p for p in slots if p not in D]
        if not pool: break
        p=min(rng.sample(pool,min(18,len(pool))),key=lambda p:rank(D+[p]))
        D.append(p)
        if len(D) in (6,10,14,18,24): patterns.append(tuple(sorted(D)))
    for k in range(3):
        if time.monotonic()>=deadline or not D: break
        p=min(D,key=lambda p:rank([q for q in D if q!=p]))
        D.remove(p); patterns.append(tuple(sorted(D)))
patterns=sorted(set(patterns),key=rank)
# Include deliberate diverse large sets even when proxy ranks favor smaller sets.
ordering=[]
for D in patterns[:45]+patterns[45::3]+patterns[46::3]+patterns[47::3]:
    if D not in ordering: ordering.append(D)
anchor='        cols[4][4] = zero\n        return cols'
assert parent_source.count(anchor)==1

def compensation(D):
    # Coordinate descent of conditional retained-signal stumps and constants.
    # Every feature is an actual semantic signal; no absent-case don't-care.
    kept=[(c,p,n) for c in range(4,11) for p,n in enumerate(original[c])
          if (c,p) not in D and n not in (z,o)]
    options=[(None,None)]+[(n,(c,p)) for c,p,n in kept[:45]]
    options.extend((n,None) for n in base.input_ids[9:18]+base.input_ids[27:36])
    choice=[]; score=proxy(D)
    for turn in range(4):
        if time.monotonic()>=deadline: break
        candidate=None
        for col in range(4,11):
            for n,loc in options:
                if n is not None and col<6: continue
                if (col,n,loc) in choice: continue
                new=proxy(D,[(cc,nn) for cc,nn,ll in choice]+[(col,n)])
                cost=.00007 if n is None else .00020
                objective=new+cost*(1+turn)
                if candidate is None or objective<candidate[0]: candidate=(objective,col,n,loc,new)
        if candidate is None or candidate[0]>=score-.00001: break
        _,col,n,loc,score=candidate
        choice.append((col,n,loc))
    return choice,score

def source(D,acts):
    lines=[]
    if any(loc is not None for _,_,loc in acts): lines.append('        _retained = [bucket[:] for bucket in cols]')
    lines.append('        # Wide deletion, original column positions removed in reverse order.')
    for col in sorted({c for c,p in D}):
        for pos in sorted((p for c,p in D if c==col),reverse=True):
            lines.append(f'        del cols[{col}][{pos}]')
    lines.append('        # Explicit pre-compression local compensation slots.')
    for col,n,loc in acts:
        if n is None: expr='one'
        elif loc is not None: expr=f'_retained[{loc[0]}][{loc[1]}]'
        else:
            bus,bit=divmod(base.input_ids.index(n),9)
            expr=f'{("a","b","c","d")[bus]}[{bit}]'
        lines.append(f'        cols[{col}].append({expr})')
    return parent_source.replace(anchor,'        cols[4][4] = zero\n'+'\n'.join(lines)+'\n        return cols')

archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,
          'stimulus':str(STIM),'parent':{'gate_cost':967.2,'evm_db':-57.83461265306508,'partial_product_count':93},
          'original_column_lengths':[len(x) for x in original],'original_slots':[[c,p] for c,p in slots],
          'trials':[],'finalists':[]}
best=None
try:
    for idx,D in enumerate(ordering):
        if idx>=80 or time.monotonic()>=deadline: break
        acts,estimate=compensation(D)
        if time.monotonic()>=deadline: break
        folder=HERE/'trials'/f'{idx:03d}'; folder.mkdir(parents=True,exist_ok=True)
        src=folder/'candidate.py';src.write_text(source(D,acts))
        record={'index':idx,'deletions':[list(p) for p in D],
                'observations':[{'node':n,'original_slot':loc} for col,n,loc in acts if n is not None],
                'compensation':[{'column':col,'node':n,'original_slot':loc} for col,n,loc in acts],
                'proxy_uncompensated':rank(D),'proxy_compensated_mse':estimate,'source':str(src)}
        try:
            c=load(src,'trial_wide_'+str(idx)).build_circuit()
            cost=c.gatecost().total; count=c.partial_product_count
            raw=np.asarray(c.simulate_many(subset.tolist()),dtype=np.int32)
            err=reference-np.floor(raw/128+.5)
            evm=float(20*np.log10(np.linalg.norm(err)/norm))
            record.update(gate_cost=cost,partial_product_count=count,subset_evm_db=evm)
            if evm < -57.3 and count<93 and cost<967.2:
                raw=np.asarray(c.simulate_many(validation.tolist()),dtype=np.int32)
                aa,bb,cc,dd=validation.T
                refval=(aa*bb+cc*dd)/128
                err=refval-np.floor(raw/128+.5)
                vevm=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(refval)))
                record['validation_evm_db']=vevm
                if vevm < -57.6 and time.monotonic()+55<deadline:
                    env=os.environ.copy();env['PYTHONPATH']='/home/guoliang/open_question_solver'+os.pathsep+env.get('PYTHONPATH','')
                    command=[sys.executable,str(ROOT/'eval.py'),str(src),'--stimulus-file',str(STIM)]
                    proc=subprocess.run(command,capture_output=True,text=True,env=env,
                                        timeout=min(50,max(1,deadline-time.monotonic()-2)))
                    if proc.returncode==0:
                        metrics=json.loads(proc.stdout)
                        record['complete_eval']=metrics
                        manifest['finalists'].append(idx)
                        if metrics['evm_db'] < -57.6 and (best is None or cost<best[0] or
                            (cost==best[0] and metrics['evm_db']<best[1])):
                            best=(cost,metrics['evm_db'],count,str(src),idx)
                    else: record['eval_error']=proc.stderr[-1000:]
            (folder/'record.json').write_text(json.dumps(record,indent=2))
        except Exception as exc: record['failure']=repr(exc)
        manifest['trials'].append(record)
        (HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
        if idx%4==0: print('progress',idx,len(D),record.get('gate_cost'),record.get('subset_evm_db'),best,flush=True)
finally:
    manifest['end_monotonic']=time.monotonic();manifest['elapsed_seconds']=manifest['end_monotonic']-start
    manifest['best']=best
    (HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('SEARCH DONE',len(manifest['trials']),manifest['elapsed_seconds'],best,flush=True)
