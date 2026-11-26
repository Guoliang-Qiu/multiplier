"""Deadline-limited deterministic wide partial-product deletion experiment.
Only external stimulus.npy supplies data; all changes stay in product columns.
"""
import importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60
root=Path('/home/guoliang/multiplier'); here=root/'experiments/5/candidate_g0005_0003'
sys.path.insert(0,'/home/guoliang/open_question_solver')
spec=importlib.util.spec_from_file_location('frozen_parent',here/'parent.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
rng=random.Random(50931)
samples=np.load(root/'stimulus.npy',mmap_mode='r');small=np.asarray(samples[::512]);large=np.asarray(samples[::64])
def ref(data):return (data[:,0]*data[:,1]+data[:,2]*data[:,3]).astype(float)/128
rsmall=ref(small);rlarge=ref(large)
parent=module.Candidate();buses=parent.setup();original=parent._product_columns(*buses)
slots=[(c,p) for c in range(3,11) for p in range(len(original[c]))]
nodes=[original[c][p] for c,p in slots];bits=np.zeros((len(nodes),len(small)),dtype=np.uint8)
for off in range(0,len(small),64):
    values=_simulate_packed_values(parent,small[off:off+64].tolist(),input_width=9)
    for j,node in enumerate(nodes):bits[j,off:off+64]=[(values[node]>>k)&1 for k in range(min(64,len(small)-off))]
original_raw=np.asarray(module.build_circuit().simulate_many(small.tolist()),dtype=np.int64)
weights=np.array([1<<c for c,p in slots]);index={s:i for i,s in enumerate(slots)}
manifest={'seed':50931,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':996.8,'evm_db':-57.99331559074916,'partial_product_count':92},'stimulus':str(root/'stimulus.npy'),'original_columns':{str(c):list(map(int,v)) for c,v in enumerate(original)},'eligible_slots':slots,'trials':[],'shortlist':[]}
class Trial(module.Candidate):
    deletions=(); corrections=()
    def _product_columns(self,a,b,c,d,zero,one):
        cols=module.Candidate._product_columns(self,a,b,c,d,zero,one)
        for col,pos in sorted(self.deletions,reverse=True):del cols[col][pos]
        for col,kind,arg in self.corrections:
            if kind=='one':node=one
            elif kind=='retained':node=cols[arg[0]][arg[1]]
            elif kind=='input':node=(a,b,c,d)[arg[0]][arg[1]]
            elif kind=='and':node=self._and((a,b,c,d)[arg[0]][arg[1]],(a,b,c,d)[arg[2]][arg[3]])
            cols[col].append(node)
        return cols
def measure(circuit,data,reference):
    raw=np.asarray(circuit.simulate_many(data.tolist()))
    err=reference-np.floor(raw/128+.5)
    return float(np.mean(err*err)),float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(reference)))
def proxy(s):
    ids=[index[x] for x in s]
    drop=np.sum(bits[ids].astype(np.int64)*weights[ids,None],axis=0)
    err=rsmall-np.floor((original_raw-drop)/128+.5)
    return float(np.mean(err*err)+.000002*np.var(drop)+.0001*abs(np.mean(drop))-.0001*len(ids))
rank=sorted(slots,key=lambda x:(weights[index[x]]*np.sqrt(bits[index[x]].mean()*(1-bits[index[x]].mean())+.05),x))
seeds=set()
for c in range(3,11):
    row=[x for x in slots if x[0]==c]
    for k in (1,2,4,8):seeds.add(frozenset(row[:k]))
for k in (2,4,8,12,16,20,24):seeds.add(frozenset(rank[:k]))
beam=sorted(((proxy(s),s) for s in seeds if s and len(s)<=24),key=lambda x:x[0])[:20]
for depth in range(24):
    if time.monotonic()+60>=deadline:break
    options=set()
    for _,s in beam[:10]:
        for x in rank[:26]:
            if len(s)<24:options.add(s|{x})
        if len(s)>2:
            for x in sorted(s)[:5]:options.add(s-{x})
    for k in range(12):
        s=rng.choice(beam)[1]
        if len(s)<24:options.add(s|{rng.choice(slots)})
    seeds.update(options)
    beam=sorted(((proxy(s),s) for s in options if s and len(s)<=24),key=lambda x:x[0])[:20]
ordered=sorted((s for s in seeds if s and len(s)<=24),key=lambda s:(proxy(s),-len(s),sorted(s)))
chosen=[]
for target in (1,2,3,4,6,8,10,12,16,20,24):
    chosen.extend([s for s in ordered if len(s)==target][:3])
chosen.extend(s for s in ordered if s not in chosen)
best=None
for deletion_set in chosen:
    if len(manifest['trials'])>=80 or time.monotonic()+80>=deadline:break
    deletion=tuple(sorted(deletion_set));Trial.deletions=deletion;Trial.corrections=()
    trial={'deletions':deletion,'proxy':proxy(deletion_set)}
    try:
        bare=Trial()._build_circuit();m,e=measure(bare,small,rsmall)
        trial.update(bare_evm=e,bare_cost=bare.gatecost().total)
        corrections=();score=m+.000015*float(bare.gatecost().total);current=(m,e,bare)
        choices=[((col,'one',()),) for col in range(4,11)]
        for col in range(5,11):
            for pos in range(min(3,len(original[col]))):
                if (col,pos) not in deletion_set:
                    newpos=pos-sum((col,q) in deletion_set for q in range(pos))
                    choices.append(((col,'retained',(col,newpos)),))
            for bus in range(4):choices.append(((col,'input',(bus,min(8,col-5))),))
        for step in range(3):
            if time.monotonic()+60>=deadline:break
            proposals=[]
            for action in choices:
                if time.monotonic()+55>=deadline:break
                Trial.corrections=corrections+action
                circuit=Trial()._build_circuit();cost=float(circuit.gatecost().total)
                if cost>=1010:continue
                cm,ce=measure(circuit,small,rsmall)
                proposals.append((cm+.000015*cost+.0001*len(Trial.corrections),cm,ce,action,circuit))
            if not proposals:break
            winner=min(proposals,key=lambda x:x[0])
            if winner[0]>=score-1e-6:break
            score=winner[0];corrections+=winner[3];current=(winner[1],winner[2],winner[4])
        circuit=current[2];lm,le=measure(circuit,large,rlarge)
        cost=float(circuit.gatecost().total);count=int(circuit.partial_product_count)
        trial.update(corrections=corrections,small_evm=current[1],large_evm=le,gate_cost=cost,partial_product_count=count)
        if le < -57.65 and (best is None or (cost<best['gate_cost'] and count<=best['partial_product_count']) or (le<best['large_evm'] and cost<=best['gate_cost']+12 and count<best['partial_product_count'])):
            best=trial.copy();manifest['shortlist'].append(best)
        print('trial',len(manifest['trials'])+1,'deleted',len(deletion),'comp',len(corrections),'cost',cost,'evm',round(le,4),flush=True)
    except Exception as exc:trial['exception']=repr(exc);print('trial error',repr(exc),flush=True)
    manifest['trials'].append(trial)
    (here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['search_end_monotonic']=time.monotonic();manifest['best']=best
(here/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('BEST',best,flush=True)
