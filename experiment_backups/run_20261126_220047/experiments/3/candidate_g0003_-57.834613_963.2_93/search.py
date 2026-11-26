"""Deterministic, bounded wide partial-product deletion and compensation search."""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT=Path('/home/guoliang/multiplier')
EXP=ROOT/'experiments/3/candidate_g0003_0001'
PARENT=(EXP/'parent.py').read_text()
STIM=ROOT/'stimulus.npy'
SEED=19073
start=time.monotonic()
deadline=start+30*60
rng=random.Random(SEED)
env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver',PYTHONPATH='/home/guoliang/open_question_solver')
marker='        # Statistical substitution of column 4, slot 4.\n        cols[4][4] = zero\n        return cols'
assert PARENT.count(marker)==1
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
spec=importlib.util.spec_from_file_location('frozen_parent',EXP/'parent.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
original=mod.Candidate._compress_columns
layout=[]
def intercept(self):
    global layout
    layout=[list(col) for col in self._columns]
    original(self)
mod.Candidate._compress_columns=intercept
base=mod.build_circuit()
mod.Candidate._compress_columns=original
slots=[(col,pos,n) for col in range(4,11) for pos,n in enumerate(layout[col]) if n not in (base._zero,base._one)]
work=np.load(STIM,mmap_mode='r')
subset=np.asarray(work[np.arange(0,len(work),max(1,len(work)//8192))[:8192]],dtype=np.int64)
small=subset[:1024];large=subset[:8192]
refs=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3])/128
base_raw=np.asarray(base.simulate_many(subset.tolist()),dtype=np.int64)
values={n:np.empty(len(subset),dtype=np.uint8) for _,_,n in slots}
for i in range(0,len(subset),64):
    chunk=subset[i:i+64].tolist()
    packed=_simulate_packed_values(base,chunk,input_width=9)
    bits=np.arange(len(chunk),dtype=np.uint64)
    for n in values:values[n][i:i+len(chunk)]=((np.uint64(packed[n])>>bits)&1).astype(np.uint8)
info=[]
for col,pos,n in slots:
    x=values[n].astype(float);v=(2.**col)*x
    info.append({'pair':(col,pos),'node':n,'bias':float(v.mean()),'variance':float(v.var()),'rate':float(x.mean())})
ranked=sorted(info,key=lambda z:(z['variance']**.5+abs(z['bias']))/(2**max(0,z['pair'][0]-5)))
def triples(obj):
    if isinstance(obj,dict):
        if 'objectives' in obj and isinstance(obj['objectives'],list) and len(obj['objectives'])==3:
            yield tuple(float(x) for x in obj['objectives'])
        for v in obj.values():yield from triples(v)
    elif isinstance(obj,list):
        for v in obj:yield from triples(v)
population=list(triples(json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())))
population+=list(triples(json.loads((ROOT/'generations/2/summary.json').read_text())))
assert population
def dominated(point):
    return any(all(a<=b+1e-9 for a,b in zip(old,point)) and any(a<b-1e-9 for a,b in zip(old,point)) for old in population)
trials=EXP/'trials';trials.mkdir(exist_ok=True)
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,'limit':80,'parent':{'gate_cost':963.2,'evm_db':-57.83461265306508,'partial_product_count':93},'original_columns':{str(c):[{'position':j,'node':n,'kind':base.nodes[n].kind} for j,n in enumerate(layout[c])] for c in range(4,11)},'slot_statistics':info,'population_objectives':population,'trials':[],'chosen':None}
def save():(EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
save()
def source(deletions,comp):
    lines=[]
    for col,pos in sorted(deletions,reverse=True):lines.append(f'        cols[{col}].pop({pos})')
    # Compensation observations reference original parent node semantics by storing
    # the original node as an additional retained column signal, if present.
    for col,kind,obs in comp:
        if kind=='ONE':expr='one'
        elif kind=='INPUT':expr=f'{obs[0]}[{obs[1]}]'
        else:raise ValueError(kind)
        lines.append(f'        cols[{col}].append({expr})')
    patch='        # Delete original positions in reverse order; preserve real weighted slots.\n'+'\n'.join(lines)+'\n'
    return PARENT.replace(marker,'        # Statistical substitution of column 4, slot 4.\n        cols[4][4] = zero\n'+patch+'        return cols')
def eval_subset(circuit,data):
    raw=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
    target=(data[:,0]*data[:,1]+data[:,2]*data[:,3])/128
    err=target-np.floor(raw/128+0.5)
    return float(np.mean(err*err)),float(err.mean()),float(np.mean(np.abs(err)))
base_small,_,_=eval_subset(base,small);base_large,_,_=eval_subset(base,large)
# Input bits form cheap shared observation signals, valid on every stimulus.
observations=[(bus,k,((subset[:,i]>>k)&1).astype(np.uint8)) for i,bus in enumerate('abcd') for k in range(3,9)]
def proxy(deletions,comp):
    change=np.zeros(len(subset),dtype=float)
    for c,p in deletions:change-=2.**c*values[layout[c][p]]
    for c,kind,obs in comp:
        if kind=='ONE':change+=2.**c
        else:change+=2.**c*next(v for b,k,v in observations if (b,k)==tuple(obs))
    estimated=np.floor((base_raw+change)/128+0.5)
    err=refs-estimated
    crossings=float(np.mean(np.floor(base_raw/128+0.5)!=estimated))
    return float(np.mean(err*err)),crossings,float(change.mean()),float(change.var()),float(len(deletions)-len(comp))
def compensations(deletions):
    variants=[()]+[((c,'ONE',None),) for c in (5,6,7,8,9,10)]
    for b,k,_ in observations:
        for target in (6,7,8,9):variants.append(((target,'INPUT',(b,k)),))
    scored=sorted(((proxy(deletions,v)[0]+.00003*len(v),v) for v in variants),key=lambda a:a[0])
    for _,v in scored[:2]:
        for target in (6,7,8,9):
            for b,k,_ in observations[:12]:variants.append(v+((target,'INPUT',(b,k)),))
            variants.append(v+((target,'ONE',None),))
    return min(variants,key=lambda v:proxy(deletions,v)[0]+.00003*len(v))
seen=set();champ=None;beam=[frozenset()];iteration=0
while len(manifest['trials'])<80 and time.monotonic()<deadline-12:
    iteration+=1;proposals=[]
    if iteration<=5:
        for existing in beam[:5]:
            for item in ranked[:24]:
                pair=tuple(item['pair'])
                if pair not in existing:proposals.append(frozenset((*existing,pair)))
    for col in range(4,11):
        for size in (2,3,4,6,8,12,16,20,24):
            window=[(c,p) for c,p,n in slots if col<=c<=min(10,col+2)]
            if len(window)>=size:proposals.append(frozenset(window[:size]))
    for _ in range(25):
        size=rng.choice((2,3,4,5,7,9,12,16,20,24))
        top=ranked[:rng.choice((18,35,len(ranked)))]
        proposals.append(frozenset(tuple(z['pair']) for z in rng.sample(top,min(size,len(top)))))
    for current in beam:
        for pair in current:proposals.append(current-{pair})
    proposals=[p for p in proposals if p and len(p)<=24 and p not in seen]
    if not proposals:break
    scored=[]
    for p in proposals:
        if time.monotonic()>=deadline-12:break
        cp=compensations(p);pp=proxy(p,cp)
        score=pp[0]/max(base_large,1e-9)+.008*len(cp)-.007*len(p)+.0004*pp[1]
        scored.append((score,p,cp,pp))
    scored.sort(key=lambda a:a[0]);beam=[x[1] for x in scored[:6]]
    for score,ds,cp,pp in scored[:min(10,80-len(manifest['trials']))]:
        if time.monotonic()>=deadline-12:break
        if ds in seen:continue
        seen.add(ds);tid=len(manifest['trials']);directory=trials/f'{tid:03d}';directory.mkdir(exist_ok=True)
        path=directory/'candidate.py';path.write_text(source(ds,cp))
        record={'id':tid,'deletions':sorted(ds),'compensation':cp,'proxy':pp,'ranking_score':score,'iteration':iteration}
        try:
            spec=importlib.util.spec_from_file_location('trial_'+str(tid),path)
            m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
            circuit=m.build_circuit();circuit.validate();cost=circuit.gatecost().total
            record.update(cost=cost,partial_product_count=circuit.partial_product_count)
            mse,bias,mae=eval_subset(circuit,small)
            record.update(small_mse=mse,small_bias=bias,small_mae=mae)
            if mse<base_small*1.35 or (cost<950 and mse<base_small*1.9):
                mse,bias,mae=eval_subset(circuit,large)
                record.update(large_mse=mse,large_bias=bias,large_mae=mae)
                if mse<base_large*1.045 and cost<963.2 and time.monotonic()<deadline-65:
                    gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,env=env,timeout=12,check=True)
                    ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(STIM)],capture_output=True,text=True,env=env,timeout=min(90,max(60,deadline-time.monotonic()-10)),check=True)
                    record['complete_gate_cost']=json.loads(gc.stdout);record['complete_eval']=json.loads(ev.stdout)
                    point=(record['complete_gate_cost']['gate_cost'],record['complete_eval']['evm_db'],record['complete_gate_cost']['partial_product_count'])
                    record['eligible']=point[1]<-57.6 and not dominated(point)
                    if record['eligible'] and (champ is None or point[0]<champ[0][0] or (point[0]==champ[0][0] and point[1]<champ[0][1])):champ=(point,path,tid)
        except Exception as exc:record['exception']=repr(exc)
        manifest['trials'].append(record);save()
    if iteration>=10:break
manifest['elapsed_search_seconds']=time.monotonic()-start
manifest['search_finished_by']='deadline' if time.monotonic()>=deadline-12 else 'iterations_or_trial_cap'
manifest['chosen']=None if champ is None else {'objective':champ[0],'source':str(champ[1]),'trial_id':champ[2]}
save()
print(json.dumps({'trials':len(manifest['trials']),'elapsed':manifest['elapsed_search_seconds'],'chosen':manifest['chosen'],'base_subset_mse':[base_small,base_large]}))
