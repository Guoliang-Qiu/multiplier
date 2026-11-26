"""Deterministic wide-slot deletion search on fixed evaluator stimulus."""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT=Path('/home/guoliang/multiplier'); DIR=ROOT/'experiments/8/candidate_g0008_0003'
clock=json.loads((DIR/'search_clock.json').read_text()); start=clock['start']; deadline=clock['deadline']; seed=clock['seed']; rng=random.Random(seed)
sys.path.insert(0,'/home/guoliang/open_question_solver')
spec=importlib.util.spec_from_file_location('parent', DIR/'parent.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
parent=(DIR/'parent.py').read_text(); prefix=parent.split('    def _product_columns(self, a, b, c, d, zero, one):')[0]; suffix='\ndef build_circuit():'+parent.split('\ndef build_circuit():')[1]
obj=mod.Candidate(); a,b,c,d,z,o=obj.setup(); cols=obj._product_columns(a,b,c,d,z,o)
assert sum(map(len,cols))==99
(DIR/'original_columns.json').write_text(json.dumps(cols,indent=2)+'\n')
stim=np.load(ROOT/'stimulus.npy',mmap_mode='r'); small=np.asarray(stim[::512],dtype=np.int64); large=np.asarray(stim[::128],dtype=np.int64)
refsmall=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
reflarge=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128

def signals(x):
    v=[None]*len(obj.nodes)
    for j,node in enumerate(obj.nodes):
        k=node.kind; ids=node.inputs
        if k=='ZERO':v[j]=np.zeros(len(x),dtype=np.uint8)
        elif k=='ONE':v[j]=np.ones(len(x),dtype=np.uint8)
        elif k.startswith('IN_'):v[j]=((x[:,'ABCD'.index(k[-1])]>>(obj.input_ids.index(j)%9))&1).astype(np.uint8)
        elif k=='NOT':v[j]=1-v[ids[0]]
        elif k=='AND':v[j]=v[ids[0]]&v[ids[1]]
        elif k=='OR':v[j]=v[ids[0]]|v[ids[1]]
        elif k=='XOR':v[j]=v[ids[0]]^v[ids[1]]
        elif k=='MUX_XOR':v[j]=v[ids[4]]^((v[ids[0]]&v[ids[1]])|(v[ids[2]]&v[ids[3]]))
        else:raise ValueError(k)
    return v
V=signals(small); slots=[(c,p,n) for c,bucket in enumerate(cols[:11]) for p,n in enumerate(bucket) if c>=3 and n not in (z,o)]
parent_raw=np.asarray(mod.build_circuit().simulate_many(small.tolist()),dtype=np.int64)
exact=small[:,0]*small[:,1]+small[:,2]*small[:,3]
base_residual=exact-parent_raw
vectors={(c,p):V[n].astype(float)*(1<<c) for c,p,n in slots}
features=sorted(set(n for c,p,n in slots)|set(obj.input_ids)); features=[n for n in features if n not in (z,o)]
values={n:V[n].astype(float) for n in features}
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text());front=[tuple(r['objectives']) for r in archive['records']]
for p in (ROOT/'generations/8').glob('*.json'):
    try:
        item=json.loads(p.read_text());front.append(tuple(item['objectives'])) if 'objectives' in item else None
    except ValueError:pass
manifest={'start':start,'deadline':deadline,'seed':seed,'stimulus':str(ROOT/'stimulus.npy'),'parent':{'gate_cost':1049,'evm_db':-58.22801352282732,'partial_product_count':99},'population':front,'trials':[],'best':None,'small_cases':len(small),'large_cases':len(large)}
def persist():(DIR/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
persist()

def proxy(deletes,comps):
    lost=sum((vectors[p] for p in deletes),np.zeros(len(small)))
    restored=sum(((1<<c)*(values[n] if n is not None else np.ones(len(small))) for c,n in comps),np.zeros(len(small)))
    raw=parent_raw-lost+restored
    e=refsmall-np.floor(raw/128+.5)
    residual=base_residual+lost-restored
    result=float(np.mean(e*e)+0.000012*np.var(residual)+0.000004*np.mean(residual)**2-0.00012*(len(deletes)-2*len(comps)))
    return result

def compensate(deletes):
    lost=sum((vectors[p] for p in deletes),np.zeros(len(small)))
    result=[]
    for _ in range(5):
        if time.monotonic()>=deadline:break
        best=(proxy(deletes,result),None)
        restored=sum(((1<<c)*(values[n] if n is not None else np.ones(len(small))) for c,n in result),np.zeros(len(small)))
        residual=base_residual+lost-restored
        for c in range(3,9):
            if time.monotonic()>=deadline:break
            ranked=sorted(features,key=lambda n:abs(float(np.mean(residual*values[n]))),reverse=True)[:16]
            for n in [None]+ranked:
                s=proxy(deletes,result+[(c,n)])
                if s<best[0]-1e-9:best=(s,(c,n))
        if best[1] is None:break
        result.append(best[1])
    return result

def source(deletes,comps):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):','        """Delete original weighted slots; insert local retained-signal compensation."""','        columns = self._product_columns_parent(a, b, c, d, zero, one)']
    for c,p in sorted(deletes,reverse=True):lines.append(f'        del columns[{c}][{p}]')
    for c,n in comps:lines.append(f'        columns[{c}].append({"one" if n is None else n})')
    return prefix+'\n'.join(lines+['        return columns',''])+suffix

def trial(deletes,comps):
    if time.monotonic()>=deadline-85 or len(manifest['trials'])>=80:return
    i=len(manifest['trials']);tdir=DIR/'trials'/f'{i:03d}';tdir.mkdir(parents=True,exist_ok=True);path=tdir/'candidate.py';path.write_text(source(deletes,comps))
    rec={'id':i,'deletion_slots':sorted(map(list,deletes)),'compensation':[{'column':c,'observation':n,'expression':'ONE' if n is None else f'node_{n}'} for c,n in comps],'seed':seed,'proxy':proxy(deletes,comps)}
    manifest['trials'].append(rec);persist()
    try:
        s=importlib.util.spec_from_file_location(f'trial_{i}',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);circ=m.build_circuit();circ.validate()
        rec['gate_cost']=circ.gatecost().total;rec['partial_product_count']=circ.partial_product_count
        for label,x,ref in [('small',small,refsmall),('large',large,reflarge)]:
            if time.monotonic()>=deadline:break
            raw=np.asarray(circ.simulate_many(x.tolist()),dtype=float)
            mse=float(np.mean((ref-np.floor(raw/128+.5))**2));evm=float(10*np.log10(mse/np.mean(ref*ref)))
            rec[label]={'mse':mse,'evm_db':evm}
            if label=='small' and evm>-57.45:break
        if 'large' in rec and rec['large']['evm_db']<-57.75:
            v=(rec['gate_cost'],rec['large']['evm_db'],rec['partial_product_count'])
            if not any(all(a<=b+1e-8 for a,b in zip(old,v)) for old in front) and time.monotonic()<deadline-70:
                env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
                for name,args in [('cost',['python','gate_cost.py',str(path)]),('full',['python','eval.py',str(path),'--stimulus-file',str(ROOT/'stimulus.npy')])]:
                    if time.monotonic()>=deadline-60:break
                    proc=subprocess.run(args,cwd=ROOT,env=env,capture_output=True,text=True,timeout=55,check=True)
                    rec[name]=json.loads(proc.stdout)
                if 'full' in rec and 'cost' in rec:
                    vector=(rec['cost']['gate_cost'],rec['full']['evm_db'],rec['cost']['partial_product_count']);rec['complete_vector']=vector
                    rec['eligible']=vector[1]<-57.6 and not any(all(a<=b+1e-8 for a,b in zip(old,vector)) for old in front)
                    if rec['eligible']:
                        old=manifest['best']
                        if old is None or vector[0]<old['vector'][0] or (vector[0]==old['vector'][0] and vector[1]<old['vector'][1]):manifest['best']={'id':i,'vector':vector,'path':str(path)}
    except Exception as ex:rec['failure']=repr(ex)
    persist()

bycol={c:[(cc,p) for cc,p,n in slots if cc==c] for c in range(3,11)}
rank=sorted(slots,key=lambda t:(t[0],abs(float(V[t[2]].mean())-.5),t[1]))
proposals=[]
for c in range(3,11):
    for n in (1,2,3,4,6,8):proposals.extend([bycol[c][:n],bycol[c][-n:]])
for size in (2,3,4,6,8,12,16,20,24):
    proposals.append([(c,p) for c,p,n in rank[:size]])
    pool=[(c,p) for c,p,n in slots if c<=min(10,3+size//3)]
    if len(pool)>=size:
        for _ in range(4):proposals.append(rng.sample(pool,size))
beam=[([],0)]
for depth in range(1,25):
    if time.monotonic()>=deadline-85:break
    choices=[]
    for old,_ in beam:
        for c,p,n in rng.sample(slots,min(12,len(slots))):
            new=old+[(c,p)]
            if len(set(new))==len(new):choices.append((new,proxy(new,[])))
    beam=sorted(choices,key=lambda x:x[1])[:5]
    if depth in (3,5,8,12,16,20,24):proposals.extend(x for x,_ in beam[:3])
for base in list(proposals[-20:]):
    if len(base)>5:
        for i in range(min(4,len(base))):proposals.append(base[:i]+base[i+1:])
for _ in range(24):
    if time.monotonic()>=deadline-85:break
    k=rng.choice((3,4,5,6,8,10,12,16,20,24));base=rng.sample(slots,k);best=proxy([(c,p) for c,p,n in base],[])
    for _ in range(12):
        if time.monotonic()>=deadline-85:break
        candidate=base[:];candidate[rng.randrange(k)]=rng.choice(slots)
        keys=[(c,p) for c,p,n in candidate]
        if len(set(keys))==k and proxy(keys,[])<best:base,best=candidate,proxy(keys,[])
    proposals.append([(c,p) for c,p,n in base])
seen=set();proposals.sort(key=lambda x:(len(x)//4,proxy(x,[]),rng.random()))
for dels in proposals:
    if time.monotonic()>=deadline-85 or len(manifest['trials'])>=80:break
    dels=tuple(sorted(set(dels)))
    if not dels or len(dels)>24 or dels in seen:continue
    seen.add(dels);comp=compensate(dels)
    for candidate in ([],comp,comp[:-1] if comp else []):
        if time.monotonic()>=deadline-85 or len(manifest['trials'])>=80:break
        trial(dels,candidate)
manifest['search_finished_monotonic']=time.monotonic();persist()
print(json.dumps({'trials':len(manifest['trials']),'best':manifest['best'],'remaining':deadline-time.monotonic()}))
