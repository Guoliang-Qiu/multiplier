"""Deterministic wide original-slot deletion with bounded heuristic compensation.
The fixed external stimulus is the only workload; final acceptance uses eval.py.
"""
import importlib.util
import json
import math
from pathlib import Path
import random
import time
import numpy as np
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

ROOT=Path('/home/guoliang/multiplier')
DIR=ROOT/'experiments/2/candidate_g0002_0008'
start=time.monotonic()
deadline=start+30*60
rng=random.Random(280008)
sp=importlib.util.spec_from_file_location('frozen_parent',DIR/'parent.py')
mod=importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
work=np.load(ROOT/'stimulus.npy',mmap_mode='r')
small=work[np.arange(0,len(work),293)[:3000]]
medium=work[np.arange(0,len(work),71)[:12000]]

def metric(circ,data):
    ref=(data[:,0].astype(np.int64)*data[:,1]+data[:,2].astype(np.int64)*data[:,3])/128.
    raws=np.asarray(circ.simulate_many(data.tolist()))
    err=ref-np.floor(raws/128.+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))

class Capture(mod.Candidate):
    def _product_columns(self,a,b,c,d,zero,one):
        self.original=[list(x) for x in self._product_columns_before_compensation(a,b,c,d,zero,one)]
        return super()._product_columns(a,b,c,d,zero,one)
    def _compress_columns(self):
        self.before=[list(x) for x in self._columns]
        super()._compress_columns()
base=Capture()._build_circuit()
original=base.original
# Stable mapping to the parent column after its existing five original deletions.
prior={(3,0),(3,1),(4,0),(4,1),(4,6)}
locations={}
for col in range(11):
    cursor=0
    for pos,node in enumerate(original[col]):
        if (col,pos) in prior: continue
        while cursor<len(base.before[col]) and base.before[col][cursor]!=node: cursor+=1
        if cursor>=len(base.before[col]): break
        locations[col,pos]=cursor
        cursor+=1
print('layout', [(i,len(x)) for i,x in enumerate(original[:11])],
      'mapped',len(locations),'parent',base.partial_product_count,flush=True)

# Retained input bus bits are zero-cone observation signals; combinations use
# shared library primitives and remain local pre-compression predicates.
def predicate(self,recipe,a,b,c,d,zero,one):
    buses={'a':a,'b':b,'c':c,'d':d}
    if recipe[0]=='one':return one
    if recipe[0]=='bit':return buses[recipe[1]][recipe[2]]
    if recipe[0]=='not':return self._not(buses[recipe[1]][recipe[2]])
    if recipe[0]=='g':return self._mux_xor(d[1],d[0],d[1],self._not(c[2]),self._and(d[0],c[3]))
    u=buses[recipe[1]][recipe[2]]; v=buses[recipe[3]][recipe[4]]
    return {'and':self._and,'or':self._or,'xor':self._xor}[recipe[0]](u,v)

def candidate(deletions,comp=()):
    class Trial(mod.Candidate):
        def _product_columns(self,a,b,c,d,zero,one):
            """Delete mapped ORIGINAL slots and insert explicit Boolean bits."""
            cols=mod.Candidate._product_columns(self,a,b,c,d,zero,one)
            for col,pos in sorted(deletions,reverse=True):
                del cols[col][locations[col,pos]]
            for col,recipe in comp:
                cols[col].append(predicate(self,recipe,a,b,c,d,zero,one))
            return cols
    return Trial

# Weighted signed contributions, residual bias and rounded-boundary crossings.
probe=small[:768]
values={n:[] for c,p in locations for n in [original[c][p]]}
for j in range(0,len(probe),64):
    group=probe[j:j+64].tolist()
    packed=_simulate_packed_values(base,group,input_width=9)
    for n,v in values.items(): v.extend((packed[n]>>k)&1 for k in range(len(group)))
values={n:np.asarray(v,dtype=np.float64) for n,v in values.items()}
raw=np.asarray(base.simulate_many(probe.tolist()))
ref=(probe[:,0].astype(np.int64)*probe[:,1]+probe[:,2].astype(np.int64)*probe[:,3])/128.
ranks=[]
for (c,p) in locations:
    v=values[original[c][p]]*(2**c)
    error=ref-np.floor((raw-v)/128+.5)
    score=np.mean(error*error)+.00002*abs(v.mean())+.000001*v.var()
    ranks.append((float(score),(c,p)))
ranks.sort()
keys=[k for _,k in ranks if k[0]>=3]
node_groups={}
for key in keys:node_groups.setdefault(original[key[0]][key[1]],[]).append(key)

manifest={'seed':280008,'budget_seconds':1800,'start_monotonic':start,
          'deadline_monotonic':deadline,'stimulus':str(ROOT/'stimulus.npy'),
          'parent':{'gate_cost':base.gatecost().total,'evm_db':-57.898557989441954,
                    'partial_product_count':base.partial_product_count},
          'original_columns':[len(v) for v in original],
          'original_to_parent_position':[[c,p,i] for (c,p),i in locations.items()],
          'parent_original_deletions':[list(k) for k in sorted(prior)],
          'observations':['input bus bits 0 through 4','retained existing G'],
          'subset_sizes':[len(small),len(medium)],'trials':[]}
def save(): (DIR/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

proposals=[]; known=set()
def add(seq):
    seq=tuple(sorted(set(seq)))
    if seq and len(seq)<=24 and seq not in known:
        proposals.append(seq);known.add(seq)
for k in keys[:20]:add([k])
for size in (2,3,4,6,8,12,16,20,24):
    for offset in (0,1,3,7,13):add(keys[offset:offset+size])
    for stride in (2,3,5):add(keys[::stride][:size])
    for col in (4,5,6,7,8,9,10):add([k for k in keys if k[0]<=col][:size])
for group in node_groups.values():
    if len(group)>1:add(group[:24])
for col in range(3,11):
    for size in (2,4,8):add([k for k in keys if k[0]==col][:size])
for _ in range(80):
    if time.monotonic()>=deadline:break
    n=rng.choice((2,3,4,6,8,12,16,20,24)); seq=[]
    for _ in range(n):
        # Seeded random-restart hill climbing: biased selection from best 48.
        pool=[k for k in keys[:48] if k not in seq]
        if not pool:break
        seq.append(pool[rng.randrange(min(20,len(pool)))])
    add(seq)

def proxy(seq):
    v=sum((values[original[c][p]]*(2**c) for c,p in seq),np.zeros(len(probe)))
    e=ref-np.floor((raw-v)/128+.5)
    return float(np.mean(e*e)+.000008*abs(v.mean())-.00008*len(seq))
proposals.sort(key=proxy)
# Beam-ranked candidates plus intentionally diverse large contiguous/sparse sets.
wide=[p for p in proposals if len(p)>=8]
# Evaluate ranked single and sparse pairs first, then wider progressively.
queue=proposals[:12] + [p for p in proposals if len(p)==2][:8]
queue += [p for p in proposals if 3<=len(p)<=6][:12]
queue += wide[::max(1,len(wide)//8)][:8]
queue += proposals
seen=set(); finalists=[]
def trial(seq,comp=(),phase='screen'):
    if time.monotonic()+8>=deadline or len(manifest['trials'])>=80:return None
    key=(seq,tuple(comp))
    if key in seen:return None
    seen.add(key)
    circuit=candidate(seq,comp)()._build_circuit()
    cost=circuit.gatecost().total
    evm=metric(circuit,small)
    rec={'index':len(manifest['trials']),'original_deletions':[list(k) for k in seq],
         'compensation':[[c,list(r)] for c,r in comp],'proxy':proxy(seq),
         'gate_cost':cost,'partial_product_count':circuit.partial_product_count,
         'screen_evm_db':evm,'phase':phase}
    if evm < -54.0 and cost < 1010 and time.monotonic()+10<deadline:
        rec['validation_evm_db']=metric(circuit,medium)
    manifest['trials'].append(rec)
    if rec.get('validation_evm_db',0)<-57.62 and (cost<992.8 or
       evm < -57.94 or circuit.partial_product_count<92):
        finalists.append(rec)
        print('SHORTLIST',rec['index'],len(seq),cost,evm,
              rec['validation_evm_db'],flush=True)
    if len(manifest['trials'])%5==0:save()
    return rec

for seq in queue:
    if time.monotonic()+10>=deadline or len(manifest['trials'])>=80:break
    rec=trial(seq)
    if rec is None:continue
    if len(manifest['trials'])%10==0:
        print('progress',len(manifest['trials']),round(time.monotonic()-start),flush=True)
    if rec['screen_evm_db']>-48 or rec['gate_cost']>=992.8:continue
    if len(seq)>8:continue
    # Greedy conditional mean / median action: nearest power-of-two correction
    # and coordinate-descent over nonconsecutive output bit columns.
    expected=sum(values[original[c][p]].mean()*2**c for c,p in seq)
    cols=sorted(set([4,5,6,7,max(4,min(10,int(math.log2(max(1,expected)))))]))
    for col in cols:
        if time.monotonic()+10>=deadline or len(manifest['trials'])>=80:break
        if 2**col>expected*3+32:continue
        trial(seq,((col,('one',)),),'coordinate-constant')
    for recipe in (('bit','a',0),('bit','d',0),('and','a',0,'b',0),('g',)):
        if time.monotonic()+10>=deadline or len(manifest['trials'])>=80:break
        trial(seq,((5,recipe),),'shared-predicate')

manifest['elapsed_seconds']=time.monotonic()-start
manifest['trial_count']=len(manifest['trials'])
manifest['shortlist_indices']=[r['index'] for r in finalists]
save()
print('FINISHED',manifest['trial_count'],round(manifest['elapsed_seconds']),
      'shortlist',len(finalists),flush=True)
