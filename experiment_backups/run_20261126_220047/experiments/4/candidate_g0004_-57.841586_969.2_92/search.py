"""Deterministic, deadline-limited search on slices of the fixed stimulus."""
import importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/4/candidate_g0004_0001'
sys.path.insert(0,'/home/guoliang/open_question_solver')
start=time.monotonic(); deadline=start+30*60
seed=420041; rng=random.Random(seed)

def load(path):
    s=importlib.util.spec_from_file_location('trial',path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.Candidate

class Inspect(load(EXP/'parent.py')):
    def _compress_columns(self):
        self.original=[col.copy() for col in self._columns]
        super()._compress_columns()
parent=Inspect()._build_circuit(); columns=parent.original
text=(EXP/'parent.py').read_text(); begin=text.index('    def _product_columns(self, a, b, c, d, zero, one):');end=text.index('\ndef build_circuit():',begin)
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r'); small=np.array(samples[::257][:4096]); medium=np.array(samples[::31][:32768]);

def values(inputs):
    v=[None]*len(parent.nodes);v[0]=np.zeros(len(inputs),dtype=np.int8);v[1]=np.ones(len(inputs),dtype=np.int8)
    for bus in range(4):
        for bit,node in enumerate(parent.input_ids[bus*9:bus*9+9]):v[node]=((inputs[:,bus]>>bit)&1).astype(np.int8)
    for i,n in enumerate(parent.nodes):
        if v[i] is not None:continue
        x=[v[j] for j in n.inputs]; k=n.kind
        v[i]= x[0]^1 if k=='NOT' else x[0]&x[1] if k=='AND' else x[0]|x[1] if k=='OR' else x[0]^x[1] if k=='XOR' else x[4]^((x[0]&x[1])|(x[2]&x[3]))
    return v
v=values(small); slots=[(c,p) for c in range(4,11) for p in range(len(columns[c]))]
weights={s:v[columns[s[0]][s[1]]].astype(np.int64)*(1<<s[0]) for s in slots}
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
base=np.asarray(parent.simulate_many(small.tolist()),dtype=np.int64)
def loss(raw, reference=ref):return float(np.mean((reference-np.floor(raw/128+.5))**2))
base_loss=loss(base)
freq={n:sum(col.count(n) for col in columns) for col in columns for n in col}
def residual(ss):return sum((weights[s] for s in ss),np.zeros(len(small),dtype=np.int64))
def proxy(ss):
    r=residual(ss);return loss(base-r)+.00003*np.std(r)+.0001*abs(np.mean(r))-.00012*sum(1/freq[columns[c][p]] for c,p in ss)+.002*np.mean((base//128)!=(base-r)//128)
ranked=sorted(slots,key=lambda s:(proxy((s,)),s))
sets=set();
for ordering in (ranked,sorted(slots),sorted(slots,key=lambda s:(s[0]%3,s[1])),sorted(slots,key=lambda s:(-freq[columns[s[0]][s[1]]],s))):
    for count in (1,2,3,4,5,6,8,10,12,16,20,24):sets.add(frozenset(ordering[:count]))
beam=[frozenset()]
for size in range(1,25):
    if time.monotonic()>=deadline:break
    successors={z|{s} for z in beam for s in ranked[:min(len(slots),18+size)] if s not in z}
    beam=sorted(successors,key=lambda s:(proxy(s),sorted(s)))[:5]
    for s in beam:
        sets.add(s)
        if len(s)>2:
            for x in s:sets.add(s-{x})
for _ in range(80):
    if time.monotonic()>=deadline:break
    s=frozenset(rng.sample(slots,rng.randint(2,24)))
    for step in range(5):
        if time.monotonic()>=deadline:break
        p=(s-{rng.choice(sorted(s))}) if rng.randrange(3)==0 else (s|{rng.choice(slots)})
        if 0<len(p)<=24 and proxy(p)<proxy(s):s=p
    sets.add(s)
ordered=sorted((s for s in sets if s),key=lambda s:(proxy(s),len(s),sorted(s)))
queue=[]
for limit in (1,2,3,4,6,8,12,16,20,24):
    for s in ordered:
        if max(1,limit-3)<=len(s)<=limit and s not in queue:queue.append(s)
queue=queue[:80]
obs=sorted({n for col in columns for n in col if n not in (0,1)},key=lambda n:(-freq[n],n))[:75]

def source(ds,comp):
    code='    def _product_columns(self, a, b, c, d, zero, one):\n        """Remove original slots and insert explicit weighted local compensation."""\n        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)\n'
    for c,p in sorted(ds,reverse=True):code+=f'        del columns[{c}][{p}]\n'
    for c,n,k in comp:code+=f'        columns[{c}].append('+ ('one' if k=='one' else f'self._not({n})' if k=='not' else str(n))+')\n'
    return text[:begin]+code+'        return columns\n\n'+text[end:]
manifest={'seed':seed,'budget_seconds':1800,'parent':{'gate_cost':969.2,'evm_db':-57.84158629896105,'slots':92,'screen_mse':base_loss},'original_columns':columns,'trials':[],'winner':None}
best=None
for ix,ss in enumerate(queue):
    if time.monotonic()>=deadline or ix>=80:break
    removed=residual(ss); raw=base-removed; comp=[]
    available=[n for n in obs if any(n in col for col in columns)]
    options=[(c,n,'node',v[n]) for c in range(5,12) for n in available]+[(c,1,'one',v[1]) for c in range(5,12)]+[(c,n,'not',v[n]^1) for c in range(5,11) for n in available[:15]]
    for _ in range(6):
        if time.monotonic()>=deadline:break
        score=loss(raw); choice=None
        for c,n,k,x in options:
            if time.monotonic()>=deadline:break
            if (c,n,k) in comp:continue
            q=loss(raw+(1<<c)*x.astype(np.int64))
            if q+.000012<score and (choice is None or (q,c,n)<choice[:3]):choice=(q,c,n,k,x)
        if choice is None:break
        q,c,n,k,x=choice; comp.append((c,n,k));raw=raw+(1<<c)*x.astype(np.int64)
    folder=EXP/'trials'/f'trial_{ix:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'candidate.py';path.write_text(source(ss,comp))
    circuit=load(path)()._build_circuit();cost=circuit.gatecost().total
    actual=loss(np.asarray(circuit.simulate_many(small.tolist()),dtype=np.int64))
    row={'deletions':sorted([list(s) for s in ss]),'compensation':comp,'proxy':proxy(ss),'predicted_mse':loss(raw),'screen_mse':actual,'gate_cost':cost,'partial_product_count':circuit.partial_product_count,'source':str(path.relative_to(ROOT))}
    manifest['trials'].append(row)
    if cost<969.2 and actual<base_loss*1.15 and time.monotonic()+90<deadline:
        r=np.asarray(circuit.simulate_many(medium.tolist()),dtype=np.int64)
        reference=(medium[:,0]*medium[:,1]+medium[:,2]*medium[:,3])/128
        row['validation_mse']=loss(r,reference)
        if row['validation_mse']<.098 and (best is None or (row['gate_cost'],row['validation_mse'],row['partial_product_count'])<(best['gate_cost'],best['validation_mse'],best['partial_product_count'])):best=row
    if (ix+1)%5==0:
        (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2));print('trial',ix+1,'elapsed',round(time.monotonic()-start,1),'best',best and best['gate_cost'],flush=True)
manifest['winner']=best;manifest['elapsed_seconds']=time.monotonic()-start
(EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2));print('RESULT',json.dumps({'elapsed':manifest['elapsed_seconds'],'trials':len(manifest['trials']),'best':best}),flush=True)
