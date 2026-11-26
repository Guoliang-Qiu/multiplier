"""Deterministic wide partial-product mutation search; uses only fixed stimulus.npy."""
import json, math, os, random, time, importlib.util
from pathlib import Path
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STIM = ROOT / 'stimulus.npy'
SEED = 271828
rng = random.Random(SEED)
from eval import load_module, _tap2_metrics
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
Parent = load_module(HERE / 'parent.py').Candidate
samples = np.load(STIM, mmap_mode='r')
# Disjoint deterministic screens drawn without replacing the configured workload.
indices = np.random.default_rng(SEED).permutation(len(samples))[:32768]
small = samples[indices[:3072]].tolist()
large = samples[indices[:16384]].tolist()

class Capture(Parent):
    def _product_columns(self,a,b,c,d,z,o):
        cols = super()._product_columns(a,b,c,d,z,o)
        self.original = [row[:] for row in cols]
        return cols

base = Capture()._build_circuit()
slots = [(col,pos,node) for col,row in enumerate(base.original[:11]) for pos,node in enumerate(row) if col >= 4 and node not in (base._zero,base._one)]
assert len(slots)>35
# Evaluate parent original semantic nodes, including shared observations, on fixed stimulus.
def node_values(circuit, ids, data):
    out={n:np.empty(len(data),dtype=np.uint8) for n in ids}
    for j in range(0,len(data),64):
        chunk=data[j:j+64]
        vals=_simulate_packed_values(circuit,chunk,input_width=9)
        for n in ids:
            out[n][j:j+len(chunk)]=np.fromiter(((vals[n]>>k)&1 for k in range(len(chunk))),dtype=np.uint8,count=len(chunk))
    return out

original_nodes={n for _,_,n in slots}
values=node_values(base,original_nodes,large)
contrib={ (c,p):values[n].astype(np.int32)*(1<<c) for c,p,n in slots }
keys=[(c,p) for c,p,n in slots]
node_by_key={(c,p):n for c,p,n in slots}
reference=np.asarray(large,dtype=np.int64)
ref=(reference[:,0]*reference[:,1]+reference[:,2]*reference[:,3]).astype(np.float64)/128
parent_raw=np.asarray(base.simulate_many(large),dtype=np.int64)
parent_err=ref-np.floor(parent_raw/128+0.5)
print('START',json.dumps({'start_monotonic':start,'deadline_monotonic':deadline,'parent_cost':base.gatecost().total,'parent_slots':base.partial_product_count,'original_columns':[[int(x) for x in row] for row in base.original[:11]],'slot_count':len(slots),'seed':SEED,'stimulus':str(STIM)}),flush=True)
manifest={'seed':SEED,'budget_seconds':1800,'start_monotonic':start,'deadline_monotonic':deadline,'stimulus':str(STIM),'parent':{'cost':base.gatecost().total,'slots':base.partial_product_count,'evm_db':-57.90019115841574},'original_columns':[[int(x) for x in row] for row in base.original[:11]],'trials':[]}

# Local observation actions: reuse an existing semantic slot, optionally conjunction,
# disjunction, or exclusive-or of two retained nodes. No absent sample is a don't-care.
obs=[(c,p,n) for c,p,n in slots if c<=10]
obs.sort(key=lambda t:(t[0],t[1]))

def compensate(deleted):
    absent=set(deleted)
    residual=np.zeros(len(large),np.int32)
    for key in deleted: residual+=contrib[key]
    actions=[]
    candidates=[(c,p,n) for c,p,n in obs if (c,p) not in absent]
    # Rank single observations by squared weighted residual, including quantization.
    for c,p,n in candidates:
        bits=values[n].astype(np.int32)
        for dest in range(max(4,c-2),min(11,c+3)):
            val=bits*(1<<dest)
            score=np.mean((residual-val)**2)+180*(dest>=8)
            actions.append((score,('node',n,None,dest),val))
    actions.sort(key=lambda x:x[0]); shortlist=actions[:20]
    # Pairwise predicate beam from independently useful single observations.
    top=list(dict.fromkeys(a[1][1] for a in actions[:16]))[:9]
    for i,n in enumerate(top):
        for m in top[i+1:]:
            for op in ('and','or','xor'):
                v={'and':values[n]&values[m], 'or':values[n]|values[m], 'xor':values[n]^values[m]}[op].astype(np.int32)
                for dest in range(5,11):
                    val=v*(1<<dest)
                    score=np.mean((residual-val)**2)+35
                    shortlist.append((score,(op,n,m,dest),val))
    shortlist.sort(key=lambda x:x[0]); shortlist=shortlist[:48]
    # Greedy action addition and backward deletion; round-boundary weighted residual.
    selected=[]; remain=residual.copy()
    for iteration in range(min(8,max(1,len(deleted)//3))):
        if time.monotonic()>=deadline:break
        baseline=np.mean((ref-np.floor((parent_raw-residual+sum((v for _,v in selected),np.zeros_like(residual)))/128+0.5))**2)
        best=None
        for _,action,val in shortlist:
            if action in (a for a,_ in selected):continue
            change=np.mean((ref-np.floor((parent_raw-remain+val)/128+0.5))**2)
            if best is None or change<best[0]:best=(change,action,val)
        if best is None or best[0]>=baseline-0.000005: break
        selected.append((best[1],best[2])); remain-=best[2]
    for action,val in selected[:]:
        other=[(a,v) for a,v in selected if a!=action]
        err=np.mean((ref-np.floor((parent_raw-residual+sum((v for _,v in other),np.zeros_like(residual)))/128+0.5))**2)
        full=np.mean((ref-np.floor((parent_raw-remain)/128+0.5))**2)
        if err<=full+0.000002:selected=other;remain+=val
    return [a for a,v in selected],float(np.mean((ref-np.floor((parent_raw-remain)/128+0.5))**2))

def make_candidate(deleted,actions):
    dels={}
    for c,p in deleted:dels.setdefault(c,[]).append(p)
    class Trial(Parent):
        def _product_columns(self,a,b,c,d,z,o):
            columns=super()._product_columns(a,b,c,d,z,o)
            original={n: n for row in columns for n in row}
            for col,positions in dels.items():
                for position in sorted(positions,reverse=True):del columns[col][position]
            for op,n,m,col in actions:
                x=original[n]
                if op=='and':x=self._and(x,original[m])
                elif op=='or':x=self._or(x,original[m])
                elif op=='xor':x=self._xor(x,original[m])
                columns[col].append(x)
            return columns
    return Trial()._build_circuit()

def evaluate_subset(circuit,data):
    raw=np.asarray(circuit.simulate_many(data),dtype=np.int64)
    a=np.asarray(data,dtype=np.int64)
    out=(a[:,0]*a[:,1]+a[:,2]*a[:,3])/128
    err=out-np.floor(raw/128+0.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(out)))

# Proxy combines signed bias, variance, boundary crossings, cone savings and slots.
single=[]
for key in keys:
    v=contrib[key]
    e=ref-np.floor((parent_raw-v)/128+0.5)
    proxy=float(np.mean(e*e)-0.0006*(1<<key[0]) - .0008)
    single.append((proxy,key))
single.sort()
rank=[k for _,k in single]
sets=[]
def add(seq):
    seq=tuple(sorted(set(seq)))
    if seq and len(seq)<=24 and seq not in sets: sets.append(seq)
# Seeded greedy expansion, contiguous groups, sparse weighted groups and diverse restarts.
for n in (3,4,5,6,8,10,12,16,20,24):
    add(rank[:n]);add(sorted(keys,key=lambda k:(k[0],k[1]))[:n])
    for offset in (0,2,4,6):add([k for k in keys if offset+4<=k[0]<offset+7][:n])
for col in range(4,11):
    add([k for k in keys if k[0]==col]);add([k for k in keys if col<=k[0]<col+2][:20])
for node in set(node_by_key.values()):
    same=[k for k in keys if node_by_key[k]==node]
    if len(same)>1:add(same)
for r in range(90):
    if time.monotonic()>=deadline:break
    n=rng.choice((4,6,8,10,12,16,20,24))
    pool=rank[:rng.choice((20,32,len(rank)))]
    add(rng.sample(pool,min(n,len(pool))))
# Beam of progressively larger sets, with randomized local backward deletion.
def set_proxy(seq):
    v=sum((contrib[k] for k in seq),np.zeros(len(large),dtype=np.int32))
    pred=ref-np.floor((parent_raw-v)/128+0.5)
    return float(np.mean(pred*pred)+.00001*np.var(v)-.0015*len(seq))
sets.sort(key=lambda s:(len(s)//4,set_proxy(s)))
for s in list(sets[:28]):
    if time.monotonic()>=deadline:break
    for _ in range(2):
        if len(s)>4:
            trial=tuple(k for k in s if k!=rng.choice(s));add(trial)
        trial=tuple(sorted(set(s)|{rng.choice(rank[:40])}));add(trial)
sets.sort(key=lambda s:(len(s)//5,set_proxy(s)))
# Up to 80 measured configurations; no command or asynchronous work launched.
seen=set();best=None
for deleted in sets:
    if time.monotonic()>=deadline-70 or len(manifest['trials'])>=80:break
    if deleted in seen:continue
    seen.add(deleted)
    actions,proxy=compensate(deleted)
    if time.monotonic()>=deadline-60:break
    circuit=make_candidate(deleted,actions)
    cost=circuit.gatecost().total
    count=circuit.partial_product_count
    screening=evaluate_subset(circuit,small)
    entry={'deletion_slots':[list(k) for k in deleted],'observation_actions':[list(a) for a in actions], 'proxy_mse':proxy,'screen_evm':screening,'gate_cost':cost,'partial_product_count':count}
    if screening< -57.45 and cost<986.2 and count<93 and time.monotonic()<deadline-15:
        entry['validation_evm']=evaluate_subset(circuit,large)
        if entry['validation_evm'] < -57.56:
            # Complete configured workload, NOT proxy, establishes eligible finalists.
            if time.monotonic()<deadline-55:
                full=evaluate_subset(circuit,samples)
                entry['full_evm']=full
                if full < -57.6 and (best is None or (cost < best['gate_cost'] and count<=best['partial_product_count']) or (cost<=best['gate_cost'] and count<best['partial_product_count'])):
                    best=entry
    manifest['trials'].append(entry)
    if len(manifest['trials'])%5==0:
        (HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
        print('PROGRESS',len(manifest['trials']),entry,'BEST',best,flush=True)
manifest['elapsed_seconds']=time.monotonic()-start
manifest['best']=best
(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('FINISHED',json.dumps({'trials':len(manifest['trials']),'elapsed':manifest['elapsed_seconds'],'best':best}),flush=True)
