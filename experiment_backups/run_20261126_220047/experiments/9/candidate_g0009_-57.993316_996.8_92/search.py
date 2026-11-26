"""Deterministic bounded partial-product search on the fixed evaluator workload.

Only pre-compression slots are changed. Source trials and measurements stay here.
The original monotonic deadline is persisted separately and never rewritten.
"""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
HERE = Path(__file__).resolve().parent
STATE = json.loads((HERE / 'deadline.json').read_text())
DEADLINE = STATE['deadline_monotonic']
SEED = STATE['seed']
RNG = np.random.default_rng(SEED)
SRC = (HERE / 'parent.py').read_text()
STIM = np.load(ROOT / 'stimulus.npy', allow_pickle=False)
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
POP = [r['objectives'] for r in ARCHIVE['records']]

def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

PARENT = load(HERE / 'parent.py')
class Probe(PARENT.Candidate):
    def _product_columns(self, a,b,c,d,zero,one):
        result = super()._product_columns(a,b,c,d,zero,one)
        self.original = [list(bucket) for bucket in result]
        return result

probe = Probe()._build_circuit()
SLOTS = [(col, pos, node) for col,bucket in enumerate(probe.original) for pos,node in enumerate(bucket) if 3 <= col <= 10]
NODE_TO_SLOTS = {}
for col,pos,node in SLOTS:
    NODE_TO_SLOTS.setdefault(node, []).append((col,pos))
# Evaluate semantic pre-compression bits via vectorized gate semantics (not a replacement stimulus).
def node_values(circuit, samples):
    n = len(samples)
    vals = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            vals[circuit.input_ids[bus*9+bit]] = ((samples[:,bus] >> bit)&1).astype(np.uint8)
    z = np.zeros(n,dtype=np.uint8)
    o = np.ones(n,dtype=np.uint8)
    for i,node in enumerate(circuit.nodes):
        if vals[i] is not None: continue
        k = node.kind
        q = [vals[j] for j in node.inputs]
        if k == 'ZERO': vals[i]=z
        elif k == 'ONE': vals[i]=o
        elif k == 'NOT': vals[i]=q[0]^1
        elif k == 'AND': vals[i]=q[0]&q[1]
        elif k == 'OR': vals[i]=q[0]|q[1]
        elif k == 'XOR': vals[i]=q[0]^q[1]
        elif k == 'MUX_XOR': vals[i]=q[4]^((q[0]&q[1])|(q[2]&q[3]))
        else: raise ValueError(k)
    raw = np.zeros(n,dtype=np.int64)
    for bit,idx in enumerate(circuit.output_ids): raw += vals[idx].astype(np.int64) << bit
    raw -= ((raw >> 18)&1) << 19
    return vals,raw

# The honest original parent slots include its original compensation and constants.
N = len(STIM)
SUB = np.arange(0,N,max(1,N//4096),dtype=np.int64)[:4096]
VALID = np.arange(0,N,max(1,N//32768),dtype=np.int64)[:32768]
values, parent_raw = node_values(probe,STIM[SUB])
reference = (STIM[SUB,0].astype(np.int64)*STIM[SUB,1] + STIM[SUB,2].astype(np.int64)*STIM[SUB,3])
ref_rounded = np.floor_divide(parent_raw+64,128)
parent_sq = np.mean((reference/128-ref_rounded)**2)
slot_vector = np.stack([values[n].astype(np.int64)*(1<<c) for c,p,n in SLOTS],axis=0)
# Seeded proxy: weighted residual, variance, rounding boundaries, original cone reuse.
index = {(c,p):i for i,(c,p,_) in enumerate(SLOTS)}
base_err = reference - parent_raw
lookup = {tuple((c,p)):n for c,p,n in SLOTS}
node_freq = {n:len(v) for n,v in NODE_TO_SLOTS.items()}

# Conservative cost estimate; actual gatecost is measured for every circuit screened.
def proxy(indices):
    if not indices: return (-1e9, ())
    delta = slot_vector[list(indices)].sum(axis=0)
    # Action candidates use compact, shared original observations or a constant.
    # All correction bits are emitted before compression as real slots.
    residual = base_err+delta
    actions = []
    for column in (5,6,7,8,9,10,11):
        weight = 1<<column
        for i in range(0,len(SLOTS)):
            c,p,n = SLOTS[i]
            if i in indices: continue
            obs = values[n].astype(np.int64)
            # At most one observation and one Boolean compensation per action.
            for neg in (False,True):
                v = (1-obs if neg else obs)*weight
                impact = np.mean((residual-v)**2) - np.mean(residual**2)
                if impact < -32: actions.append((impact,c,p,column,neg))
    actions.sort()
    selected = []
    corr = np.zeros(len(SUB),dtype=np.int64)
    for impact,c,p,column,neg in actions[:24]:
        if len(selected) >= 3: break
        v=(1-values[lookup[(c,p)]].astype(np.int64) if neg else values[lookup[(c,p)]].astype(np.int64))*(1<<column)
        before=np.mean((reference/128-np.floor_divide(parent_raw-slot_vector[list(indices)].sum(axis=0)+corr+64,128))**2)
        after=np.mean((reference/128-np.floor_divide(parent_raw-slot_vector[list(indices)].sum(axis=0)+corr+v+64,128))**2)
        if after < before - 0.00001:
            corr+=v;selected.append((c,p,column,neg))
    raw = parent_raw-delta+corr
    mse=np.mean((reference/128-np.floor_divide(raw+64,128))**2)
    benefit=sum(1.5/node_freq[SLOTS[i][2]] + 0.2 for i in indices) - 3*len(selected)
    return (benefit-900*(mse-parent_sq),tuple(selected))

def source_for(deletions, comps):
    lines = ['        # Original parent pre-compression (column, position) slot deletions.']
    for c,p in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{c}][{p}]')
    for c,p,out,neg in comps:
        # Capture observed original semantic signal BEFORE the deletion phase.
        pass
    capture = ['        # Retain pre-compression semantic observations for local compensation.']
    for j,(c,p,out,neg) in enumerate(comps):
        capture.append(f'        obs_{j} = columns[{c}][{p}]')
    for j,(c,p,out,neg) in enumerate(comps):
        lines.append(f'        columns[{out}].append({"self._not(obs_"+str(j)+")" if neg else "obs_"+str(j)})')
    needle = '        return columns\n\ndef build_circuit():'
    assert SRC.count(needle)==1
    return SRC.replace(needle,'\n'.join(capture+lines)+'\n        return columns\n\ndef build_circuit():')

def evaluate_trial(indices,comp,tag):
    if time.monotonic() >= DEADLINE-70: return None
    deletions=[SLOTS[i][:2] for i in indices]
    path=HERE/'trials'/tag
    path.mkdir(parents=True,exist_ok=True)
    source=path/'candidate.py';source.write_text(source_for(deletions,comp))
    try:
        circuit=load(source).build_circuit();circuit.validate()
        cost=circuit.gatecost().total
        raw=np.asarray(circuit.simulate_many(STIM[SUB].tolist()))
        mse=np.mean((reference/128-np.floor_divide(raw+64,128))**2)
        if mse > parent_sq*1.45: return {'tag':tag,'cost':cost,'mse_subset':float(mse),'deletions':deletions,'comp':comp,'status':'screen_rejected'}
        vraw=np.asarray(circuit.simulate_many(STIM[VALID].tolist()))
        vref=(STIM[VALID,0].astype(np.int64)*STIM[VALID,1]+STIM[VALID,2].astype(np.int64)*STIM[VALID,3])/128
        vmse=float(np.mean((vref-np.floor_divide(vraw+64,128))**2))
        return {'tag':tag,'cost':cost,'count':circuit.partial_product_count,'mse_subset':float(mse),'mse_validation':vmse,'deletions':deletions,'comp':comp,'status':'validated','source':str(source)}
    except Exception as ex:
        return {'tag':tag,'status':'error','error':repr(ex),'deletions':deletions,'comp':comp}

def main():
    manifest={'deadline':STATE,'parent':{'cost':996.8,'evm_db':-57.99331559074916,'count':92},'population':POP,'original_slots':[(c,p,n) for c,p,n in SLOTS],'trials':[]}
    # Diverse contiguous low-column groups, sparse weighted groups, repeated nodes,
    # bias ranked seeds, seeded greedy beam and stochastic hill-climbing.
    ranked=sorted(range(len(SLOTS)), key=lambda i:(abs(float(np.mean(slot_vector[i]))-72),SLOTS[i][0]))
    seeds=[]
    for col in range(3,11):
        group=[i for i,(c,p,n) in enumerate(SLOTS) if c==col]
        for k in (1,2,3,5): seeds.append(tuple(group[:k]))
    for k in (2,4,6,8,12,16,20,24):
        seeds.append(tuple(ranked[:k]))
        seeds.append(tuple(i for i in range(len(SLOTS)) if SLOTS[i][0] in (3,4,5,6,7,8,9,10))[:k])
        seeds.append(tuple(int(i) for i in RNG.choice(len(SLOTS),size=k,replace=False)))
    for group in NODE_TO_SLOTS.values():
        if len(group)>1: seeds.append(tuple(index[s] for s in group if s in index))
    visited=set(); candidates=[]
    for group in seeds:
        group=frozenset(group)
        if not group or len(group)>24 or group in visited: continue
        visited.add(group)
        score,comp=proxy(group);candidates.append((score,group,comp))
    candidates.sort(key=lambda t:-t[0])
    beam=candidates[:8]
    for round_no in range(6):
        if time.monotonic() >= DEADLINE-90: break
        nextbeam=[]
        for score,group,comp in beam:
            for i in RNG.permutation(len(SLOTS))[:20]:
                if time.monotonic() >= DEADLINE-90: break
                child=frozenset(group ^ {int(i)})
                if not child or len(child)>24 or child in visited:continue
                visited.add(child)
                s,co=proxy(child);nextbeam.append((s,child,co))
        candidates.extend(nextbeam);beam=sorted(nextbeam,key=lambda t:-t[0])[:8]
    # Backward deletion and seeded random restart hill climbing.
    for restart in range(12):
        if time.monotonic()>=DEADLINE-90:break
        group=frozenset(int(i) for i in RNG.choice(len(SLOTS),size=int(RNG.integers(3,25)),replace=False))
        for _ in range(8):
            if time.monotonic()>=DEADLINE-90:break
            neighbors=[]
            for i in RNG.permutation(len(SLOTS))[:10]:
                nxt=frozenset(group^{int(i)})
                if nxt and len(nxt)<=24:
                    score,comp=proxy(nxt);neighbors.append((score,nxt,comp))
            if not neighbors:break
            best=max(neighbors,key=lambda t:t[0]);candidates.append(best)
            if best[0]<=proxy(group)[0]:break
            group=best[1]
    seen=set();candidates.sort(key=lambda t:-t[0]);ordered=[]
    for score,group,comp in candidates:
        key=(group,comp)
        if key in seen:continue
        seen.add(key);ordered.append((score,group,comp))
    # Ensure progressive sizes and structural diversity rather than proxy monopoly.
    ordered=sorted(ordered[:250],key=lambda t:(len(t[1])//4,-t[0]))
    for score,group,comp in ordered:
        if len(manifest['trials'])>=80 or time.monotonic()>=DEADLINE-90:break
        tag=f'trial_{len(manifest["trials"]):03d}'
        result=evaluate_trial(group,comp,tag)
        if result is None:break
        result['proxy_score']=score;result['seed']=SEED
        manifest['trials'].append(result)
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(tag,'size',len(group),'comp',len(comp),'cost',result.get('cost'),'mse',result.get('mse_validation',result.get('mse_subset')),'remaining',round(DEADLINE-time.monotonic()),flush=True)
    print('completed trials',len(manifest['trials']),flush=True)

if __name__ == '__main__':main()
