"""Deterministic, deadline-limited partial-product deletion search; fixed stimulus only."""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/5/candidate_g0005_0001'
PARENT = EXP / 'parent.py'
SEED = 501001
rng = random.Random(SEED)
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
class Inspect(mod.Candidate):
    def _compress_columns(self):
        self.original_columns = tuple(tuple(bucket) for bucket in self._columns)
        super()._compress_columns()
parent = Inspect()._build_circuit()
cols = parent.original_columns
assert sum(map(len,cols)) == parent.partial_product_count == 93
samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
N = len(samples)
# Strided views preserve coverage over the entire fixed workload and its (b,d) blocks.
small = samples[::max(1,N//768)][:768]
large = samples[::max(1,N//4096)][:4096]

def packed_signals(circuit, data, ids):
    result = {i: np.zeros(len(data), dtype=np.int8) for i in ids}
    for j in range(0,len(data),64):
        chunk = data[j:j+64].tolist()
        values = _simulate_packed_values(circuit, chunk, input_width=9)
        for i in ids:
            result[i][j:j+len(chunk)] = np.fromiter(((values[i]>>b)&1 for b in range(len(chunk))),dtype=np.int8,count=len(chunk))
    return result
slots = [(col,p,node) for col in range(4,11) for p,node in enumerate(cols[col]) if node != parent._zero]
ids = set(node for _,_,node in slots) | set(parent.input_ids) | set(parent.output_ids)
signals = packed_signals(parent, small, ids)
base_raw = np.asarray(parent.simulate_many(small.tolist()),dtype=np.int64)
reference = (small[:,0].astype(np.int64)*small[:,1]+small[:,2].astype(np.int64)*small[:,3])
ref_real = reference/128.
base_err = ref_real-np.floor(base_raw/128.+.5)
# Independent first-order signed contributions; the true compressor is non-linear and verified separately.
slot_values = np.stack([signals[node].astype(np.int64)*(1<<col) for col,p,node in slots])
contrib = np.mean(slot_values,axis=1)
variance = np.var(slot_values,axis=1)
# Approximate isolated cone savings by fanout; actual reachable weighted gate cost is measured on each survivor.
fanout = np.zeros(len(parent.nodes),dtype=int)
for node in parent.nodes:
    for source in node.inputs: fanout[source]+=1
ranking = sorted(range(len(slots)),key=lambda i:(slots[i][0],-variance[i],fanout[slots[i][2]]))
original = PARENT.read_text()
assert original.count('        return cols\n') == 2
prefix, suffix = original.rsplit('        return cols\n',1)
manifest = {'start_monotonic':start,'deadline_monotonic':deadline,'seed':SEED,'budget_seconds':1800,'parent':{'gate_cost':976.2,'partial_product_count':93},'original_columns':[[int(x) for x in bucket] for bucket in cols],'slot_statistics':[{'column':col,'position':p,'node':node,'mean':float(contrib[i]),'variance':float(variance[i]),'fanout':int(fanout[node])} for i,(col,p,node) in enumerate(slots)],'trials':[]}
( EXP / 'search_manifest.json').write_text(json.dumps(manifest,indent=2))

# Parent-output rounded error directly drives the deterministic observation/action proxy.
# Compensation predicates are retained original semantic nodes, without assuming unobserved don't-cares.
obs_ids = list(dict.fromkeys([n for col in range(4,11) for n in cols[col]] + list(parent.input_ids)))
obs_ids = [n for n in obs_ids if n in signals and n != parent._zero and n != parent._one][:28]

def proxy(chosen, comps):
    idx = list(chosen)
    delta = slot_values[idx].sum(axis=0) if idx else np.zeros(len(small),dtype=np.int64)
    for col,node,mode,other in comps:
        bit = signals[node] if mode == 'node' else (signals[node] & signals[other] if mode == 'and' else signals[node] | signals[other])
        delta = delta - bit.astype(np.int64) * (1<<col)
    rounded = np.floor((base_raw-delta)/128.+.5)
    e = ref_real-rounded
    mse = float(np.mean(e*e))
    bias = float(np.mean(delta))
    crossing = float(np.mean(np.floor(base_raw/128.+.5)!=rounded))
    complexity = len(comps)*1.8 + sum(1 for _,_,mode,_ in comps if mode!='node')*1.8
    saving = len(idx)*2.5 + sum(1.0/(1+fanout[slots[i][2]]) for i in idx)
    return mse + 0.000006*abs(bias) + 0.000004*float(np.var(delta)) + 0.00001*crossing + .0003*complexity - 0.00002*saving

def compensation(chosen):
    # Coordinate descent on signed weighted rounded error, including nonconsecutive and repeated columns.
    bits=[]
    best = proxy(chosen,bits)
    for step in range(5):
        if time.monotonic() >= deadline: break
        winners=[]
        for col in range(4,11):
            for node in obs_ids:
                winners.append((proxy(chosen,bits+[(col,node,'node',0)]),(col,node,'node',0)))
        winners.sort(key=lambda x:x[0])
        for _, first in winners[:5]:
            for other in obs_ids[:40]:
                if other == first[1]: continue
                for mode in ('and','or'):
                    cand=(first[0],first[1],mode,other)
                    value=proxy(chosen,bits+[cand])
                    if value<best-1e-8: best=value; pick=cand
        if winners[0][0]<best-1e-8: best,pick=winners[0]
        if 'pick' not in locals(): break
        bits.append(pick)
        del pick
        if len(bits)>=8:break
    return bits,best

def source_for(chosen,comps):
    grouped={}
    for i in chosen:
        col,p,_=slots[i]
        grouped.setdefault(col,[]).append(p)
    # Reverse positional removal preserves original (column,position) identity.
    code='        # Explicit original-slot removal; reverse order is essential.\n'
    for col,positions in sorted(grouped.items()):
        for position in sorted(positions,reverse=True):
            code+=f'        del cols[{col}][{position}]\n'
    for col,node,mode,other in comps:
        if mode=='node': expression=str(node)
        elif mode=='and':expression=f'self._and({node}, {other})'
        else:expression=f'self._or({node}, {other})'
        code+=f'        cols[{col}].append({expression})  # retained semantic observation\n'
    return prefix+code+'        return cols\n'+suffix

def eval_subset(circuit,data):
    raw=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
    target=(data[:,0].astype(np.int64)*data[:,1]+data[:,2].astype(np.int64)*data[:,3])/128.
    err=target-np.floor(raw/128.+.5)
    return float(np.mean(err*err)),float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(target)))

# Seeded greedy expansion, backward elimination, beam and random restart over diverse patterns.
seeds=[]
for lo,hi in [(4,5),(4,6),(5,7),(6,9),(8,10),(4,10)]:
    seeds.append(tuple(i for i in ranking if lo<=slots[i][0]<=hi)[:24])
for node in dict.fromkeys(n for _,_,n in slots):
    same=tuple(i for i,s in enumerate(slots) if s[2]==node)
    if len(same)>1: seeds.append(same)
seeds += [tuple(ranking[:k]) for k in (2,4,8,12,16,20,24)]
seeds += [tuple(sorted(rng.sample(range(len(slots)),min(k,len(slots))))) for k in (3,6,10,16,24) for _ in range(3)]
seeds += [tuple(sorted(range(len(slots)),key=lambda i:abs(contrib[i]),reverse=True)[:k]) for k in (3,8,16,24)]
beam=[()]
for depth in range(1,25):
    if time.monotonic()>=deadline:break
    possibilities=[]
    for prior in beam:
        options = ranking[:min(len(slots),max(16,depth*4))]
        for i in options:
            if i not in prior:possibilities.append(tuple(sorted(prior+(i,))))
    beam=sorted(set(possibilities),key=lambda s:proxy(s,[]))[:5]
    if depth in (2,4,6,8,12,16,20,24):seeds.extend(beam[:3])
# seeded hill climb and backwards elimination, proxy-only; no complete trial launched here.
for seed in list(seeds[:20]):
    if time.monotonic()>=deadline:break
    current=tuple(sorted(set(seed)))
    for _ in range(8):
        if time.monotonic()>=deadline:break
        neigh=[]
        for i in rng.sample(range(len(slots)),min(24,len(slots))):
            trial=tuple(sorted(set(current) ^ {i}))
            if 0<len(trial)<=24:neigh.append(trial)
        if not neigh:break
        candidate=min(neigh,key=lambda s:proxy(s,[]))
        if proxy(candidate,[])<proxy(current,[]):current=candidate
        else:break
    seeds.append(current)

unique=sorted(set(tuple(sorted(set(s))) for s in seeds if s and len(s)<=24),key=lambda s:(len(s),proxy(s,[])))
# Progressive width, guarding a broad 80-configuration maximum and deadline.
shortlist=[]
for chosen in unique:
    if len(manifest['trials'])>=80 or time.monotonic()+20>=deadline:break
    if not chosen:continue
    comps,predicted=compensation(chosen)
    if time.monotonic()+20>=deadline:break
    trial_id=len(manifest['trials'])
    trial=EXP/'trials'/f'{trial_id:03d}'
    trial.mkdir(parents=True,exist_ok=True)
    path=trial/'candidate.py'
    path.write_text(source_for(chosen,comps))
    try:
        trialspec=importlib.util.spec_from_file_location(f'trial_{trial_id}',path)
        module=importlib.util.module_from_spec(trialspec)
        sys.modules[trialspec.name]=module
        trialspec.loader.exec_module(module)
        circuit=module.build_circuit()
        circuit.validate()
        cost=circuit.gatecost().total
        small_mse,small_evm=eval_subset(circuit,small)
        large_mse=large_evm=None
        if small_evm< -56.4 and cost < 1020 and time.monotonic()+25<deadline:
            large_mse,large_evm=eval_subset(circuit,large)
        eligible=(large_evm is not None and large_evm < -57.1 and cost < 976.2 and circuit.partial_product_count <93)
        record={'id':trial_id,'deletions':[[slots[i][0],slots[i][1]] for i in chosen],'compensation':[{'column':col,'observation':node,'mode':mode,'other':other} for col,node,mode,other in comps],'proxy_score':predicted,'cost':cost,'slots':circuit.partial_product_count,'small_evm':small_evm,'large_evm':large_evm,'small_mse':small_mse,'large_mse':large_mse,'eligible_subset':eligible,'source':str(path)}
        if eligible:shortlist.append(record)
    except Exception as exc:
        record={'id':trial_id,'exception':repr(exc),'deletions':[[slots[i][0],slots[i][1]] for i in chosen]}
    (trial/'result.json').write_text(json.dumps(record,indent=2))
    manifest['trials'].append(record)
    (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps({k:record.get(k) for k in ('id','cost','slots','small_evm','large_evm','exception')}),flush=True)
# Only full eval on strongest validated shortlist; explicit subprocess calls are synchronous.
manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['search_stopped_reason']='deadline' if time.monotonic()>=deadline else 'trial_cap_or_candidates_exhausted'
manifest['shortlist']=[r['id'] for r in shortlist]
(EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('SEARCH_FINISHED',json.dumps({'trials':len(manifest['trials']),'elapsed':manifest['search_elapsed_seconds'],'shortlist':manifest['shortlist']}),flush=True)
