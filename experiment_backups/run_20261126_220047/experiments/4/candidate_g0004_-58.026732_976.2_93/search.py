"""Deterministic, deadline-bounded wide partial-product search on the fixed workload.

This script is an experiment only; exported candidates contain only static gate construction.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import importlib.util
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/4/candidate_g0004_0005'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit
import gate_cost
import eval as evaluator
PARENT = HERE / 'parent.py'
SOURCE = PARENT.read_text()
STIMULUS = ROOT / 'stimulus.npy'
samples = np.load(STIMULUS, mmap_mode='r')
rng = random.Random(20251126)
short_idx = np.linspace(0, len(samples)-1, 4096, dtype=np.int64)
long_idx = np.linspace(0, len(samples)-1, 32768, dtype=np.int64)
short = np.asarray(samples[short_idx], dtype=np.int64)
long = np.asarray(samples[long_idx], dtype=np.int64)
mod = gate_cost.load_module(PARENT)
class Inspect(mod.Candidate):
    def _compress_columns(self):
        self.original_columns = [tuple(col) for col in self._columns]
        super()._compress_columns()
parent = Inspect()._build_circuit()
columns = parent.original_columns
assert sum(map(len, columns)) == 94
parent_cost = parent.gatecost().total
parent_evm = -58.026732013627964
archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
records = archive if isinstance(archive, list) else next((v for v in archive.values() if isinstance(v, list)), [])
triples = []
for record in records:
    v = record.get('objectives', record.get('objective', []))
    if isinstance(v, (list, tuple)) and len(v) == 3:
        triples.append(tuple(map(float, v)))
if not triples:
    triples = [(980.2,-58.026732013627964,94),(1067.2,-58.34955620145295,101),
               (1010.6,-58.18330682718984,93),(965.2,-57.65277192275167,91),
               (958.2,-57.77611271366918,93),(973.2,-57.852453944355204,92),
               (970.2,-57.71198998619433,91),(953.2,-57.65402447296011,92),
               (960.2,-57.61668813404249,90),(996.8,-57.99331559074916,92),
               (960.2,-57.84158629896105,92),(986.2,-57.90019115841574,92),
               (1057,-58.291617784559755,100),(1049,-58.22801352282732,99)]

def signals(circuit, inputs):
    """Vectorize tap2 truth tables, retaining actual node semantics."""
    n = len(inputs)
    out = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[9*bus:9*bus+9]):
            out[node] = ((inputs[:,bus] >> bit) & 1).astype(np.uint8)
    z = np.zeros(n, np.uint8)
    o = np.ones(n, np.uint8)
    for i,node in enumerate(circuit.nodes):
        if out[i] is not None: continue
        k = node.kind
        if k == 'ZERO': out[i] = z
        elif k == 'ONE': out[i] = o
        elif k == 'NOT': out[i] = 1-out[node.inputs[0]]
        elif k == 'AND': out[i] = out[node.inputs[0]] & out[node.inputs[1]]
        elif k == 'OR': out[i] = out[node.inputs[0]] | out[node.inputs[1]]
        elif k == 'XOR': out[i] = out[node.inputs[0]] ^ out[node.inputs[1]]
        elif k == 'MUX_XOR':
            a,b,c,d,e = (out[j] for j in node.inputs)
            out[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(k)
    return out

sv = signals(parent, short)
parent_raw = np.zeros(len(short), np.int64)
for col,n in enumerate(parent.output_ids): parent_raw += sv[n].astype(np.int64) << col
parent_raw = ((parent_raw + 2**18) % 2**19) - 2**18
ref = (short[:,0]*short[:,1] + short[:,2]*short[:,3]).astype(np.float64) /128
base_quant = np.floor(parent_raw /128 + .5)
ref_norm = np.linalg.norm(ref)
base_score = float(np.mean((base_quant-ref)**2))
slots = [(col,pos) for col in range(4,11) for pos in range(len(columns[col]))]
weights = np.stack([sv[columns[c][p]].astype(np.int32)*(1<<c) for c,p in slots])
slot_index = {s:i for i,s in enumerate(slots)}
# Local cheap observations: retained partial-product nodes and primary-input bits.
observations = [(f'input_{bus}_{bit}', int(parent.input_ids[9*bus+bit])) for bus in range(4) for bit in range(9)]
observations += [(f'column_{col}_{pos}', int(n)) for col in range(4,11) for pos,n in enumerate(columns[col])
                 if n not in (parent._zero,parent._one)]
unique = {}
for label,n in observations: unique.setdefault(n,label)
observation_nodes = list(unique)
obs = np.stack([sv[n] for n in observation_nodes])
# Limit predicates to high-frequency inexpensive semantic signals; columns are already built.
chosen_nodes = sorted(observation_nodes, key=lambda n: (parent.nodes[n].kind not in ('IN_A','IN_B','IN_C','IN_D'), n))[:70]
features = [(str(unique[n]),n,sv[n].astype(np.int32),0) for n in chosen_nodes]
features.append(('one',parent._one,np.ones(len(short),np.int32),0))
# Shared two-input predicates are generated using inherited local primitives in the finalist.
for i in range(min(22,len(chosen_nodes))):
    for j in range(i+1,min(22,len(chosen_nodes))):
        if j-i > 6: continue
        x,y = chosen_nodes[i],chosen_nodes[j]
        features.append((f'and_{x}_{y}',(x,y,'AND'),(sv[x]&sv[y]).astype(np.int32),1))
        if j-i <= 2:
            features.append((f'or_{x}_{y}',(x,y,'OR'),(sv[x]|sv[y]).astype(np.int32),1))
            features.append((f'xor_{x}_{y}',(x,y,'XOR'),(sv[x]^sv[y]).astype(np.int32),3))

def proxy(ds, corrections=()):
    delta = -np.sum(weights[[slot_index[s] for s in ds]], axis=0) if ds else np.zeros(len(short),np.int32)
    for col,fi in corrections: delta = delta + (1<<col)*features[fi][2]
    pred = np.floor((parent_raw + delta)/128 + .5)
    mse = float(np.mean((pred-ref)**2))
    bias = float(np.mean(delta))
    variance = float(np.var(delta))
    crossings = float(np.mean(pred != base_quant))
    # Coverage and achievable cost savings matter; proxy does not certify actual circuit.
    return mse, mse/base_score + .0002*len(corrections) - .00010*len(ds), bias,variance,crossings

def compensate(ds):
    # Coordinate-greedy nearest weighted actions, with nonconsecutive and repeated columns.
    current = []
    best = proxy(ds)[1]
    for step in range(5):
        if time.monotonic() >= deadline: break
        options = []
        for col in range(4,11):
            for fi in range(len(features)):
                v = proxy(ds,current+[(col,fi)])[1]
                if v < best - 0.000025: options.append((v,col,fi))
        if not options: break
        value,col,fi = min(options)
        current.append((col,fi)); best = value
    return current

# Progressive diverse starts: contiguous, sparse, shared-node repetitions, bias-ranked and restarts.
ranked = sorted(range(len(slots)), key=lambda k: (proxy([slots[k]])[1],slots[k]))
seeds = [tuple(slots[i] for i in ranked[:n]) for n in (1,2,3,4,6,8,12,16,20,24)]
for col in range(4,11):
    same = [s for s in slots if s[0] == col]
    for size in (2,4,8): seeds.append(tuple(same[:size]))
for lo in range(4,10):
    seeds.append(tuple(s for s in slots if lo <= s[0] <= min(10,lo+2))[:24])
repeated = {}
for col,pos in slots: repeated.setdefault(columns[col][pos],[]).append((col,pos))
seeds.extend(tuple(v[:24]) for v in repeated.values() if len(v)>1)
for _ in range(24):
    size = rng.choice((2,3,4,6,8,12,16,20,24))
    seeds.append(tuple(rng.sample(slots,min(size,len(slots)))))
# Deterministic seeded greedy expansion and backwards deletion, with a beam of proxy-ranked states.
beam = [(proxy(ds)[1],tuple(sorted(set(ds)))) for ds in seeds if ds]
beam.sort()
beam = beam[:24]
for width in (2,3,4,6,8,12,16,20,24):
    if time.monotonic() >= deadline: break
    nxt = list(beam)
    for _,ds in beam[:12]:
        if time.monotonic() >= deadline: break
        if len(ds)<24:
            for k in ranked[:32]:
                if slots[k] not in ds:
                    d2=tuple(sorted(ds+(slots[k],)))
                    nxt.append((proxy(d2)[1],d2))
        if len(ds)>1:
            for drop in ds[:min(len(ds),16)]:
                d2=tuple(s for s in ds if s!=drop)
                nxt.append((proxy(d2)[1],d2))
    beam = sorted(set(nxt))[:28]
# Random-restart coordinate hill climbing on the proxy, explicitly bounded by deadline.
for _ in range(12):
    if time.monotonic() >= deadline: break
    current = set(rng.choice(seeds))
    for turn in range(20):
        if time.monotonic() >= deadline: break
        choices = []
        for k in rng.sample(range(len(slots)), min(20,len(slots))):
            other=set(current); other.symmetric_difference_update((slots[k],))
            if 1<=len(other)<=24: choices.append((proxy(other)[1],tuple(sorted(other))))
        if not choices: break
        score,ds = min(choices)
        if score >= proxy(current)[1]: break
        current = set(ds)
    beam.append((proxy(current)[1],tuple(sorted(current))))
# Preserve deliberate wide and sparse patterns even if the proxy prefers tiny deletions.
queue = []
for _,ds in sorted(set(beam))[:35] + sorted(set(beam),key=lambda x: (-len(x[1]),x[0]))[:12]:
    if ds and ds not in queue: queue.append(ds)
for ds in seeds:
    ds=tuple(sorted(set(ds)))
    if ds and ds not in queue: queue.append(ds)
queue = queue[:80]

# Source insertion preserves parent's exact compressor and output assembly.
def source_for(ds, comp):
    lines = ['        # Delete original pre-compression (column, position) slots in reverse order.']
    for col,pos in sorted(ds,reverse=True): lines.append(f'        del cols[{col}][{pos}]')
    for col,fi in comp:
        label,n,_,cost = features[fi]
        if isinstance(n,tuple):
            a,b,kind=n
            lines.append(f'        cols[{col}].append(self._{kind.lower()}({a}, {b}))  # {label}')
        else: lines.append(f'        cols[{col}].append({n})  # {label}')
    anchor='        cols[4][1] = self._or(selected, two)\n        return cols'
    return SOURCE.replace(anchor,'        cols[4][1] = self._or(selected, two)\n'+'\n'.join(lines)+'\n        return cols')

manifest={'seed':20251126,'start_monotonic':start,'deadline_monotonic':deadline,
          'parent':{'gate_cost':parent_cost,'evm_db':parent_evm,'partial_product_count':94},
          'columns':{str(c):[{'position':p,'node':n,'kind':parent.nodes[n].kind} for p,n in enumerate(columns[c])] for c in range(4,11)},
          'archive_triples':triples,'fixed_stimulus':str(STIMULUS),'trials':[], 'selected':None}
trial_root=HERE/'trials';trial_root.mkdir(exist_ok=True)

def evm(circuit, batch):
    raw=np.array(circuit.simulate_many(batch.tolist()),np.float64)
    ref=(batch[:,0]*batch[:,1]+batch[:,2]*batch[:,3]).astype(np.float64)/128
    return float(20*np.log10(np.linalg.norm(ref-np.floor(raw/128+.5))/np.linalg.norm(ref)))

best = None
for trial,ds in enumerate(queue):
    if trial >= 80 or time.monotonic() >= deadline: break
    # Never start an expected-long command when insufficient time remains.
    if deadline-time.monotonic()<20: break
    comp = compensate(ds)
    if deadline-time.monotonic()<20: break
    path=trial_root/f'trial_{trial:03d}.py'
    path.write_text(source_for(ds,comp))
    module=gate_cost.load_module(path)
    candidate=module.build_circuit()
    candidate.validate()
    cost=float(candidate.gatecost().total)
    slots_count=int(candidate.partial_product_count)
    small=evm(candidate,short)
    record={'id':trial,'deletions':[list(x) for x in ds],
            'compensation':[{'column':c,'observation':features[fi][0], 'node_or_predicate':str(features[fi][1])} for c,fi in comp],
            'proxy':{'mse':proxy(ds,comp)[0],'rank':proxy(ds,comp)[1], 'bias_raw':proxy(ds,comp)[2],
                     'variance_raw':proxy(ds,comp)[3],'rounding_crossing_rate':proxy(ds,comp)[4]},
            'gate_cost':cost,'partial_product_count':slots_count,'screen_evm_db':small,'source':str(path)}
    # Validation subset is separate from screening; no subset establishes full EVM.
    if small < -57.48 and cost < 995 and deadline-time.monotonic()>15:
        record['validation_evm_db']=evm(candidate,long)
    if (record.get('validation_evm_db',0)<-57.61 and slots_count<94 and cost<parent_cost):
        score=(cost,record['validation_evm_db'],slots_count)
        if best is None or (score[0]<best[0] and score[1]<-57.7) or (score[2]<best[2] and score[0]<=best[0]+3):
            best=(cost,record['validation_evm_db'],slots_count,trial)
    manifest['trials'].append(record)
    if trial%5==0:
        (HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
        print(json.dumps({'trial':trial,'best':best,'screen':small,'cost':cost,'pp':slots_count,'elapsed':round(time.monotonic()-start,1)}),flush=True)
manifest['search_end_monotonic']=time.monotonic()
manifest['search_seconds']=manifest['search_end_monotonic']-start
manifest['trial_count']=len(manifest['trials'])
manifest['shortlist_trial']=best[-1] if best else None
(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('SHORTLIST',best,'TRIALS',len(manifest['trials']),'SECONDS',manifest['search_seconds'],flush=True)
