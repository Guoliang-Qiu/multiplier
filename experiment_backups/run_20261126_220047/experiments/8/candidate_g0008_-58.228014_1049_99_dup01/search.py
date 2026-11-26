"""Deterministic wide partial-product mutation search on the fixed stimulus.

Only the already persisted monotonic clock controls search. Screening predictions
rank designs, never certify them; final verification uses workspace CLI tools.
"""
from __future__ import annotations
import importlib.util
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2]
clock = json.loads((ROOT / 'search_clock.json').read_text())
start, deadline = clock['start'], clock['deadline']
rng = random.Random(clock['seed'])
PARENT = (ROOT / 'parent.py').read_text()
SPEC = importlib.util.spec_from_file_location('wide_parent', ROOT / 'parent.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)
Parent = module.Candidate
samples = np.load(WORK / 'stimulus.npy', mmap_mode='r')
archive = json.loads((WORK / 'generations/pareto_archive/archive.json').read_text())['records']
archive_objectives = [r['objectives'] for r in archive]

class Capture(Parent):
    def _product_columns(self, a, b, c, d, zero, one):
        self.original = self._product_columns_parent(a, b, c, d, zero, one)
        return [x.copy() for x in self.original]

captured = Capture()
captured._build_circuit()
original = captured.original
slots = [(col, pos, node) for col in range(0, 11) for pos, node in enumerate(original[col]) if col >= 3 and node not in (captured._zero, captured._one)]
# The exact original (column, position) refers to the parent's pre-compression columns.
count = Counter(node for col, pos, node in slots)
watch = np.asarray(samples[::max(1, len(samples)//4096)][:4096], dtype=np.int64)
valid = np.asarray(samples[::max(1, len(samples)//16384)][:16384], dtype=np.int64)
ref = (watch[:,0]*watch[:,1]+watch[:,2]*watch[:,3]).astype(float)/128

# Evaluate the construction prefix as a vectorized Boolean DAG. These are only
# search features; every accepted measurement comes from the actual full circuit.
n = len(watch)
vals = [None] * len(captured.nodes)
for i, node in enumerate(captured.nodes):
    kind = node.kind
    if kind in ('IN_A','IN_B','IN_C','IN_D'):
        bus = 'ABCD'.index(kind[-1]); bit = captured.input_ids.index(i) % 9
        vals[i] = ((watch[:,bus] >> bit)&1).astype(np.uint8)
    elif kind == 'ZERO': vals[i] = np.zeros(n, dtype=np.uint8)
    elif kind == 'ONE': vals[i] = np.ones(n, dtype=np.uint8)
    else:
        x = [vals[j] for j in node.inputs]
        if kind == 'AND': vals[i] = x[0] & x[1]
        elif kind == 'OR': vals[i] = x[0] | x[1]
        elif kind == 'XOR': vals[i] = x[0] ^ x[1]
        elif kind == 'NOT': vals[i] = 1 ^ x[0]
        elif kind == 'MUX_XOR': vals[i] = x[4] ^ ((x[0]&x[1]) | (x[2]&x[3]))
        else: raise ValueError(kind)
base_raw = np.asarray(captured.simulate_many(watch.tolist()), dtype=np.int64)
base_e = ref - np.floor(base_raw / 128 + .5)
weights = { (c,p): vals[node].astype(np.int64)*(1<<c) for c,p,node in slots }
slot_lookup = {(c,p):node for c,p,node in slots}
slotids = list(slot_lookup)
# The subset proxy models weighted deletion exactly before compression, but not
# the parent's intentionally inexact compressor or output rounding.
def prediction(deletions, compensation=()):
    delta = sum((weights[k] for k in deletions), np.zeros(n,dtype=np.int64))
    for col, node in compensation:
        delta -= vals[node].astype(np.int64)*(1<<col)
    raw = base_raw - delta
    e = ref - np.floor(raw / 128 + .5)
    crossing = np.count_nonzero(np.floor(raw/128+.5) != np.floor(base_raw/128+.5))
    return float(np.mean(e*e)), float(np.mean(delta)), float(np.var(delta)), int(crossing)

retained_nodes = sorted({node for _,_,node in slots if node < len(vals)})
# Observation choices are existing prefix signals: the same node can feed
# multiple columns and multiple weighted compensation slots.
def choose_compensation(deletions):
    deleted = set(deletions)
    available = sorted({node for c,p,node in slots if (c,p) not in deleted})
    current = []
    best = prediction(deletions)[0]
    # A bounded coordinate-descent/greedy decision-stump search: compare
    # single-bit actions and repeated/nonconsecutive weighted placements.
    target = sum((weights[k] for k in deletions), np.zeros(n,dtype=np.int64))
    cols = sorted(set([c for c,p in deletions] + [6,7,8,9,10]))
    for _ in range(min(8, max(1,len(deletions)//3))):
        if time.monotonic() >= deadline: break
        choices = []
        for col in cols:
            if col > 10: continue
            # Conditional-mean correlation screens the observation fanin.
            ranked = sorted(available, key=lambda node: -abs(float(np.mean((target-target.mean())*(vals[node]-vals[node].mean())))))[:12]
            ranked.extend([captured._one])
            for node in dict.fromkeys(ranked):
                if node in (captured._zero,): continue
                proposal = current + [(col,node)]
                mse, bias, var, crossing = prediction(deletions, proposal)
                score = mse + .000001*len(proposal) + .00000001*abs(bias)
                choices.append((score, mse, col, node))
        score, mse, col, node = min(choices)
        if mse >= best - 0.000003: break
        current.append((col,node)); best = mse
        target -= vals[node].astype(np.int64)*(1<<col)
    return tuple(current)

# Emit only a different product-generation stage; the original compressor,
# output assembly, and all inherited tap2 helpers remain byte-for-byte intact.
head = PARENT[:PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):',PARENT.index('    def _product_columns_parent'))]
tail = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
def source_for(deletions, compensation):
    groups = {}
    for col,pos in deletions: groups.setdefault(col,[]).append(pos)
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Remove original weighted slots; append locally shared observation bits.',
             '        Unlike the parent, this stage changes only the pre-compression layout.',
             '        """',
             '        columns = self._product_columns_parent(a, b, c, d, zero, one)']
    for col in sorted(groups):
        for pos in sorted(groups[col], reverse=True):
            lines.append(f'        del columns[{col}][{pos}]  # original ({col}, {pos})')
    for col,node in compensation:
        lines.append(f'        columns[{col}].append({node})  # retained prefix observation')
    lines += ['        return columns', '']
    return head + '\n'.join(lines) + tail

manifest = {'clock':clock,'parent':{'gate_cost':1049,'evm_db':-58.22801352282732,'partial_product_count':99},
            'original_columns':[[int(x) for x in col] for col in original],
            'archive_objectives':archive_objectives,'trials':[], 'seed':clock['seed']}
manifest_path = ROOT / 'manifest.json'
def save(): manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
save()

# Beam over progressively wider partial-product sets with bias/variance and
# output-quantization penalties; intentionally diversify contiguous, sparse,
# repeated-node, and randomized expansions.
ranked = sorted(slotids, key=lambda k: (prediction((k,))[0], -k[0], k[1]))
methods = [ranked, sorted(slotids,key=lambda k:(k[0],k[1])),
           sorted(slotids,key=lambda k:(-k[0],k[1])),
           sorted(slotids,key=lambda k:(-count[slot_lookup[k]],k[0])),
           sorted(slotids,key=lambda k:(abs(prediction((k,))[1]),-k[0]))]
seeds = []
for seq in methods:
    for size in (1,2,3,4,6,8,12,16,20,24):
        seeds.append(tuple(sorted(seq[:size])))
for attempt in range(22):
    if time.monotonic() >= deadline: break
    seq = list(slotids); rng.shuffle(seq)
    size = [3,5,8,12,16,20,24][attempt%7]
    seeds.append(tuple(sorted(seq[:size])))
# Greedy beam expansion and backward deletion; proxy does not certify quality.
beam = [tuple()]
for width in (2,4,6,8,12,16,20,24):
    if time.monotonic() >= deadline: break
    proposals=[]
    for seq in beam[:6]:
        pool = ranked[:min(len(ranked), width+24)] + rng.sample(slotids,min(10,len(slotids)))
        for k in dict.fromkeys(pool):
            if k in seq: continue
            new = tuple(sorted(set(seq) | {k}))
            if len(new)<=24: proposals.append(new)
    proposals=list(dict.fromkeys(proposals))
    proposals.sort(key=lambda d:(prediction(d)[0]+0.000002*len(d), -len(d)))
    beam=proposals[:8]
    seeds.extend(beam[:3])
    seeds.extend(tuple(x for x in b if x!=k) for b in beam[:2] for k in b[:2] if len(b)>1)
# Seeded random-restart hill climbing of the same deterministic proxy.
for _ in range(12):
    if time.monotonic() >= deadline: break
    cur=set(rng.sample(slotids,rng.randint(4,min(20,len(slotids)))))
    for step in range(20):
        if time.monotonic() >= deadline: break
        old=prediction(tuple(cur))[0]
        k=rng.choice(slotids)
        nxt=cur ^ {k}
        if 1<=len(nxt)<=24 and prediction(tuple(nxt))[0] < old: cur=nxt
    seeds.append(tuple(sorted(cur)))
seeds = list(dict.fromkeys(s for s in seeds if s and len(s)<=24))
# Favor low error, savings, and slot count, but keep diverse wide candidates.
seeds.sort(key=lambda s:(prediction(s)[0] - .000008*len(s) + .0000002*abs(prediction(s)[1]) + .000000001*prediction(s)[2], -len(s)))
selected=[]
for size in (1,2,3,4,6,8,12,16,20,24):
    candidates=[s for s in seeds if len(s)>=size and len(s)<=min(24,size+2)]
    selected.extend(candidates[:4])
selected.extend(seeds[:50]); selected=list(dict.fromkeys(selected))

def candidate(deletions, compensation):
    class Trial(Parent):
        def _product_columns(self,a,b,c,d,zero,one):
            cols=self._product_columns_parent(a,b,c,d,zero,one)
            bycol={}
            for col,pos in deletions: bycol.setdefault(col,[]).append(pos)
            for col,positions in bycol.items():
                for pos in sorted(positions,reverse=True): del cols[col][pos]
            for col,node in compensation: cols[col].append(node)
            return cols
    return Trial()._build_circuit()

def metrics(circ, workload):
    raws=np.asarray(circ.simulate_many(workload.tolist()),dtype=np.int64)
    truth=(workload[:,0]*workload[:,1]+workload[:,2]*workload[:,3]).astype(float)/128
    error=truth-np.floor(raws/128+.5)
    return {'evm_db':float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(truth))),
            'mae':float(np.mean(np.abs(error))),'max_abs_error':float(np.max(np.abs(error)))}

trial_count=0
for deletions in selected:
    if time.monotonic()>=deadline or trial_count>=80: break
    # Budget headroom: each trial has two subset simulations, ~one second.
    if deadline-time.monotonic()<8: break
    compensation=choose_compensation(deletions)
    for comp in ((), compensation) if compensation else ((),):
        if time.monotonic()>=deadline or trial_count>=80 or deadline-time.monotonic()<8: break
        trial_count+=1
        idx=trial_count
        directory=ROOT/'trials'/f'{idx:03d}'
        directory.mkdir(parents=True,exist_ok=True)
        source=directory/'candidate.py'; source.write_text(source_for(deletions,comp))
        proxy=prediction(deletions,comp)
        record={'index':idx,'deletions':[list(x) for x in deletions],
                'observations':sorted(set(node for col,node in comp)),
                'compensation':[list(x) for x in comp], 'proxy':list(proxy),
                'source':str(source),'seed':clock['seed']}
        try:
            circ=candidate(deletions,comp)
            record['gate_cost']=circ.gatecost().total
            record['partial_product_count']=circ.partial_product_count
            record['screen']=metrics(circ,watch)
            if record['screen']['evm_db'] < -57.45 or record['gate_cost'] < 950:
                if time.monotonic() < deadline-5:
                    record['validation']=metrics(circ,valid)
        except Exception as exc:
            record['error']=repr(exc)
        (directory/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
        manifest['trials'].append(record);save()
        print(idx,len(deletions),len(comp),record.get('gate_cost'),record.get('screen',{}).get('evm_db'),flush=True)
manifest['search_finished_monotonic']=time.monotonic()
manifest['search_count']=trial_count
save()
