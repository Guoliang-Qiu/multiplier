"""Deterministic, deadline-bounded wide precompression-slot mutation experiment.

All screening draws only from the configured stimulus; proxy arithmetic is a
ranking heuristic, never an evaluation or a proof of equivalence.
"""
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/3/candidate_g0003_0008'
PARENT = EXP / 'parent.py'
STIMULUS = ROOT / 'stimulus.npy'
SEED = 39008
rng = random.Random(SEED)
archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
population = [tuple(r['objectives']) for r in archive]
original = PARENT.read_text()
head = original[:original.index('    def _product_columns(self, a, b, c, d, zero, one):')]
footer = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
parentmod = load(PARENT, 'wide_parent')

class Snapshot(parentmod.Candidate):
    def _compress_columns(self):
        self.before = [list(b) for b in self._columns]
        super()._compress_columns()

parent = Snapshot()._build_circuit()
basecost = parent.gatecost().total
cols = parent.before
samples = np.load(STIMULUS, mmap_mode='r')
small_indices = np.arange(0, len(samples), 257, dtype=np.int64)
large_indices = np.arange(0, len(samples), 29, dtype=np.int64)
small = samples[small_indices]
large = samples[large_indices]
# Packed simulator for original semantic signals; no replacement workload.
ids = sorted({n for b in cols[:11] for n in b})

def packed_slot_values(cases):
    out = {n: np.zeros(len(cases), dtype=np.int64) for n in ids}
    for start_index in range(0, len(cases), 64):
        chunk = cases[start_index:start_index+64].tolist()
        values = _simulate_packed_values(parent, chunk, input_width=9)
        for n in ids:
            mask = values[n]
            out[n][start_index:start_index+len(chunk)] = [(mask >> k) & 1 for k in range(len(chunk))]
    return out

slots = [(col, pos, node) for col, bucket in enumerate(cols[:11]) for pos,node in enumerate(bucket) if col >= 4]
parent_raw = np.asarray(parent.simulate_many(small.tolist()), dtype=np.int64)
ref = (small[:,0].astype(np.int64)*small[:,1] + small[:,2].astype(np.int64)*small[:,3]).astype(np.float64)/128
norm = float(np.dot(ref, ref))
bitvalues = packed_slot_values(small)
contribution = { (c,p): bitvalues[n] * (1 << c) for c,p,n in slots}
# Candidate predicates are already retained semantic signals or operand bits.
observations = [(c,p,n) for c,p,n in slots if c <= 8 and n not in (0,1)]

def approximate(raw):
    rounded = np.floor(raw / 128 + .5)
    return float(10 * np.log10(np.dot(ref-rounded,ref-rounded)/norm))

def proxy(deleted):
    delta = sum((contribution[k] for k in deleted), np.zeros(len(small),dtype=np.int64))
    trial = parent_raw - delta
    bias = float((ref - trial/128).mean())
    variance = float(np.var(ref - trial/128))
    # Rank by true quantized boundary crossings, with conservative cost credit.
    score = approximate(trial) - .007 * len(deleted) + .0003 * abs(bias) + .0001 * variance
    return score, delta, bias, variance

def compensate(deleted, delta):
    """Greedy weighted constants plus one shared semantic observation action."""
    chosen = []
    raw = parent_raw - delta
    best = approximate(raw)
    used = set(deleted)
    for iteration in range(4):
        options = []
        for col in range(4,11):
            options.append((col, 'one', None, np.ones(len(raw), dtype=np.int64)))
        if iteration < 2:
            for col in range(5,10):
                for oc,op,n in observations:
                    if (oc,op) in used or oc > col + 2: continue
                    options.append((col, 'node', (oc,op), bitvalues[n]))
        ranked = []
        for col,kind,obs,v in options:
            if time.monotonic() >= deadline: break
            loss = approximate(raw + (1 << col)*v)
            # Explicit cost and observation-fanin penalty.
            ranked.append((loss + (.00015 if kind == 'node' else 0) + .00005*len(chosen), loss,col,kind,obs,v))
        if not ranked: break
        ranked.sort(key=lambda x:x[0])
        _, loss,col,kind,obs,v = ranked[0]
        if loss >= best - .00001: break
        chosen.append((col,kind,obs))
        raw = raw + (1<<col)*v
        best = loss
    return chosen,best

def source(deleted, compensation):
    lines = [
      '    def _product_columns(self, a, b, c, d, zero, one):',
      '        """Delete original parent column slots, then add local weighted correction."""',
      '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
      '        del columns[3][1]', '        del columns[3][0]',
      '        columns[4].append(self._mux_xor(d[1], d[0], d[1],',
      '                                        self._not(c[2]), self._and(d[0], c[3])))',
      '        del columns[4][6]', '        columns[4].append(one)',
      '        del columns[4][1]', '        columns[4].append(zero)',
      '        # All deletion positions refer to the original parent layout.',
    ]
    # Preserve original positions: observations must be captured before deletion.
    for c,p in sorted({obs for _,kind,obs in compensation if kind=='node'}):
        lines.append(f'        obs_{c}_{p} = columns[{c}][{p}]')
    for c,p in sorted(deleted,reverse=True):
        lines.append(f'        del columns[{c}][{p}]')
    for c,kind,obs in compensation:
        node = 'one' if kind=='one' else f'obs_{obs[0]}_{obs[1]}'
        lines.append(f'        columns[{c}].append({node})')
    lines.append('        return columns')
    return head+'\n'.join(lines)+'\n'+footer

manifest = {'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,
 'budget_seconds':1800,'trial_cap':80,'stimulus':str(STIMULUS),
 'parent':{'gate_cost':basecost,'partial_product_count':parent.partial_product_count,
           'original_columns':[[{'position':p,'node':n,'kind':parent.nodes[n].kind}
               for p,n in enumerate(bucket)] for bucket in cols],
           'evm_db':-57.99331559074916},
 'population_objectives':population,'trials':[],'finalists':[]}

def nondominated(g,e,n):
    return not any(a<=g+1e-9 and b<=e+1e-9 and c<=n and (a<g-1e-9 or b<e-1e-9 or c<n)
                   for a,b,c in population)

# Progressive beam and seeded restarts over original positions (including constants).
all_keys = [(c,p) for c,p,_ in slots]
seed_keys = sorted(all_keys,key=lambda k:(abs(float(contribution[k].mean())),k[0],k[1]))
sets = {()}
beam = [()]
for depth in range(1,25):
    if time.monotonic() >= deadline: break
    pool = set()
    for state in beam:
        candidates = seed_keys[:min(len(seed_keys), 9+2*depth)] + rng.sample(all_keys,min(18,len(all_keys)))
        for key in candidates:
            if key not in state: pool.add(tuple(sorted(state+(key,))))
    for _ in range(45):
        pool.add(tuple(sorted(rng.sample(all_keys,depth))))
    ranked = sorted(pool,key=lambda s:(proxy(s)[0],s))
    beam = ranked[:min(14,len(ranked))]
    sets.update(beam[:7])
    # Backward deletion and greedy/local coordinate replacements diversify large sets.
    if depth >= 4:
        for s in beam[:3]:
            for key in s:
                sets.add(tuple(x for x in s if x!=key))
    if depth >= 8:
        for s in beam[:2]:
            victim = rng.choice(s)
            sets.add(tuple(sorted(set(s)-{victim}|{rng.choice(all_keys)})))

ordered = sorted((s for s in sets if s),key=lambda s:(proxy(s)[0] + .00035*len(s),-len(s),s))
# Reserve representation across progressively wider sizes, rather than only proxy winners.
selected = []
for lo,hi,quota in [(1,3,8),(4,6,11),(7,10,12),(11,16,11),(17,24,8)]:
    selected.extend([s for s in ordered if lo<=len(s)<=hi][:quota])
selected = sorted(set(selected),key=lambda s:(proxy(s)[0],len(s)))

best = None
for index,deleted in enumerate(selected[:80]):
    if time.monotonic() >= deadline - 70: break
    pr,delta,bias,var = proxy(deleted)
    comp,estimated = compensate(deleted,delta)
    if time.monotonic() >= deadline - 70: break
    trialdir = EXP/'trials'/f'{index:03d}'
    trialdir.mkdir(parents=True,exist_ok=True)
    path = trialdir/'candidate.py'
    path.write_text(source(deleted,comp))
    mod = load(path, f'wide_trial_{index}')
    circuit = mod.build_circuit()
    circuit.validate()
    cost = circuit.gatecost().total
    count = circuit.partial_product_count
    rawsmall = np.asarray(circuit.simulate_many(small.tolist()),dtype=np.float64)
    smalle = approximate(rawsmall)
    record = {'index':index,'path':str(path),'deletions':[list(k) for k in deleted],
       'observations':[list(o) for _,kind,o in comp if kind=='node'],
       'compensation':[{'column':c,'kind':kind,'observation':o} for c,kind,o in comp],
       'proxy_evm_db':pr,'proxy_compensated_evm_db':estimated,
       'residual_bias':bias,'residual_variance':var,'small_evm_db':smalle,
       'gate_cost':cost,'partial_product_count':count}
    # Exact graph screening: no proxy can qualify a finalist alone.
    if smalle < -57.45 and cost < 1020 and nondominated(cost,smalle-.15,count):
        rawlarge=np.asarray(circuit.simulate_many(large.tolist()),dtype=np.float64)
        reflarge=(large[:,0].astype(np.int64)*large[:,1]+large[:,2].astype(np.int64)*large[:,3]).astype(np.float64)/128
        roundlarge=np.floor(rawlarge/128+.5)
        evlarge=float(10*np.log10(np.dot(reflarge-roundlarge,reflarge-roundlarge)/np.dot(reflarge,reflarge)))
        record['large_evm_db']=evlarge
        if evlarge < -57.61 and nondominated(cost,evlarge-.045,count):
            if best is None or (cost < best['gate_cost']-1 and evlarge < best['large_evm_db']+.065 and count <= best['partial_product_count']) or (cost<=best['gate_cost'] and evlarge<best['large_evm_db'] and count<=best['partial_product_count']):
                best=record
    manifest['trials'].append(record)
    if index % 5 == 0:
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(index,len(deleted),round(pr,4),round(smalle,4),round(cost,1),count,record.get('large_evm_db'),flush=True)

manifest['search_end_monotonic']=time.monotonic()
manifest['best_screened']=best
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('BEST',json.dumps(best),flush=True)
