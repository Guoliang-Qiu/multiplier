"""Deterministic wide-column heuristic search, fixed external stimulus only.

The additive weighted-slot model is a PRIORITIZER, never an EVM certificate.
Every submitted configuration is simulated through the actual tap2 DAG.
"""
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
HERE = ROOT / 'experiments/3/candidate_g0003_0004'
PARENT = HERE / 'parent.py'
SOLVER = '/home/guoliang/open_question_solver'
sys.path.insert(0, SOLVER)
sys.path.insert(0, str(ROOT))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
seed = 39004
rng = random.Random(seed)
samples = np.load(ROOT / 'stimulus.npy', allow_pickle=False)
N = len(samples)
small = samples[np.arange(0, N, 256)][:4096]
large = samples[np.arange(0, N, 32)][:32768]
parent_source = PARENT.read_text()
head, _ = parent_source.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class Probe(module.Candidate):
    def _product_columns(self, a,b,c,d,zero,one):
        columns = super()._product_columns(a,b,c,d,zero,one)
        self.original = [list(bucket) for bucket in columns]
        return columns
p = Probe()._build_circuit()
columns = p.original
inventory = [{'column':i, 'position':j, 'node':node, 'kind':p.nodes[node].kind}
             for i, bucket in enumerate(columns) for j,node in enumerate(bucket)]
(HERE / 'inventory.json').write_text(json.dumps({'slots':inventory,'parent_slots':p.partial_product_count,'parent_cost':p.gatecost().total},indent=2))
print('PARENT', p.gatecost().total, p.partial_product_count, 'column lengths', [len(b) for b in columns], flush=True)

# Extract slot truth vectors using the library's packed evaluator, never new stimuli.
keys = [(i,j) for i,bucket in enumerate(columns) if i <= 10 for j in range(len(bucket))]
ids = [columns[i][j] for i,j in keys]
def packed_slots(x):
    result = np.empty((len(ids),len(x)),dtype=np.uint8)
    for offset in range(0,len(x),64):
        vals = _simulate_packed_values(p, x[offset:offset+64].tolist(), input_width=9)
        for z, node in enumerate(ids):
            v = vals[node]
            result[z,offset:offset+64] = [(v >> k)&1 for k in range(min(64,len(x)-offset))]
    return result
bits = packed_slots(small)
raw = np.asarray(p.simulate_many(small.tolist()),dtype=np.int64)
ref = small[:,0]*small[:,1]+small[:,2]*small[:,3]
weights = np.asarray([1 << i for i,j in keys],dtype=np.int64)
values = bits.astype(np.int64)*weights[:,None]
base_sum = values.sum(axis=0)
keyidx = {key:i for i,key in enumerate(keys)}
reference_denominator = float(np.sum((ref/128)**2))
def errscore(approx, reference=ref):
    rounded = (approx+64)//128
    return float(np.mean(((reference/128-rounded)/128)**2))
base_proxy = errscore(raw)
# Pay attention to output rounding; compensate the weighted deletion without
# assuming missing gates or static carry behavior are equivalent to linear sum.

# Find a compact network from retained existing semantic signals and constants.
# Exhaustive constant action, then stumps, shared two-input predicates and coordinate descent.
def compensation(deletions):
    removed = set(deletions)
    indices = [keyidx[t] for t in deletions]
    residual = values[indices].sum(axis=0) if indices else np.zeros(len(small), dtype=np.int64)
    target = raw-residual
    remaining = [i for i,k in enumerate(keys) if k not in removed and k[0] >= 3 and k[0] <= 9]
    # Existing column semantic nodes are already live only when retained;
    # penalize observation fanin and duplicated nodes explicitly.
    unique = {}
    for i in remaining:
        unique.setdefault(ids[i],i)
    ranked = sorted(unique.values(),key=lambda i: -abs(float(np.cov(bits[i], residual)[0,1])) if np.std(bits[i]) else 0)[:16]
    preds = [(('one',),np.ones(len(small),dtype=np.int64),0.0)]
    for i in ranked:
        preds.append((('slot',keys[i]), bits[i].astype(np.int64),0.3))
    for z,i in enumerate(ranked[:10]):
        for j in ranked[z+1:10]:
            for op in ('and','or','xor'):
                v = {'and':bits[i]&bits[j], 'or':bits[i]|bits[j], 'xor':bits[i]^bits[j]}[op].astype(np.int64)
                preds.append(((op,keys[i],keys[j]),v, 1.7 if op=='xor' else 0.6))
    # Quantization-aware greedy improvement on a sparse 0..10 action alphabet.
    chosen=[]
    current=target.copy()
    for step in range(5):
        if time.monotonic() >= deadline: break
        baseline=errscore(current)
        best=(baseline,None)
        for col in range(4,11):
            if (col,('one',)) in [(c,x[0]) for c,x in chosen]: continue
            for pred in preds:
                expression,vec,complexity=pred
                if len(expression)>1 and keys.index(expression[1]) if False else False: pass
                outcome=errscore(current+(1<<col)*vec)+complexity*1.0e-6
                if outcome < best[0]-1e-10:
                    best=(outcome,(col,pred))
        if best[1] is None: break
        col,pred=best[1]
        chosen.append((col,pred))
        current += (1<<col)*pred[1]
    return [(col,pred[0]) for col,pred in chosen], errscore(current), float(residual.mean()),float(residual.std())

def source_for(deletions, actions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Remove original weighted column slots; add local Boolean compensation.',
           '        Parent compression and output assembly are intentionally unchanged."""',
           '        columns = self._product_columns_before_compensation(a,b,c,d,zero,one)',
           '        # Preserve parent local partial-product changes before indexing slots.',
           '        del columns[3][1]', '        del columns[3][0]',
           '        columns[4].append(self._mux_xor(d[1], d[0], d[1], self._not(c[2]), self._and(d[0], c[3])))',
           '        del columns[4][6]', '        columns[4].append(one)',
           '        del columns[4][1]', '        columns[4].append(zero)',
           '        del columns[4][6]']
    observed=sorted({key for col,expr in actions for key in expr[1:]})
    for index,(col,pos) in enumerate(observed):
        lines.append(f'        obs{index} = columns[{col}][{pos}]')
    omap={key:'obs'+str(i) for i,key in enumerate(observed)}
    for col,pos in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col,expr in actions:
        if expr[0]=='one': node='one'
        elif expr[0]=='slot': node=omap[expr[1]]
        else: node=f'self._{expr[0]}({omap[expr[1]]}, {omap[expr[2]]})'
        lines.append(f'        columns[{col}].append({node})')
    lines += ['        return columns','', 'def build_circuit():','    return Candidate()._build_circuit()','']
    return head+'\n'.join(lines)

def objective(file, x):
    spec=importlib.util.spec_from_file_location('current_trial',file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    c=m.build_circuit();c.validate()
    out=np.asarray(c.simulate_many(x.tolist()),dtype=np.int64)
    reference=x[:,0]*x[:,1]+x[:,2]*x[:,3]
    err=reference/128-(out+64)//128
    evm=20*np.log10(np.linalg.norm(err)/np.linalg.norm(reference/128))
    return [c.gatecost().total,float(evm),c.partial_product_count]

archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
population=[tuple(x['objectives']) for x in archive['records']]
# Include current generation candidates when their metrics are available; parent separately.
population.append((p.gatecost().total,-57.99331559074916,p.partial_product_count))
def dominated(vec):
    return any(all(v>=u for v,u in zip(vec, other)) and any(v>u for v,u in zip(vec,other)) for other in population)

manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,
          'stimulus':str(ROOT/'stimulus.npy'),'parent':{'objectives':list(population[-1]),'source':str(PARENT)},
          'inventory': 'inventory.json','trials':[], 'finalist':None}
def persist(): (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
persist()
# Build a diverse pool of growing contiguous, sparse, repeated-node and bias-ranked groups.
rank=sorted(range(len(keys)),key=lambda i:(weights[i]*(float(np.mean(bits[i]))+0.08),keys[i][0]))
common={}
for i,n in enumerate(ids): common.setdefault(n,[]).append(i)
sets=[]
def add(indices):
    ds=tuple(sorted(set(keys[i] for i in indices)))
    if ds and len(ds)<=24 and ds not in sets: sets.append(ds)
for size in (1,2,3,4,5,6,8,10,12,16,20,24):
    for offset in (0,2,5,9):add(rank[offset:offset+size])
    for low,high in ((3,5),(4,7),(5,8),(3,10)):
        group=[i for i,k in enumerate(keys) if low<=k[0]<=high]
        add(group[:size]);add(group[-size:])
for group in common.values():
    if len(group)>1: add(group[:24])
for restart in range(70):
    if time.monotonic()>=deadline:break
    size=rng.choice((3,5,8,12,16,20,24))
    pool=rank[:min(len(rank), max(size*3,30))]
    add(rng.sample(pool,min(size,len(pool))))

# Proxy combines quantized weighted error, residual bias/variance, slot savings,
# estimated gate-cone savings from associated gate kinds, and compensation cost.
scored=[]
for ds in sets:
    if time.monotonic()>=deadline:break
    acts,e,bias,std=compensation(ds)
    cone=sum(4.8 if p.nodes[ids[keyidx[k]]].kind=='MUX_XOR' else 1 for k in ds)
    proxy=e+1e-7*len(acts)-2e-7*len(ds)-1e-8*cone + 2e-9*abs(bias)+1e-10*std
    scored.append((proxy,ds,acts,e))
scored.sort(key=lambda item:item[0])
# Diversity-preserving beam: evaluate strong proxy sets from every size bin.
shortlist=[]
for band in (1,2,3,4,5,6,8,10,12,16,20,24):
    shortlist += [row for row in scored if len(row[1])==band][:6]
shortlist += scored[:18]
seen=set(); trialcount=0
for proxy,ds,acts,estimated in shortlist:
    if time.monotonic() >= deadline-100 or trialcount>=80:break
    if ds in seen:continue
    seen.add(ds);trialcount+=1
    trialdir=HERE/'trials'/f'trial_{trialcount:03d}'
    trialdir.mkdir(parents=True,exist_ok=True)
    path=trialdir/'candidate.py'
    path.write_text(source_for(ds,acts))
    record={'id':trialcount,'deletions':ds,'observations':sorted(set(str(k) for col,ex in acts for k in ex[1:])),
            'compensation':[{'column':col,'predicate':repr(ex)} for col,ex in acts],
            'proxy':proxy,'proxy_error':estimated,'source':str(path)}
    try:
        record['small']=objective(path,small)
        if record['small'][1]<-57.45 and (record['small'][0]<996.8 or record['small'][2]<92):
            if time.monotonic()<deadline-90:
                record['validation']=objective(path,large)
            if record.get('validation',[0,0])[1]<-57.55 and time.monotonic()<deadline-85:
                # Complete configured stimulus, same circuit and quantization as eval.py.
                record['complete_screen']=objective(path,samples)
                if record['complete_screen'][1]<-57.6 and not dominated(record['complete_screen']):
                    manifest['finalist']=record['id']
                    population.append(tuple(record['complete_screen']))
    except Exception as exc:
        record['error']=repr(exc)
    manifest['trials'].append(record)
    persist()
    print('TRIAL',trialcount, 'size',len(ds),'actions',len(acts),'proxy',round(proxy,7),
          'small',record.get('small'),'large',record.get('validation'), 'full',record.get('complete_screen'),flush=True)
manifest['stop_monotonic']=time.monotonic()
manifest['stop_reason']='deadline' if time.monotonic()>=deadline-100 else 'shortlist_exhausted_or_cap'
persist()
print('SEARCH_FINISHED',len(manifest['trials']),manifest['finalist'],manifest['stop_reason'],flush=True)
