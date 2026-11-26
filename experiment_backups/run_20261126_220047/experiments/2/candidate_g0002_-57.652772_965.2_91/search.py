"""Deterministic wide-slot mutation; only fixed external workload is used.

Proxy is a ranking heuristic, not a substitute for standalone full evaluation.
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
HERE = ROOT / 'experiments/2/candidate_g0002_0006'
PARENT = HERE / 'parent.py'
STIM = ROOT / 'stimulus.npy'
sys.path.insert(0, '/home/guoliang/open_question_solver')
seed = 260006
rng = random.Random(seed)
source = PARENT.read_text()
head, tail = source.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
_, suffix = tail.split('\ndef build_circuit():', 1)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

parent = load(PARENT, 'parent_frozen').Candidate()
a, b, c, d, zero, one = parent.setup()
original = parent._product_columns(a, b, c, d, zero, one)
slots = [(k, p, n) for k in range(4, 11) for p, n in enumerate(original[k]) if n not in (zero, one)]
print('baseline slots', sum(map(len, original)), 'eligible', len(slots), 'columns', [len(x) for x in original], flush=True)

samples = np.load(STIM, mmap_mode='r')
# Spaced deterministic subsets preserve both low and high operand regimes.
idx0 = np.arange(0, len(samples), 256, dtype=np.int64)
idx1 = np.arange(0, len(samples), 32, dtype=np.int64)
N = len(idx0)
xx = np.asarray(samples[idx0], dtype=np.int64)
reference = (xx[:, 0] * xx[:, 1] + xx[:, 2] * xx[:, 3]).astype(np.float64)

def signals(nodes, inputs):
    n = len(inputs)
    v = [None] * len(nodes)
    v[zero] = np.zeros(n, dtype=np.uint8)
    v[one] = np.ones(n, dtype=np.uint8)
    for bus in range(4):
        for bit, node in enumerate(parent.input_ids[bus*9:bus*9+9]):
            v[node] = ((inputs[:,bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(nodes):
        if v[i] is not None:
            continue
        t = [v[j] for j in node.inputs]
        if node.kind == 'AND': v[i] = t[0] & t[1]
        elif node.kind == 'OR': v[i] = t[0] | t[1]
        elif node.kind == 'XOR': v[i] = t[0] ^ t[1]
        elif node.kind == 'NOT': v[i] = 1 ^ t[0]
        elif node.kind == 'MUX_XOR': v[i] = t[4] ^ ((t[0] & t[1]) | (t[2] & t[3]))
        else: raise ValueError(node.kind)
    return v

v = signals(parent.nodes, xx)
features = []
# Retained semantic signals and input leaves, with a preference for reused columns.
for k, p, node in slots:
    if node not in [item[2] for item in features]:
        features.append((k,p,node))
for node in parent.input_ids:
    features.append((-1,-1,node))
feat = np.stack([v[node] for _,_,node in features]).astype(np.int16)
sl = np.stack([v[node] for _,_,node in slots]).astype(np.int16)
weights = np.array([1 << k for k,p,n in slots],dtype=np.int64)
orig_error = np.zeros(N, dtype=np.float64)  # proxy ideal raw offset baseline; calibrated below

# Build source from slots in original uncompressed layout, descending deletions.
def generate(deleted, compensation):
    drops = sorted(((slots[i][0], slots[i][1]) for i in deleted), reverse=True)
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original weighted slots and add local Boolean correction bits."""',
             '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
             '        del columns[4][4]', '        del columns[4][3]', '        del columns[4][2]',
             '        # Preserve the frozen parent correction before wide deletions.',
             '        correction = self._not(230)',
             '        columns[4].append(correction)', '        columns[5].append(230)',
             '        # Original (column, position) coordinates; reverse to avoid index shifts.']
    for col,pos in drops:
        lines.append(f'        del columns[{col}][{pos}]')
    for col, feat_idx, invert in compensation:
        node = features[feat_idx][2]
        expr = f'self._not({node})' if invert else str(node)
        lines.append(f'        columns[{col}].append({expr})  # observation node {node}')
    lines.append('        return columns')
    return head + '\n'.join(lines) + '\n\ndef build_circuit():' + suffix

def predicted(deleted, compensation):
    delta = -np.sum(sl[list(deleted)].astype(np.int64)*weights[list(deleted),None],axis=0) if deleted else np.zeros(N,dtype=np.int64)
    for col, j, inv in compensation:
        delta += (1 - feat[j] if inv else feat[j]) * (1 << col)
    err = orig_error + delta
    # Exact output rounding boundaries on proxy raw; reference error retained.
    rounded = np.floor((reference + err)/128 + .5)
    return float(np.mean((reference / 128 - rounded)**2)), float(np.mean(err)), float(np.var(err))

# Parent quantized output is measured with the configured subset, not synthesized samples.
module = load(PARENT, 'parent_built')
circuit = module.build_circuit()
raw0 = np.asarray(circuit.simulate_many(xx.tolist()), dtype=np.int64)
orig_error = (raw0 - reference).astype(np.float64)
parent_mse = float(np.mean((reference/128 - np.floor(raw0/128+.5))**2))
print('subset baseline mse', parent_mse, flush=True)

# Rank observation and column actions for any deletion set by rounded error;
# refine compensators greedily; penalize extra slots, fan-in and new cones.
def improve(deleted):
    deleted = tuple(sorted(deleted))
    removed = np.sum(sl[list(deleted)].astype(np.int64)*weights[list(deleted),None],axis=0)
    base = orig_error - removed
    candidate_cols = list(range(4,11))
    # 0,1 and 2 compensation bits are favored; up to 8 permitted.
    acts = []
    for col in candidate_cols:
        for j,(fk,fp,node) in enumerate(features):
            if (fk,fp,node) in [slots[t] for t in deleted]:
                continue  # avoid regenerating the same deleted slot
            for inv in (False, True):
                acts.append((col,j,inv))
    chosen = []
    corr = np.zeros(N,dtype=np.int64)
    best = float(np.mean((reference/128-np.floor((reference+base)/128+.5))**2))
    for step in range(min(5, max(2,len(deleted)//2))):
        if time.monotonic() >= deadline: break
        best_action = None
        best_score = best + .000007
        for col,j,inv in acts:
            if (col,j,inv) in chosen: continue
            bit = 1-feat[j] if inv else feat[j]
            output = np.floor((reference+base+corr+bit*(1<<col))/128+.5)
            mse = float(np.mean((reference/128-output)**2))
            complexity = .000002 * (1 + (features[j][0] < 0))
            if mse + complexity < best_score:
                best_score = mse + complexity
                best_action = (col,j,inv,mse)
        if best_action is None: break
        col,j,inv,best = best_action
        chosen.append((col,j,inv))
        corr += (1-feat[j] if inv else feat[j])*(1<<col)
    mse,bias,var = predicted(deleted,chosen)
    # weighted residual, reachable cone estimate and slot savings jointly rank trials
    proxy = mse + .000002*len(chosen) - .000003*len(deleted) + .0000001*abs(bias)
    return proxy,tuple(chosen),mse,bias,var

# Bias-ranked, contiguous and sparse patterns, then seeded greedy expansion,
# backward deletion, beam-like survivor selection, and random-restart hill climbing.
slot_order = sorted(range(len(slots)),key=lambda i:(slots[i][0],abs(float(sl[i].mean())-.5),slots[i][1]))
sets = {tuple()}
for col in range(4,11):
    ids = [i for i,(k,p,n) in enumerate(slots) if k==col]
    for j in range(len(ids)):
        for size in (1,2,3,4,6,8,12,24):
            if j+size<=len(ids): sets.add(tuple(ids[j:j+size]))
for size in (1,2,3,4,6,8,10,12,16,20,24):
    sets.add(tuple(sorted(slot_order[:size])))
    for shift in (0,1,2,3,5,7):
        sets.add(tuple(sorted(slot_order[shift:shift+size*2:2])))
for _ in range(160):
    if time.monotonic() >= deadline: break
    size = rng.choice((2,3,4,6,8,10,12,16,20,24))
    chosen = set(rng.sample(range(len(slots)),min(size,len(slots))))
    sets.add(tuple(sorted(chosen)))
    # local hill step swap / backward deletion, seeded and deterministic
    for step in range(2):
        if time.monotonic() >= deadline: break
        x = rng.choice(tuple(sorted(chosen)))
        chosen.remove(x)
        if rng.random() < .65:
            chosen.add(rng.randrange(len(slots)))
        sets.add(tuple(sorted(chosen)))

ranked=[]
for s in sorted(sets,key=lambda x:(len(x),x)):
    if not s or len(s)>24 or time.monotonic()>=deadline: continue
    res=improve(s)
    ranked.append((res[0],s,*res[1:]))
ranked.sort(key=lambda x:x[0])
# Diversify sizes rather than allowing all trials to cluster at small deletion.
selected=[]
for group in ((1,2),(3,4),(5,6),(7,8),(9,12),(13,24)):
    selected.extend([entry for entry in ranked if group[0]<=len(entry[1])<=group[1]][:12])
selected=sorted(set(selected),key=lambda x:x[0])
manifest={'seed':seed,'budget_seconds':1800,'start_monotonic':start,'baseline':{'gate_cost':965.2,'evm_db':-57.65277192275167,'partial_product_count':91,'subset_mse':parent_mse},'original_column_lengths':[len(x) for x in original],'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('ranked',len(ranked),'selected',len(selected),'elapsed',time.monotonic()-start,flush=True)

# Subset simulation with official candidate packed simulator; completely separate
# larger validation set before allocating full-evaluator time.
ref1=np.asarray(samples[idx1],dtype=np.int64)
f1=(ref1[:,0]*ref1[:,1]+ref1[:,2]*ref1[:,3]).astype(np.float64)/128
best=None
for index,(proxy,deleted,comp,mse,bias,var) in enumerate(selected[:80]):
    if time.monotonic()+90 >= deadline: break
    trial_dir=HERE/'trials'/f'{index:03d}'
    trial_dir.mkdir(parents=True,exist_ok=True)
    src=trial_dir/'candidate.py'
    src.write_text(generate(deleted,comp))
    record={'index':index,'deletions':[[slots[i][0],slots[i][1]] for i in deleted], 'observation_bits':[{'node':features[j][2],'original_slot':[features[j][0],features[j][1]],'invert':inv,'column':col} for col,j,inv in comp], 'proxy':proxy,'proxy_mse':mse,'proxy_bias':bias,'proxy_variance':var}
    try:
        mod=load(src,'trial_'+str(index))
        circ=mod.build_circuit()
        circ.validate()
        cost=float(circ.gatecost().total)
        count=circ.partial_product_count
        record.update(cost=cost,partial_product_count=count)
        if not (cost < 965.2 or count < 91):
            record['status']='not_reduced'
        else:
            r0=np.asarray(circ.simulate_many(xx.tolist()),dtype=np.float64)
            record['screen_mse']=float(np.mean((reference/128-np.floor(r0/128+.5))**2))
            if record['screen_mse'] <= parent_mse*1.12:
                r1=np.asarray(circ.simulate_many(ref1.tolist()),dtype=np.float64)
                record['validation_mse']=float(np.mean((f1-np.floor(r1/128+.5))**2))
                record['status']='validated'
                if best is None or (record['validation_mse'],cost,count)<(best[0]['validation_mse'],best[0]['cost'],best[0]['partial_product_count']):
                    best=(record,src)
            else: record['status']='screen_rejected'
    except Exception as exc:
        record['status']='error'; record['exception']=repr(exc)
    manifest['trials'].append(record)
    (trial_dir/'metrics.json').write_text(json.dumps(record,indent=2))
    if index%5==0:
        manifest['elapsed_seconds']=time.monotonic()-start
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
        print('trial',index,record['status'], 'cost',record.get('cost'),'mse',record.get('validation_mse'),flush=True)
manifest['elapsed_seconds']=time.monotonic()-start
manifest['best_validation']=str(best[1]) if best else None
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('FINISHED',len(manifest['trials']),'elapsed',manifest['elapsed_seconds'],'best',manifest['best_validation'],flush=True)
