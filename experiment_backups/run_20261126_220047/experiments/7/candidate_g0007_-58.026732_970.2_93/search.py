"""Deterministic bounded wide partial-product search; run once, no deadline reset."""
import json
import time
from pathlib import Path

EXP = Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0000')
TIMING = EXP / 'search_timing.json'
if TIMING.exists():
    timing = json.loads(TIMING.read_text())
else:
    start = time.monotonic()
    timing = {'start_monotonic': start, 'deadline_monotonic': start + 30 * 60, 'budget_seconds': 1800}
    TIMING.write_text(json.dumps(timing, indent=2) + '\n')
start, deadline = timing['start_monotonic'], timing['deadline_monotonic']

def time_left():
    return deadline - time.monotonic()

import importlib.util
import math
import os
import subprocess
import sys
import numpy as np

ROOT = EXP.parents[2]
PARENT = EXP / 'parent.py'
STIM = ROOT / 'stimulus.npy'
SEED = 7007
rng = np.random.default_rng(SEED)
archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
population = [r['objectives'] for r in archive['records']]
parent_source = PARENT.read_text()
assert parent_source.count('        return cols') == 2
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
class Inspect(mod.Candidate):
    def _compress_columns(self):
        self.original_columns = [x[:] for x in self._columns]
        super()._compress_columns()
parent = Inspect()._build_circuit()
slots = [(col, pos, n) for col, bucket in enumerate(parent.original_columns) if 4 <= col <= 10
         for pos, n in enumerate(bucket) if n != parent._one]
samples = np.load(STIM, allow_pickle=False)
subset = samples[np.linspace(0, len(samples)-1, 8192, dtype=int)]
validation = samples[np.linspace(0, len(samples)-1, 49152, dtype=int)]

def node_values(circuit, data):
    mask = (1 << len(data)) - 1
    val = [0] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            val[circuit.input_ids[bus*9+bit]] = sum((int((int(row[bus]) >> bit) & 1) << j) for j, row in enumerate(data))
    for i, n in enumerate(circuit.nodes):
        if n.kind == 'ZERO': val[i] = 0
        elif n.kind == 'ONE': val[i] = mask
        elif n.kind.startswith('IN_'): continue
        else:
            v = [val[x] for x in n.inputs]
            if n.kind == 'NOT': val[i] = (~v[0]) & mask
            elif n.kind == 'AND': val[i] = v[0] & v[1]
            elif n.kind == 'OR': val[i] = v[0] | v[1]
            elif n.kind == 'XOR': val[i] = v[0] ^ v[1]
            elif n.kind == 'MUX_XOR': val[i] = v[4] ^ ((v[0]&v[1]) | (v[2]&v[3]))
            else: raise ValueError(n.kind)
    return val

values = node_values(parent, subset)
sv = {n: np.fromiter(((values[n] >> j) & 1 for j in range(len(subset))), dtype=np.int64, count=len(subset))
      for _, _, n in slots}
reference = (subset[:,0].astype(np.int64)*subset[:,1] + subset[:,2].astype(np.int64)*subset[:,3]).astype(np.float64)/128
baseline_raw = np.array(parent.simulate_many(subset.tolist()), dtype=np.int64)
# Approximate integer-domain raw changes are a ranking proxy only; the final
# circuit compressor may violate this approximation at its low-bit boundaries.
base_delta = baseline_raw.astype(np.float64) - 128 * reference
all_slots = [(col,pos) for col,pos,_ in slots]
slot_node = {(col,pos): n for col,pos,n in slots}
unique_obs = sorted({n for _,_,n in slots}, key=lambda n: (parent.nodes[n].kind != 'MUX_XOR', n))


def proxy(deletions, compensation=()):
    correction = -sum((sv[slot_node[s]].astype(np.float64) * (1 << s[0]) for s in deletions),
                      np.zeros(len(subset), dtype=np.float64))
    for col, typ, n in compensation:
        correction += (1 << col) * (sv[n] if typ == 'node' else (1-sv[n]) if typ == 'not' else 1)
    predicted = np.floor((baseline_raw + correction)/128 + .5)
    residual = reference - predicted
    rms = float(np.mean(residual**2))
    bias = float(np.mean(base_delta+correction))
    return rms + .000004 * len(compensation) + .0000001 * len(deletions), bias


def compensate(deletions):
    """Seeded nearest weighted action with coordinate improvement, repeated columns."""
    actions = []
    target = sum((sv[slot_node[s]].astype(np.float64)*(1 << s[0]) for s in deletions),
                 np.zeros(len(subset)))
    pool = [(col,'one',parent._one) for col in range(4,11)]
    # Prefer matching or shared product-column observations, not unbounded fans.
    relevant = sorted({slot_node[s] for s in deletions}, key=lambda n: n)
    retained = [n for n in unique_obs if n not in relevant][:18] + relevant[:12]
    for col in range(4,11):
        for n in retained:
            pool.append((col,'node',n))
    for step in range(min(8,len(deletions)+2)):
        if time_left() < 75: break
        candidates = []
        for action in pool:
            col, typ, n = action
            v = (1 << col) * (sv[n] if typ == 'node' else 1)
            gain = 2 * np.mean((target - sum(((1 << c)*(sv[node] if t=='node' else 1) for c,t,node in actions), np.zeros(len(subset))))*v) - np.mean(v*v)
            candidates.append((float(gain) - 0.05*(typ=='node'), action))
        best, action = max(candidates, key=lambda x:(x[0],-x[1][0],-x[1][2]))
        if best <= 0: break
        actions.append(action)
        if len(actions) >= max(1,len(deletions)//2): break
    # True rounded-boundary proxy decides which compensation prefix to retain.
    return min((tuple(actions[:i]) for i in range(len(actions)+1)), key=lambda a:proxy(deletions,a)[0])


def emit(deletions, compensation, path):
    lines = ['        # Original pre-compression positions, deleted in descending order.']
    for col,pos in sorted(deletions, reverse=True):
        lines.append(f'        del cols[{col}][{pos}]')
    for col,typ,n in compensation:
        source = next(((c,p) for c,p,k in slots if k==n), None)
        if typ == 'one': expr = 'one'
        else:
            assert source is not None
            c,p = source
            # Access saved original slot nodes via a copy captured before deletion.
            expr = f'original[{c}][{p}]' if typ=='node' else f'self._not(original[{c}][{p}])'
        lines.append(f'        cols[{col}].append({expr})')
    lines.insert(0, '        original = [column[:] for column in cols]')
    replacement = '\n'.join(lines) + '\n        return cols'
    needle = '        cols[4][1] = self._or(selected, two)\n        return cols'
    assert needle in parent_source
    path.write_text(parent_source.replace(needle, '        cols[4][1] = self._or(selected, two)\n'+replacement))


def evaluate_trial(deletions, compensation, index, method):
    trial = EXP / 'trials' / f'{index:03d}'
    trial.mkdir(parents=True, exist_ok=True)
    path = trial / 'candidate.py'
    emit(deletions, compensation, path)
    try:
        sp = importlib.util.spec_from_file_location('trial_'+str(index),path)
        module = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = module
        sp.loader.exec_module(module)
        circuit = module.build_circuit()
        circuit.validate()
        screen = np.array(circuit.simulate_many(subset.tolist()),dtype=np.float64)
        pred = np.floor(screen/128 + .5)
        screen_evm = 20*math.log10(np.linalg.norm(reference-pred)/np.linalg.norm(reference))
        cost = circuit.gatecost().total
        result = {'index':index,'method':method,'deletions':sorted(deletions),'compensation':compensation,
                  'proxy':proxy(deletions,compensation)[0], 'screen_evm':screen_evm,
                  'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
        if screen_evm < -57.56 and time_left()>90:
            raw = np.array(circuit.simulate_many(validation.tolist()),dtype=np.float64)
            exact=(validation[:,0].astype(np.int64)*validation[:,1]+validation[:,2].astype(np.int64)*validation[:,3])/128
            result['validation_evm'] = float(20*math.log10(np.linalg.norm(exact-np.floor(raw/128+.5))/np.linalg.norm(exact)))
        (trial/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        return result
    except Exception as exc:
        result={'index':index,'exception':repr(exc),'deletions':sorted(deletions)}
        (trial/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        return result


def complete(path):
    env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
    c=json.loads(subprocess.check_output([sys.executable,str(ROOT/'gate_cost.py'),str(path)],env=env,text=True))
    e=json.loads(subprocess.check_output([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(STIM)],env=env,text=True))
    return {'cost':c,'performance':e,'objectives':[c['gate_cost'],e['evm_db'],c['partial_product_count']]}


def eligible(v):
    return v[1] < -57.6 and not any(all(x<=y for x,y in zip(p,v)) for p in population)

if __name__ == '__main__':
    manifest = {'seed':SEED,'timing':timing,'parent':{'objectives':[970.2,-58.026732013627964,93]},
                'population':population,'original_slots':[(c,p,n) for c,p,n in slots], 'trials':[]}
    # Greedy forward expansion, backward removal and seeded diverse restarts.
    ranked = sorted(all_slots,key=lambda s:(proxy((s,))[0],s))
    seeds = [ranked[:1],ranked[1:2],[(4,0)],[(5,0)],[(6,0)],[(7,0)]]
    for k in (2,3,4,6,8,12,16,20,24):
        seeds.append(ranked[:k]); seeds.append(sorted(all_slots,key=lambda s:(s[0],s[1]))[:k])
        seeds.append(sorted(all_slots,key=lambda s:(s[0],s[1]))[-k:])
        seeds.append([all_slots[int(i)] for i in rng.choice(len(all_slots),min(k,len(all_slots)),replace=False)])
    seen=set(); best=None
    for seed in seeds:
        if time_left()<95 or len(manifest['trials'])>=80: break
        ds=tuple(sorted(set(seed)))
        if not ds or len(ds)>24 or ds in seen: continue
        # Bounded beam/coordinate hill climb around each seed, optimizing rounded proxy.
        for _ in range(3):
            if time_left()<95: break
            options=[ds]
            if len(ds)<24: options += [tuple(sorted(ds+(s,))) for s in ranked[:28] if s not in ds]
            if len(ds)>1: options += [tuple(x for x in ds if x!=s) for s in ds]
            ds=min(options,key=lambda x:proxy(x)[0]-.00002*len(x))
        if ds in seen: continue
        seen.add(ds)
        comp=compensate(ds)
        record=evaluate_trial(ds,comp,len(manifest['trials']),'seeded-greedy-backward-beam')
        manifest['trials'].append(record)
        if 'validation_evm' in record and record['validation_evm'] < -57.60 and record['gate_cost']<970.2:
            if best is None or (record['gate_cost'],record['validation_evm'],record['partial_product_count']) < (best['gate_cost'],best['validation_evm'],best['partial_product_count']): best=record
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    manifest['search_end_monotonic']=time.monotonic()
    manifest['shortlist']=best
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if best:
        path=EXP/'trials'/f"{best['index']:03d}"/'candidate.py'
        metrics=complete(path)
        manifest['finalist']={'path':str(path),**metrics,'eligible':eligible(metrics['objectives'])}
    else:
        manifest['finalist']=None
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'trials':len(manifest['trials']),'finalist':manifest['finalist'],'time_left':time_left()}))
