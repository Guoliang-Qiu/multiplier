"""Deterministic wide mutation search on the configured stimulus; no background jobs.

The proxy models signed slot contributions and rounding crossings, while all
accepted candidates use real tap2 compression/output and complete evaluator.
Original pre-compression indices are retained and deletions applied backwards.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = (HERE / 'parent.py').read_text()
CLOCK = HERE / 'deadline.json'
STIMULUS = ROOT / 'stimulus.npy'
SEED = 104729
MAX_TRIALS = 80
CUT = 24
POP = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']
OBJECTIVES = [r['objectives'] for r in POP]


def clock():
    # Persisted at the stage start, before any trial; never change it.
    data = json.loads(CLOCK.read_text())
    return data['start'], data['deadline']


def allowed(seconds=0):
    return time.monotonic() + seconds < clock()[1]


def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render(deletions, compensation):
    old = '''        # Original parent (column, position) = (4, 1); reverse-order removal.\n        del columns[4][1]\n        columns[4].append(one)'''
    assert old in PARENT
    code = ['        # Original parent indices; descending per-column order prevents shifts.']
    for col, expression in compensation:
        if expression.startswith('columns['):
            original_col, original_pos = map(int, expression.replace('columns[','').replace(']','').split('['))
            code.append(f'        observed_{original_col}_{original_pos} = columns[{original_col}][{original_pos}]')
    for col, pos in sorted(deletions, reverse=True):
        code.append(f'        del columns[{col}][{pos}]')
    for col, expression in compensation:
        if expression.startswith('columns['):
            original_col, original_pos = map(int, expression.replace('columns[','').replace(']','').split('['))
            expression = f'observed_{original_col}_{original_pos}'
        code.append(f'        columns[{col}].append({expression})')
    return PARENT.replace(old, '\n'.join(code)).replace('Replace parent column-4 slot 1 with a constant compensation bit.', 'Delete original indexed partial products and insert explicit local compensation.')


def dominated(obj):
    return any(all(x <= y + 1e-9 for x, y in zip(v, obj)) and any(x < y - 1e-9 for x, y in zip(v, obj)) for v in OBJECTIVES)


def gates(path):
    p = subprocess.run([sys.executable, str(ROOT/'gate_cost.py'), str(path)], capture_output=True, text=True, timeout=20)
    if p.returncode: raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def full_eval(path):
    p = subprocess.run([sys.executable, str(ROOT/'eval.py'), str(path), '--stimulus-file', str(STIMULUS)], capture_output=True, text=True, timeout=110)
    if p.returncode: raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


def signals(circuit, samples):
    """Vectorized independent semantic observation, not a delivered circuit."""
    values = [None] * len(circuit.nodes)
    for k, input_id in enumerate(circuit.input_ids):
        values[input_id] = ((samples[:, k // 9] >> (k % 9)) & 1).astype(np.int8)
    for i, node in enumerate(circuit.nodes):
        if values[i] is not None: continue
        kind = node.kind
        if kind == 'ZERO': values[i] = np.zeros(len(samples), dtype=np.int8)
        elif kind == 'ONE': values[i] = np.ones(len(samples), dtype=np.int8)
        elif kind == 'NOT': values[i] = 1 - values[node.inputs[0]]
        elif kind == 'MUX_XOR':
            a,b,c,d,e = (values[n] for n in node.inputs)
            values[i] = e ^ ((a & b) | (c & d))
        elif kind in ('AND', 'OR', 'XOR'):
            a,b = (values[n] for n in node.inputs)
            values[i] = {'AND':np.bitwise_and,'OR':np.bitwise_or,'XOR':np.bitwise_xor}[kind](a,b)
        else: raise ValueError(kind)
    return values


def proxy_parts(slots, values, samples):
    exact = samples[:,0]*samples[:,1] + samples[:,2]*samples[:,3]
    weights = np.array([1 << col for col,pos,n in slots],dtype=np.int64)
    contribution = np.asarray([values[n] for col,pos,n in slots],dtype=np.int64)
    target = np.floor(exact / 128 + .5)
    return exact,target,weights,contribution


def proxy(deletions, slots, exact, target, weights, bits, choice=None):
    indices = [lookup[p] for p in deletions]
    loss = bits[indices].T @ weights[indices] if indices else np.zeros(len(exact),dtype=np.int64)
    compensation = 0 if choice is None else choice[0] * choice[1]
    rounded = np.floor((exact - loss + compensation)/128 + .5)
    residue = (target-rounded).astype(np.float64)
    # Gate-reachability proxy rewards unique cells but discounts shared nodes.
    unique = len({slots[i][2] for i in indices})
    return float(np.mean(residue*residue) + .00004*np.mean((loss-compensation)**2)/128**2 - .000015*unique), loss


def choose_comp(deletions, slots, exact, target, weights, bits, obs):
    """Greedy conditional-mean, nearest-weight and shared-signal hill climbing."""
    _,loss = proxy(deletions,slots,exact,target,weights,bits)
    residual = loss.astype(np.float64)
    options = [(1<<col, np.ones(len(exact),dtype=np.int8), 'one',col,0) for col in range(4,11)]
    for col in range(4,11):
        for node, vector, expr in obs:
            if expr.startswith('columns['):
                original_col, original_pos = map(int, expr.replace('columns[','').replace(']','').split('['))
                if col == original_col and (original_col, original_pos) in deletions:
                    continue
            options.append((1<<col,vector,expr,col,1))
    selected=[]
    correction=np.zeros(len(exact),dtype=np.int64)
    previous=float('inf')
    for iteration in range(8):
        if not allowed(8): break
        best=None
        for weight,vector,expr,col,complexity in options:
            updated=correction+weight*vector.astype(np.int64)
            rounded=np.floor((exact-loss+updated)/128+.5)
            delta=target-rounded
            score=float(np.mean(delta*delta) + .00009*np.mean((residual-updated)**2)/128**2 + .00006*(len(selected)+1) + .0001*complexity)
            if best is None or score<best[0]: best=(score,weight,vector,expr,col,complexity)
        if best is None or best[0]>=previous-0.000015: break
        previous=best[0]
        _,weight,vector,expr,col,complexity=best
        selected.append((col,expr))
        correction+=weight*vector.astype(np.int64)
    score=float(np.mean((target-np.floor((exact-loss+correction)/128+.5))**2))
    return selected,score


def main():
    start, deadline = clock()
    print('original_start', start, 'original_deadline', deadline, 'remaining',deadline-time.monotonic(),flush=True)
    if not allowed(50): return
    np.random.seed(SEED)
    rng=random.Random(SEED)
    samples=np.load(STIMULUS,mmap_mode='r')
    # Fixed deterministic subsets of the authoritative workload.
    train=np.array(samples[::257][:4096],copy=True)
    validation=np.array(samples[::37][:16384],copy=True)
    parent=load(HERE/'parent.py').Candidate()
    a,b,c,d,z,o=parent.setup()
    columns=parent._product_columns_before_compensation(a,b,c,d,z,o)
    slots=[(col,pos,node) for col in range(4,11) for pos,node in enumerate(columns[col])]
    global lookup
    lookup={(col,pos):i for i,(col,pos,node) in enumerate(slots)}
    v=signals(parent,train)
    exact,target,weights,bits=proxy_parts(slots,v,train)
    # Retained semantic Booth signals plus input bits; node reuse is zero extra logic.
    ranked=sorted(range(len(slots)),key=lambda i:(slots[i][0],abs(float(np.mean(bits[i]))-.5)))
    obs=[]
    for i in ranked:
        col,pos,n=slots[i]
        if col<=9 and parent.nodes[n].kind not in ('ONE','NOT'):
            bus='a' if 2<=n<=10 else 'b' if 11<=n<=19 else 'c' if 20<=n<=28 else 'd' if 29<=n<=37 else None
            expr=f'{bus}[{n-(2+9*((n-2)//9))}]' if bus else f'columns[{col}][{pos}]'
            obs.append((n,v[n],expr))
    for name,bus in [('a',a),('b',b),('c',c),('d',d)]:
        for j in range(9): obs.append((bus[j],v[bus[j]],f'{name}[{j}]'))
    obs=obs[:46]
    # Diversity: low contiguous, sparse weighted, bias ranked, repeated constants,
    # seeded random restarts, beam expansion and backward deletion.
    pairs=[(col,pos) for col,pos,node in slots if col<=10]
    by_weight=sorted(pairs,key=lambda p:(p[0],abs(float(np.mean(bits[lookup[p]]))-.5)))
    bias=sorted(pairs,key=lambda p:abs(float(np.mean(bits[lookup[p]]))-.5))
    seeds=[{(4,1)}, {(4,4)}, {(10,10)}]
    for col in range(4,11):
        seeds.extend([{p} for p in pairs if p[0]==col][:2])
    for size in (2,3,4,6,8,12,16,20,24):
        seeds.extend([set(by_weight[:size]),set(bias[:size]),set(pairs[:size]),set(pairs[::3][:size])])
        for _ in range(2): seeds.append(set(rng.sample(pairs,size)))
    for seed in seeds[:]:
        if not allowed(40): break
        current=set(seed)
        for iteration in range(3):
            if not allowed(40): break
            neighboring=[current | {p} for p in rng.sample(pairs,min(12,len(pairs))) if p not in current and len(current)<CUT]
            neighboring += [current-{p} for p in sorted(current)[:5] if len(current)>1]
            if not neighboring: break
            current=min(neighboring+[current], key=lambda x:proxy(sorted(x),slots,exact,target,weights,bits)[0]-.0002*len(x))
        seeds.append(current)
    unique={tuple(sorted(s)) for s in seeds if s and len(s)<=24}
    ranked_sets=sorted(unique,key=lambda s:proxy(s,slots,exact,target,weights,bits)[0]-.00012*len(s))
    # Ensure progressive sizes and deliberately diverse larger sets in evaluation.
    buckets={}
    for s in ranked_sets:
        k=min(6,(len(s)-1)//4)
        buckets.setdefault(k,[]).append(s)
    order=[]
    for k in sorted(buckets,reverse=True): order.extend(buckets[k][:14])
    manifest_path=HERE/'manifest.json'
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'seed':SEED,'start':start,'deadline':deadline,'parent':{'gate_cost':952.0,'evm_db':-57.65402447296011,'partial_product_count':92},'slot_map':[(col,pos,n,parent.nodes[n].kind) for col,pos,n in slots],'population_objectives':OBJECTIVES,'trials':[],'finalists':[]}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    best=None
    completed={r['trial'] for r in manifest['trials']}
    for number,delete in enumerate(order[:MAX_TRIALS]):
        if number in completed or number < 5: continue
        if not allowed(55): break
        compensation,pscore=choose_comp(delete,slots,exact,target,weights,bits,obs)
        if len(compensation)>8: continue
        source=render(delete,compensation)
        folder=HERE/f'trial_{number:03d}'
        folder.mkdir(exist_ok=True)
        path=folder/'candidate.py'
        path.write_text(source)
        record={'trial':number,'deletions':delete,'compensation':compensation,'proxy':pscore,'seed':SEED,'path':str(path)}
        try:
            circuit=load(path).build_circuit()
            circuit.validate()
            subset=validation[::8].tolist()
            raws=np.asarray(circuit.simulate_many(subset),dtype=np.float64)
            exact_subset=np.asarray(validation[::8],dtype=np.float64)
            reference=(exact_subset[:,0]*exact_subset[:,1]+exact_subset[:,2]*exact_subset[:,3])/128
            rounded=np.floor(raws/128+.5)
            record['screen_evm']=float(20*np.log10(np.linalg.norm(reference-rounded)/np.linalg.norm(reference)))
            record['cost']=circuit.gatecost().total
            record['slots']=circuit.partial_product_count
            if record['screen_evm']<-57.45 and not dominated((record['cost'],record['screen_evm']+.12,record['slots'])):
                raws=np.asarray(circuit.simulate_many(validation.tolist()),dtype=np.float64)
                full_ref=(validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3])/128
                record['validation_evm']=float(20*np.log10(np.linalg.norm(full_ref-np.floor(raws/128+.5))/np.linalg.norm(full_ref)))
                if record['validation_evm']<-57.52 and not dominated((record['cost'],record['validation_evm']+.09,record['slots'])):
                    record['complete_cost']=gates(path)
                    record['complete_eval']=full_eval(path)
                    obj=(record['complete_cost']['gate_cost'],record['complete_eval']['evm_db'],record['complete_cost']['partial_product_count'])
                    record['objective']=obj
                    record['eligible']=obj[1]<-57.6 and not dominated(obj) and not (len(delete)==1 and len(compensation)==1 and compensation[0][0]==delete[0][0] and compensation[0][1]==f'columns[{delete[0][0]}][{delete[0][1]}]')
                    if record['eligible']:
                        manifest['finalists'].append(number)
                        if best is None or (obj[0] < best[1][0] or obj[2]<best[1][2]) and obj[1]<-57.6:
                            best=(path,obj)
        except Exception as e:
            record['error']=repr(e)
        manifest['trials'].append(record)
        manifest['best']=str(best[0]) if best else None
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(number, 'size',len(delete),'proxy',round(pscore,6),'screen',record.get('screen_evm'),'cost',record.get('cost'),'eligible',record.get('eligible'), 'time_left',round(deadline-time.monotonic()),flush=True)
    print('SEARCH_STOP', 'trials',len(manifest['trials']),'best',best,'remaining',deadline-time.monotonic(),flush=True)

if __name__=='__main__':
    main()
