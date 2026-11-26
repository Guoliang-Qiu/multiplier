"""Deterministic wide partial-product deletion/compensation search, fixed evaluator stimulus.

The approximate arithmetic proxy is solely a ranking device; every accepted design is
built, simulated, costed, and finally evaluated by workspace gate_cost.py/eval.py.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/5/candidate_g0005_0004'
PARENT = HERE / 'parent.py'
STIM = ROOT / 'stimulus.npy'
SOURCE = PARENT.read_text()
ANCHOR = '                    columns[col][columns[col].index(old)] = new\n        return columns'
assert SOURCE.count(ANCHOR) == 1
sys.path.insert(0, '/home/guoliang/open_question_solver')
import numpy as np
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import WIDTH

spec = importlib.util.spec_from_file_location('frozen_wide_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parent = module.Candidate()
a,b,c,d,z,o = parent.setup()
original = parent._product_columns(a,b,c,d,z,o)
assert sum(map(len, original)) == 90
parent._columns = [bucket[:] for bucket in original]
parent.partial_product_count = 90
parent._compress_columns()
parent._build_outputs()
parent.validate()
parent_cost = parent.gatecost().total
assert abs(parent_cost - 960.2) < 1e-5
samples = np.load(STIM, allow_pickle=False, mmap_mode='r')
assert samples.shape == (1050624,4)
# A deterministic, stratified subset of *the configured external stimulus*.
rng = np.random.default_rng(180506)
ids = rng.choice(len(samples), size=6144, replace=False)
screen_ids, validation_ids = ids[:2048], ids[:6144]

# Evaluate all prefix signals on the same workload using the kit's component semantics.
def prefix_values(rows):
    vals = np.empty((len(parent.nodes),len(rows)),dtype=np.uint8)
    for j in range(4):
        v=rows[:,j].astype(np.int64)
        for k,node_id in enumerate(parent.input_ids[j*WIDTH:(j+1)*WIDTH]):
            vals[node_id] = (v >> k)&1
    for i,node in enumerate(parent.nodes):
        kind=node.kind
        if kind=='ZERO': vals[i]=0
        elif kind=='ONE': vals[i]=1
        elif kind.startswith('IN_'): continue
        else:
            t=[vals[k] for k in node.inputs]
            if kind=='NOT': vals[i]=1-t[0]
            elif kind=='AND': vals[i]=t[0]&t[1]
            elif kind=='OR': vals[i]=t[0]|t[1]
            elif kind=='XOR': vals[i]=t[0]^t[1]
            elif kind=='MUX_XOR': vals[i]=t[4]^((t[0]&t[1])|(t[2]&t[3]))
            else: raise ValueError(kind)
    return vals

rows = np.asarray(samples[validation_ids],dtype=np.int64)
vals = prefix_values(rows)
reference=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3]).astype(np.float64)/128
baseline_raw=np.asarray(parent.simulate_many(rows.tolist()),dtype=np.int64)
assert len(baseline_raw)==len(rows)
baseline_err=reference-np.floor(baseline_raw/128+.5)
# Report exact reachable cone of a signal: fresh new observation cones are penalized.
reachable=set(parent.output_ids)
for i in sorted(reachable,reverse=True):
    reachable.update(parent.nodes[i].inputs)
slots=[(col,pos,node) for col in range(4,11) for pos,node in enumerate(original[col]) if node!=z]
slot_to_node={(col,pos):node for col,pos,node in slots}
slot_matrix={(col,pos):vals[node].astype(np.int16)*(1<<col) for col,pos,node in slots}
# Direct participation is more valuable than repeated identical slots; allow both.
locations=[(col,pos) for col,pos,node in slots]
observations=[]
for col,pos,node in slots:
    if node not in observations and node not in (z,o): observations.append(node)
for node in parent.input_ids:
    if node not in observations: observations.append(node)
# Include constant and shared prefix features, without creating an independent observation circuit.
for node in (94,230,416,689,722):
    if node not in observations: observations.append(node)

def signature(bit): return np.packbits(bit).tobytes()
observations=list(dict.fromkeys(observations))

# Approximate rounded residual under arithmetic delta. No equivalence claims are made.
def proxy(deletions, actions):
    delta=np.zeros(len(rows),dtype=np.int32)
    for pair in deletions: delta -= slot_matrix[pair]
    for col,feature in actions: delta += vals[feature].astype(np.int32)*(1<<col)
    e=reference-np.floor((baseline_raw+delta)/128+.5)
    return float(np.mean(e*e)),float(e.mean()),float(np.mean((e-baseline_err)**2))

# Candidate action: copy a retained semantic signal; repeated columns and signals allowed.
def action_candidates(deletions, limit=64):
    removed={slot_to_node[s] for s in deletions}
    obs=[n for n in observations if n not in removed or any(slot_to_node[x]==n and x not in deletions for x in locations)]
    # Target magnitude of missing weighted arithmetic, from columns 4..10.
    sums=np.zeros(len(rows),dtype=np.int32)
    for s in deletions:sums+=slot_matrix[s]
    candidates=[]
    for col in range(4,11):
        for node in obs:
            bit=vals[node].astype(np.int32)
            # Penalize source cones that the parent has not made reachable.
            penalty=(0.018 if node not in reachable else 0)+.0004*(col>=8)
            gain=float(np.mean((sums-(1<<col)*bit)**2)) + penalty*16384
            candidates.append((gain,col,node))
    candidates.sort()
    return [(col,node) for _,col,node in candidates[:limit]]

def tune(deletions):
    actions=[]
    base=proxy(deletions,actions)[0]
    pool=action_candidates(deletions,36)
    # Nearest weighted action, greedy coordinate steps; can repeat observations.
    for step in range(min(8,max(1,len(deletions)))):
        scored=sorted((proxy(deletions,actions+[act])[0]+.0006*(len(actions)+1),act) for act in pool)
        if not scored or scored[0][0]>=base-.0003:break
        base,act=scored[0];actions.append(act)
    # Backward correction pruning.
    changed=True
    while changed:
        changed=False
        for i in range(len(actions)):
            pruned=actions[:i]+actions[i+1:]
            val=proxy(deletions,pruned)[0]+.0006*len(pruned)
            if val<=base+.0001:actions=pruned;base=val;changed=True;break
    return actions,proxy(deletions,actions)

# Normalize source to explicit original-slot coordinates; reverse deletion index order.
def render(deletions,actions,ident):
    deletions=sorted(deletions,key=lambda x:(x[0],-x[1]))
    assert len(deletions)<=24 and len(actions)<=8
    block=['        # Wide deletion: (column, position) in the frozen parent layout.']
    for col,pos in deletions: block.append(f'        del columns[{col}][{pos}]')
    if actions: block.append('        # Retained pre-compression observations; each append is an honest weighted slot.')
    for col,node in actions: block.append(f'        columns[{col}].append({node})')
    block.append('        return columns')
    return SOURCE.replace(ANCHOR,ANCHOR[:-len('        return columns')]+ '\n'.join(block))

TRIALS=HERE/'trials'
TRIALS.mkdir(exist_ok=True)
manifest={'seed':180506,'start_monotonic':start,'deadline_monotonic':deadline,
          'stimulus':str(STIM),'parent':{'gate_cost':parent_cost,'partial_product_count':90,
          'evm_db':-57.61668813404249},'original_columns':{
          str(col):[{'position':p,'node':node} for p,node in enumerate(bucket)]
          for col,bucket in enumerate(original)},'trials':[], 'finalists':[]}

def screen(deletions,actions,score):
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:return None
    ident=len(manifest['trials'])
    directory=TRIALS/f'trial_{ident:03d}'
    directory.mkdir()
    filename=directory/'candidate.py'
    filename.write_text(render(deletions,actions,ident))
    record={'id':ident,'deletions':sorted(deletions),'observations':sorted(set(n for _,n in actions)),
            'compensation':list(actions),'proxy_mse':score[0],'proxy_bias':score[1],
            'source':str(filename)}
    try:
        m_spec=importlib.util.spec_from_file_location(f'wide_{ident}',filename)
        m=importlib.util.module_from_spec(m_spec);m_spec.loader.exec_module(m)
        circuit=m.build_circuit();circuit.validate()
        record['gate_cost']=circuit.gatecost().total
        record['partial_product_count']=circuit.partial_product_count
        # Check deadline BEFORE each measured trial. Subsets prevent lengthy full eval.
        if time.monotonic()<deadline-20:
            raw=np.asarray(circuit.simulate_many(rows[:2048].tolist()))
            e=reference[:2048]-np.floor(raw/128+.5)
            record['screen_mse']=float(np.mean(e*e))
            record['screen_evm_db']=float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(reference[:2048])))
            if record['screen_evm_db'] < -57.45 and (record['gate_cost'] < 960.2 or record['partial_product_count']<90) and time.monotonic()<deadline-45:
                raw=np.asarray(circuit.simulate_many(rows.tolist()))
                e=reference-np.floor(raw/128+.5)
                record['validation_mse']=float(np.mean(e*e))
                record['validation_evm_db']=float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(reference)))
    except Exception as exc: record['error']=repr(exc)
    manifest['trials'].append(record)
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('TRIAL',ident,'removed',len(deletions),'actions',len(actions),'cost',record.get('gate_cost'),
          'pp',record.get('partial_product_count'),'evm',record.get('validation_evm_db',record.get('screen_evm_db')),flush=True)
    return record

# Proxy greedy expansion + beam diversity, seeded hill climbing with backwards deletion.
cache={}
def evaluate_set(parts):
    key=frozenset(parts)
    if key not in cache:cache[key]=tune(key)
    actions,score=cache[key]
    # Objective oriented to parent: strongly favor lower error, but reward removal.
    objective=score[0]+.0008*len(actions)-.00045*len(parts)
    return objective,actions,score

rng_py=random.Random(180506)
# Bias-ranked slot seeds, contiguous groups, sparse groups, repeated-node uses.
bias_rank=sorted(locations,key=lambda x:abs(np.mean(slot_matrix[x]-np.mean(slot_matrix[x])))*.001 + abs(np.mean(slot_matrix[x])),reverse=True)
low_rank=sorted(locations,key=lambda x:(x[0],x[1]))
seeds=[frozenset(),*[frozenset([x]) for x in (low_rank[:8]+bias_rank[:8])]]
for col in range(4,11):seeds.append(frozenset(p for p in locations if p[0]==col) )
for group in ((4,5),(5,6),(6,7),(7,8),(8,9),(9,10)):
    seeds.append(frozenset(p for p in locations if p[0] in group) )
for node in set(slot_to_node.values()):
    repeats=frozenset(p for p in locations if slot_to_node[p]==node)
    if len(repeats)>1:seeds.append(repeats)
beam=[]
for s in seeds:
    if 1<=len(s)<=24:
        obj,acts,score=evaluate_set(s)
        beam.append((obj,s))
beam=sorted(set(beam),key=lambda x:x[0])[:12]
seen=set()
try:
    for width in range(1,25):
        if time.monotonic()>=deadline-70 or len(manifest['trials'])>=80:break
        pool=[]
        for _,base in beam:
            if time.monotonic()>=deadline-70:break
            trial_sets=[]
            additions=sorted((p for p in locations if p not in base),key=lambda p:(p[0],p[1]))
            rng_py.shuffle(additions)
            trial_sets += [base|{p} for p in additions[:16]]
            if len(base)>1:trial_sets += [base-{p} for p in list(base)[:4]]
            for s in trial_sets:
                if time.monotonic()>=deadline-70:break
                if len(s)>24 or not s:continue
                obj,acts,score=evaluate_set(s)
                pool.append((obj,s))
        pool += beam
        beam=sorted(set(pool),key=lambda x:x[0])[:12]
        # Independently screen diverse cardinalities; do not let proxy claim EVM.
        options=sorted((evaluate_set(s)[0],s) for _,s in beam if s not in seen)
        for _,s in options[:min(4,80-len(manifest['trials']))]:
            if time.monotonic()>=deadline-70:break
            seen.add(s)
            _,acts,score=evaluate_set(s)
            screen(s,acts,score)
        if width%3==0:
            for _ in range(3):
                if time.monotonic()>=deadline-70:break
                base=set(rng_py.choice(beam)[1])
                for _ in range(8):
                    if time.monotonic()>=deadline-70:break
                    p=rng_py.choice(locations)
                    proposal=base^{p}
                    if 0<len(proposal)<=24 and evaluate_set(proposal)[0]<evaluate_set(base)[0]:base=proposal
                s=frozenset(base)
                if s not in seen and 0<len(s)<=24:
                    seen.add(s);_,acts,score=evaluate_set(s);screen(s,acts,score)
finally:
    manifest['search_end_monotonic']=time.monotonic()
    manifest['elapsed_seconds']=time.monotonic()-start
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('SEARCH_ENDED',len(manifest['trials']),'elapsed',manifest['elapsed_seconds'],flush=True)
