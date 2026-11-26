"""Deterministic, deadline-persistent wide pre-compression deletion search.

Only fixed stimulus.npy is used. Proxy is additive slot arithmetic, never a
claim of circuit equivalence; all selection metrics use real tap2 simulation.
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

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/15/candidate_g0015_0006'
PARENT = (EXP / 'parent.py').read_text()
DEADLINE = json.loads((EXP / 'deadline.json').read_text())['deadline']
SEED = 150006
RNG = random.Random(SEED)
STIM = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
ARCHIVE = [tuple(x['objectives']) for x in json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']]
BASE = (968., -57.852783302448394, 93)
LIMIT = -57.6
MAX_TRIALS = 80
BASELINE_METRICS = {'gate_cost': 968., 'evm_db': BASE[1], 'partial_product_count':93}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parent_module = load(EXP / 'parent.py', 'frozen_parent')
class Observe(parent_module.Candidate):
    def _compress_columns(self):
        self.orig = [c[:] for c in self._columns]
        return super()._compress_columns()
parent = Observe()._build_circuit()
SLOTS = [(col, i, n) for col in range(4,11) for i,n in enumerate(parent.orig[col]) if n not in (parent._zero,parent._one)]
SLOT_IDS = [(c,i) for c,i,n in SLOTS]
NODE = {(c,i):n for c,i,n in SLOTS}
OBS = [(f'{bus}{bit}', parent.input_ids[9*j+bit], f'{bus}[{bit}]') for j,bus in enumerate('abcd') for bit in range(9)]
OBS += [(f'slot{c}_{i}', n, f'cols[{c}][{i}]') for c,i,n in SLOTS if c <= 8]

# Evaluate the original semantic signal DAG on the fixed, deterministic stimulus subset.
indices = np.arange(0,len(STIM), max(1,len(STIM)//8192),dtype=np.int64)[:8192]
samples = np.asarray(STIM[indices],dtype=np.int64)
values = [None]*len(parent.nodes)
for j,bus in enumerate('abcd'):
    for bit in range(9):
        values[parent.input_ids[9*j+bit]] = ((samples[:,j] >> bit)&1).astype(np.int8)
for idx,node in enumerate(parent.nodes):
    if values[idx] is not None: continue
    op = node.kind
    if op == 'ZERO': values[idx] = np.zeros(len(samples),dtype=np.int8)
    elif op == 'ONE': values[idx] = np.ones(len(samples),dtype=np.int8)
    elif op == 'NOT': values[idx] = 1-values[node.inputs[0]]
    elif op == 'AND': values[idx] = values[node.inputs[0]] & values[node.inputs[1]]
    elif op == 'OR': values[idx] = values[node.inputs[0]] | values[node.inputs[1]]
    elif op == 'XOR': values[idx] = values[node.inputs[0]] ^ values[node.inputs[1]]
    elif op == 'MUX_XOR':
        a,b,c,d,e = (values[x] for x in node.inputs)
        values[idx] = e ^ ((a&b)|(c&d))
    else: raise ValueError(op)
ref = (samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(np.float64)
base_raw = np.asarray(parent.simulate_many(samples.tolist()),dtype=np.float64)
refnorm = np.sqrt(np.sum((ref/128.)**2))
weights = {(c,i):values[n].astype(np.float64)*(1<<c) for c,i,n in SLOTS}
feature = {name:values[node].astype(np.float64) for name,node,_ in OBS}
expr = {name:source for name,node,source in OBS}


def rounded_error(raw):
    return np.mean((np.floor(raw/128.+.5)-ref/128.)**2)


def proxy(deletions, actions):
    delta = sum((weights[slot] for slot in deletions), np.zeros(len(samples)))
    for col,feature_name in actions:
        delta -= (1<<col) * (feature[feature_name] if feature_name != 'ONE' else 1)
    raw = base_raw-delta
    err = rounded_error(raw)
    weighted = np.mean((delta-np.mean(delta))**2)
    # Reward removal and especially low-fanin shared observations. No proxy can
    # certify EVM because column compression is deliberately approximate.
    return err + 0.000004*weighted + .003*len(actions) - .0035*len(deletions)


def compensate(deletions, max_bits=5):
    """Greedy weighted stump/constant actions with coordinate descent."""
    actions=[]
    residual=sum((weights[s] for s in deletions),np.zeros(len(samples)))
    options = [('ONE',np.ones(len(samples)))] + [(n,f) for n,f in feature.items() if n[0] in 'abcd' or n.startswith('slot')]
    for _ in range(max_bits):
        if time.monotonic() >= DEADLINE: break
        best=(proxy(deletions,actions),None)
        # Consider nonconsecutive and repeated output weights; reject high
        # complexity shared observations unless their actual rounded gain wins.
        for col in range(4,11):
            for name,f in options:
                if name.startswith('slot') and any(s == name for _,s in actions): continue
                trial=actions+[(col,name)]
                score=proxy(deletions,trial) + (0.0007 if name.startswith('slot') else 0)
                if score < best[0]-1e-10:best=(score,(col,name))
        if best[1] is None:break
        actions.append(best[1])
    return actions


def make_source(deletions,actions):
    insertion = '        # WIDE mutation: capture observations before reverse-index slot deletion.\n'
    for name in sorted(set(n for c,n in actions if n.startswith('slot'))):
        insertion += f'        observation_{name} = {expr[name]}\n'
    insertion += '        # Reverse-index original column-slot deletions.\n'
    for col,i in sorted(deletions,reverse=True):
        insertion += f'        del cols[{col}][{i}]\n'
    for col,name in actions:
        source = ('observation_'+name if name.startswith('slot') else ('one' if name=='ONE' else expr[name]))
        insertion += f'        cols[{col}].append({source})\n'
    return PARENT.replace('        return cols\n\n    def _compress_columns(self):',insertion+'        return cols\n\n    def _compress_columns(self):')


def eval_subset(circuit, data):
    raws=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.float64)
    exact=(data[:,0]*data[:,1]+data[:,2]*data[:,3]).astype(np.float64)/128
    evm=20*np.log10(np.linalg.norm(exact-np.floor(raws/128+.5))/np.linalg.norm(exact))
    return float(evm)


def dominated(obj):
    return any(all(a<=b+1e-9 for a,b in zip(other,obj)) and any(a<b-1e-9 for a,b in zip(other,obj)) for other in ARCHIVE)


def write_manifest():
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

manifest={'seed':SEED,'deadline':DEADLINE,'start':json.loads((EXP/'deadline.json').read_text())['start'],
          'parent':BASELINE_METRICS,'original_columns':{str(c):[(i,int(n),parent.nodes[n].kind) for i,n in enumerate(parent.orig[c])] for c in range(11)},
          'archive_objectives':ARCHIVE,'trials':[],'finalists':[]}
write_manifest()
# Seed contiguous, alternating, same-node, low-bias and randomized choices.
ranked=sorted(SLOT_IDS,key=lambda s:(float(np.mean(weights[s]**2))+.3*float(np.mean(weights[s]))**2,-s[0]))
sets=[]
for width in range(1,25):
    if time.monotonic() >= DEADLINE:break
    sets.append(tuple(sorted(ranked[:width])))
    for lo in (4,5,6,7,8,9):
        row=[s for s in ranked if lo<=s[0]<=min(lo+2,10)]
        if len(row)>=width: sets.append(tuple(sorted(row[:width])))
    if width>=2:
        ordered=sorted(SLOT_IDS,key=lambda s:(s[0],s[1]))
        for start in (0,4,8,12):
            arr=ordered[start:start+width]
            if len(arr)==width:sets.append(tuple(sorted(arr)))
        for _ in range(3):
            arr=RNG.sample(ranked[:min(len(ranked),max(width*3,12))],width)
            sets.append(tuple(sorted(arr)))
# Beam-like seeded expansion, backward removal and reproducible restarts.
beam=[tuple()]
for size in range(1,25):
    if time.monotonic() >= DEADLINE:break
    expanded=set()
    for prev in beam:
        for slot in ranked[:min(len(ranked),size*4+12)]:
            if slot not in prev:expanded.add(tuple(sorted(prev+(slot,))))
    scored=sorted(expanded,key=lambda s:proxy(s,[]))
    beam=scored[:5]
    sets.extend(beam)
    for seed_set in beam[:2]:
        if len(seed_set)>2:
            sets.append(tuple(sorted(seed_set[:-1])))
for _ in range(70):
    if time.monotonic() >= DEADLINE:break
    width=RNG.randrange(2,25)
    cur=tuple(sorted(RNG.sample(ranked[:min(len(ranked),max(20,width*3))],width)))
    for _ in range(10):
        if time.monotonic() >= DEADLINE:break
        old=RNG.choice(cur); new=RNG.choice(ranked)
        proposal=tuple(sorted((set(cur)-{old})|{new}))
        if len(proposal)==width and proxy(proposal,[])<proxy(cur,[]):cur=proposal
    sets.append(cur)
# Deliberate large diverse sets considered by the search proxy.
for width in (12,16,20,24):
    for _ in range(8):
        if time.monotonic() >= DEADLINE:break
        sets.append(tuple(sorted(RNG.sample(SLOT_IDS,width))))
unique=list(dict.fromkeys(s for s in sets if s and len(s)<=24))
# Progressive sizes: among proxy-ranked alternatives preserve diversity.
by_size={k:sorted((s for s in unique if len(s)==k),key=lambda s:proxy(s,[])) for k in range(1,25)}
selected=[]
for size in range(1,25):
    selected.extend(by_size[size][:min(5, max(1,80//24))])
# Heuristic quality ordering within successive width bands.
selected=sorted(dict.fromkeys(selected),key=lambda s:(len(s)//4,proxy(s,[])))[:MAX_TRIALS]
print('original slots',len(SLOT_IDS),'candidate sets',len(unique),'selected',len(selected),flush=True)
for trial_no,deletions in enumerate(selected):
    if time.monotonic()+15>=DEADLINE:break
    actions=compensate(deletions)
    if time.monotonic()+15>=DEADLINE:break
    trial_dir=EXP/'trials'/f'{trial_no:03d}'
    trial_dir.mkdir(parents=True,exist_ok=True)
    source=trial_dir/'candidate.py'
    source.write_text(make_source(deletions,actions))
    record={'trial':trial_no,'deletions':deletions,'compensation':actions,'observations':sorted(set(n for c,n in actions if n!='ONE')),
            'proxy':proxy(deletions,actions),'source':str(source),'seed':SEED}
    try:
        trial=load(source,f'wide_trial_{trial_no}').build_circuit()
        trial.validate()
        record['gate_cost']=trial.gatecost().total
        record['partial_product_count']=trial.partial_product_count
        # Broad and validation subsets are both slices of the configured file.
        subset=eval_subset(trial,np.asarray(STIM[::max(1,len(STIM)//2048)][:2048]))
        record['screen_evm_db']=subset
        if subset < -57.35 and time.monotonic()+20<DEADLINE:
            record['validation_evm_db']=eval_subset(trial,np.asarray(STIM[::max(1,len(STIM)//16384)][:16384]))
        if record.get('validation_evm_db',0)<-57.53 and time.monotonic()+55<DEADLINE:
            environment={**os.environ,'PYTHONPATH':'/home/guoliang/open_question_solver'}
            gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(source)],capture_output=True,text=True,env=environment,timeout=min(15,DEADLINE-time.monotonic()-40),check=True)
            record['complete_gate_cost']=json.loads(gc.stdout)
            ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,env=environment,timeout=min(60,DEADLINE-time.monotonic()-5),check=True)
            record['complete_eval']=json.loads(ev.stdout)
            obj=(record['complete_gate_cost']['gate_cost'],record['complete_eval']['evm_db'],record['complete_gate_cost']['partial_product_count'])
            record['objectives']=obj
            record['eligible']=obj[1]<LIMIT and not dominated(obj) and (obj[0]<BASE[0] or obj[2]<BASE[2] or obj[1]<BASE[1])
            manifest['finalists'].append(record)
    except Exception as error:
        record['error']=repr(error)
    manifest['trials'].append(record)
    write_manifest()
    print('trial',trial_no,'size',len(deletions),'actions',len(actions),'cost',record.get('gate_cost'),
          'screen',record.get('screen_evm_db'),'validation',record.get('validation_evm_db'),
          'full',record.get('objectives'),'remaining',round(DEADLINE-time.monotonic()),flush=True)
manifest['search_finished_monotonic']=time.monotonic()
write_manifest()
print('finished',len(manifest['trials']),'finalists',len(manifest['finalists']),flush=True)
