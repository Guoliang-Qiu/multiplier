"""Deterministic, deadline-limited partial-product deletion and local compensation search.

Only the fixed evaluator stimulus is used. Proxy and subsets rank proposals; full
standalone eval.py and gate_cost.py alone determine final acceptance.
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
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

start = time.monotonic()
deadline = start + 30 * 60
root = Path('/home/guoliang/multiplier')
here = root / 'experiments/2/candidate_g0002_0005'
parent_path = here / 'parent.py'
source = parent_path.read_text()
spec = importlib.util.spec_from_file_location('frozen_parent', parent_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
parent = mod.Candidate()
a,b,c,d,z,o = parent.setup()
columns = parent._product_columns_before_compensation(a,b,c,d,z,o)
slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(columns[col])]
base_del = ((4,0),(4,2),(4,3))
all_slots = {(col,pos):node for col,pos,node in slots}
samples = np.load(root/'stimulus.npy',mmap_mode='r')
seed = 240517
rng = random.Random(seed)
# The original rows are inspected before compression, and their node IDs are
# used only inside this offline driver, never baked into delivered source.
probe_indices = np.arange(0,len(samples),max(1,len(samples)//4096))[:4096]
probe = samples[probe_indices]
unique = sorted({node for _,_,node in slots})
values = {node: np.empty(len(probe),dtype=np.int8) for node in unique}
for off in range(0,len(probe),64):
    block=probe[off:off+64].tolist()
    packed=_simulate_packed_values(parent,block,input_width=9)
    for node in unique:
        values[node][off:off+len(block)]=[(packed[node]>>k)&1 for k in range(len(block))]
exact=(probe[:,0]*probe[:,1]+probe[:,2]*probe[:,3]).astype(np.int64)
# Score removals by signed contribution and quantization-boundary sensitivity.
weight={key: (values[node].astype(np.int64)<<key[0]) for key,node in all_slots.items()}
slot_stats={key:{'mean':float(np.mean(weight[key])),'variance':float(np.var(weight[key])),'node':int(node)} for key,node in all_slots.items()}
# Candidate compensation actions are actual existing retained semantic signals.
# Nonconsecutive columns and repeated nodes are allowed; never use sample absence
# as a logical don't-care.
observations=[(col,pos) for col,pos,node in slots if col<=8 and (col,pos) not in base_del]
observations.sort(key=lambda k:(k[0],-float(np.var(values[all_slots[k]])),k[1]))
base_signal=weight[(4,2)]+(weight[(4,0)]<<1)-weight[(4,0)] # parent adds g2 at 4 and g0 at 5
base_error= -weight[(4,0)]-weight[(4,2)]-weight[(4,3)]+weight[(4,2)]+2*weight[(4,0)]
# Equivalent: parent original weighted delta = 16*(g0-g3).
base_error=weight[(4,0)]-weight[(4,3)]

archive=json.loads((root/'generations/pareto_archive/archive.json').read_text())
records=[]
def pull(obj):
    if isinstance(obj,dict):
        if all(k in obj for k in ('gate_cost','evm_db','partial_product_count')):
            records.append((float(obj['gate_cost']),float(obj['evm_db']),int(obj['partial_product_count'])))
        else:
            for v in obj.values():pull(v)
    elif isinstance(obj,list):
        for v in obj:pull(v)
pull(archive)
records.append((986.2,-57.90019115841574,93))

def dominated(point):
    return any(all(x<=y+1e-9 for x,y in zip(r,point)) for r in records)

# Preserve existing compressor and output construction byte-for-byte.
prefix=source[:source.index('    def _product_columns(self, a, b, c, d, zero, one):')]
suffix=source[source.index('\ndef build_circuit():'):]
def render(deletions,comp):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original row slots and add explicit weighted local compensation."""',
           '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    refs=sorted({key for _,key in comp})
    for i,(col,pos) in enumerate(refs):
        lines.append(f'        obs_{i} = columns[{col}][{pos}]')
    for col,pos in sorted(deletions,reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col,key in comp:
        lines.append(f'        columns[{col}].append(obs_{refs.index(key)})')
    lines+=['        return columns','']
    return prefix+'\n'.join(lines)+suffix

manifest={'seed':seed,'budget_seconds':1800,'start_monotonic':start,'fixed_stimulus':str(root/'stimulus.npy'),
          'parent':{'gate_cost':986.2,'evm_db':-57.90019115841574,'partial_product_count':93},
          'archive_population_size':len(records)-1,'original_columns':{str(col):[int(x) for x in columns[col]] for col in range(19)},
          'slot_statistics':{str(k):v for k,v in slot_stats.items()},'trials':[]}
trialdir=here/'trials'
trialdir.mkdir(exist_ok=True)
shortlist=[]
seen=set()
# Staged proxy searches: seeded greedy expansion, backward pruning, beam widths,
# and random-restart hill climbing; signed weighted variance and residual bias,
# rounded-boundary crossings, observation fanin and slot penalty enter ranking.
nonbase=[k for k in all_slots if k not in base_del]
nonbase.sort(key=lambda k:(k[0],slot_stats[k]['variance'],k[1]))

# Carrying over the parent correction makes deletion-only trials interpretable.
base_comp=((4,(4,2)),(5,(4,0)))

def proxy(ds,cs):
    delta=base_error.copy()
    for key in ds:
        if key not in base_del:delta=delta-weight[key]
    for col,key in cs[2:]:delta=delta+(values[all_slots[key]].astype(np.int64)<<col)
    residual=exact+delta
    target=np.floor(exact/128+0.5)
    result=np.floor(residual/128+0.5)
    boundary=float(np.mean((target-result)**2))
    variance=float(np.mean((delta/128)**2))
    bias=abs(float(np.mean(delta)))/128
    # Penalize feature fan-in and expensive newly reachable observation cones.
    complexity=len(cs)-2+0.05*len(set(key for _,key in cs))
    savings=sum((1.0+0.14*k[0]) for k in ds if k not in base_del)
    return boundary+0.22*variance+0.013*bias+0.0015*complexity-0.00016*savings

def optimize_comp(ds):
    cs=list(base_comp)
    best=proxy(ds,cs)
    # Coordinate-descent / beam over nearest weighted actions and shared
    # pre-compression observations (including existing repeated uses).
    for step in range(2):
        if time.monotonic()>=deadline:break
        choices=[]
        for col in (4,5,6,7,8,9,10):
            for key in observations[:36]:
                if key in ds:continue
                proposal=cs+[(col,key)]
                score=proxy(ds,proposal)
                choices.append((score,col,key))
        if not choices:break
        score,col,key=min(choices)
        if score>=best-0.000015:break
        cs.append((col,key));best=score
    return tuple(cs),best

# Create diverse seeds (contiguous, sparse, same-node, bias-ranked, random).
sets=[]
for width in (1,2,3,4,5,7,9,12,16,20,24):
    for offset in (0,2,5):
        if time.monotonic()>=deadline:break
        order=nonbase[offset:]+nonbase[:offset]
        sets.append(tuple(order[:max(0,width-3)]))
        sets.append(tuple(sorted(nonbase,key=lambda k:(abs(k[0]-4-offset%6),k[1]))[:max(0,width-3)]))
        sets.append(tuple(sorted(nonbase,key=lambda k:(slot_stats[k]['mean'],k[0],k[1]))[:max(0,width-3)]))
        sets.append(tuple(rng.sample(nonbase,min(len(nonbase),max(0,width-3)))))
for node in sorted(set(all_slots.values())):
    group=[key for key in nonbase if all_slots[key]==node]
    if len(group)>1:sets.append(tuple(group[:21]))

# Greedy beam expansion and backward deletion from varied large masks.
beam=[(proxy(base_del,base_comp),tuple())]
for depth in range(1,18):
    if time.monotonic()>=deadline:break
    options=[]
    for _,chosen in beam:
        for key in nonbase[:42]:
            if key not in chosen:
                nxt=tuple(sorted(chosen+(key,)))
                options.append((proxy(base_del+nxt,base_comp),nxt))
    beam=sorted(set(options))[:5]
    if depth in (1,2,3,5,8,12,17):sets.extend(chosen for _,chosen in beam)
for _ in range(60):
    if time.monotonic()>=deadline:break
    chosen=set(rng.sample(nonbase,rng.randrange(3,22)))
    for step in range(12):
        if time.monotonic()>=deadline:break
        k=rng.choice(nonbase)
        nxt=chosen.symmetric_difference({k})
        if len(nxt)<=21 and proxy(base_del+tuple(nxt),base_comp)<proxy(base_del+tuple(chosen),base_comp):chosen=nxt
    sets.append(tuple(sorted(chosen)))

ranked=[]
for additional in sets:
    if time.monotonic()>=deadline:break
    ds=tuple(sorted(set(base_del+tuple(additional))))
    if len(ds)>24 or ds in seen:continue
    seen.add(ds)
    cs,score=optimize_comp(ds)
    ranked.append((score,ds,cs))
ranked.sort(key=lambda t:t[0])
# Include deletion-only and diverse widths even if proxy favors narrow solutions.
selected=[]
for width in (4,5,6,8,10,13,17,21,24):
    choices=[t for t in ranked if min(24,width-1)<=len(t[1])<=width+1]
    selected.extend(choices[:3])
selected.extend(ranked[:45])
selected=list(dict(((ds,cs),(score,ds,cs)) for score,ds,cs in selected).values())[:80]

for score,ds,cs in selected:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    index=len(manifest['trials'])
    directory=trialdir/f'{index:03d}'
    directory.mkdir(exist_ok=True)
    path=directory/'candidate.py'
    path.write_text(render(ds,cs))
    spec=importlib.util.spec_from_file_location(f'trial_{index}',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        circuit=module.build_circuit()
        cost=float(circuit.gatecost().total)
        count=circuit.partial_product_count
        broad=samples[::max(1,len(samples)//256)][:256].tolist()
        raw=np.asarray(circuit.simulate_many(broad),dtype=np.float64)
        exact_small=np.asarray([x[0]*x[1]+x[2]*x[3] for x in broad],dtype=np.float64)/128
        fnew=np.floor(raw/128+0.5)
        broad_evm=float(20*np.log10(np.linalg.norm(exact_small-fnew)/np.linalg.norm(exact_small)))
        trial={'path':str(path),'deletions':[list(k) for k in ds],
               'compensation':[{'column':col,'observation':list(key)} for col,key in cs],
               'proxy':score,'gate_cost':cost,'partial_product_count':count,'broad_evm_db':broad_evm}
        if broad_evm < -56.9 and time.monotonic()+100<deadline:
            large=samples[::max(1,len(samples)//2048)][:2048].tolist()
            lr=np.asarray(circuit.simulate_many(large),dtype=np.float64)
            le=np.asarray([x[0]*x[1]+x[2]*x[3] for x in large],dtype=np.float64)/128
            trial['validation_evm_db']=float(20*np.log10(np.linalg.norm(le-np.floor(lr/128+0.5))/np.linalg.norm(le)))
            if trial['validation_evm_db'] < -57.28 and (cost<995 or count<93):
                shortlist.append(trial)
        manifest['trials'].append(trial)
    except Exception as e:
        manifest['trials'].append({'path':str(path),'exception':repr(e),'deletions':[list(k) for k in ds]})
    (here/'manifest.json').write_text(json.dumps(manifest,indent=2))

manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['shortlist']=sorted(shortlist,key=lambda t:(t['validation_evm_db'],t['gate_cost']))[:8]
(here/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'elapsed':manifest['search_elapsed_seconds'],'trials':len(manifest['trials']),
                  'shortlist':manifest['shortlist']},indent=2),flush=True)
