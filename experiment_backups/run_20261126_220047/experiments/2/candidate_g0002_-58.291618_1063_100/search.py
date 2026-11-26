"""Deterministic, bounded wide-column mutation search on the fixed evaluator stimulus.

Projection ranks candidate column edits only; every shortlisted circuit is independently
simulated, and final candidates require the workspace's complete evaluator.
"""
import importlib.util
import json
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
HERE = ROOT / 'experiments/2/candidate_g0002_0003'
PARENT = HERE / 'parent.py'
STIM = ROOT / 'stimulus.npy'
TARGET = ROOT / 'generations/2/candidate_g0002_0003.py'
SEED = 230003
rng = random.Random(SEED)
source = PARENT.read_text()
head, old = source.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
old, tail = old.split('\ndef build_circuit():', 1)
sys.path.insert(0, '/home/guoliang/open_question_solver')
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parent = module.Candidate()
a,b,c,d,z,o = parent.setup()
cols = parent._product_columns(a,b,c,d,z,o)
original_columns = [bucket[:] for bucket in cols]
original = {(i,j): node for i, bucket in enumerate(original_columns[:11]) for j,node in enumerate(bucket)}
parent._columns = cols
parent.partial_product_count = sum(map(len,cols))
parent._compress_columns()
parent._build_outputs()
all_samples = np.load(STIM, mmap_mode='r')
# Deterministic spread across the entire configured workload, never substitute stimuli.
screen_indices = np.arange(0, len(all_samples), 256)
validation_indices = np.arange(0, len(all_samples), 32)
screen = np.asarray(all_samples[screen_indices], dtype=np.int64)
validation = np.asarray(all_samples[validation_indices], dtype=np.int64)
ref = (screen[:,0]*screen[:,1]+screen[:,2]*screen[:,3])/128.
base_raw = np.array(parent.simulate_many(screen.tolist()), dtype=np.int64)
base_rounded = np.floor(base_raw/128+0.5)
# Inspect real pre-compression nodes, including shared node identities.
needed = sorted({v for v in original.values() if v not in (z,o)})
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
values = {node: np.empty(len(screen), dtype=np.uint8) for node in needed}
for start_chunk in range(0,len(screen),64):
    chunk = screen[start_chunk:start_chunk+64].tolist()
    packed = _simulate_packed_values(parent, chunk, input_width=9)
    for node in needed:
        values[node][start_chunk:start_chunk+len(chunk)] = [(packed[node]>>k)&1 for k in range(len(chunk))]
values[z] = np.zeros(len(screen),dtype=np.uint8)
values[o] = np.ones(len(screen),dtype=np.uint8)
slots = [(i,j) for i in range(3,11) for j in range(len(original_columns[i])) if original[(i,j)] not in (z,o)]
by_column = {i:[s for s in slots if s[0]==i] for i in range(3,11)}
# Calibrate projection against baseline's weighted rounded error. Larger columns pay
# significantly more for boundary crossings, while low columns remain attractive.
base_error = np.floor(base_raw/128+0.5)-ref
ranked = sorted(slots, key=lambda s:(abs(np.mean(base_error*values[original[s]])*(2**s[0]/128)),s[0],s[1]))
manifest = {'seed':SEED,'budget_seconds':1800,'start_monotonic':start,
            'parent':{'gate_cost':1067,'evm_db':-58.291617784559755,'partial_product_count':parent.partial_product_count},
            'original_slots': {str(k):v for k,v in original.items()},'trials':[],'finalists':[]}
archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())

def archive_triples(obj):
    if isinstance(obj,dict):
        if all(k in obj for k in ('gate_cost','evm_db','partial_product_count')):
            yield (float(obj['gate_cost']),float(obj['evm_db']),int(obj['partial_product_count']))
        for v in obj.values(): yield from archive_triples(v)
    elif isinstance(obj,list):
        for v in obj: yield from archive_triples(v)
population = list(set(archive_triples(archive)))
for path in (ROOT/'generations').glob('*/candidate*.py'):
    if path.parent.name == 'pareto_archive': continue
    # Generation filenames with complete metrics supplement the archive.
    fields=path.stem.split('_')
    if len(fields)>=5 and fields[2].startswith('-'):
        try: population.append((float(fields[3]),float(fields[2]),int(fields[4])))
        except ValueError: pass

def dominated(triple):
    return any(all(v<=w+1e-8 for v,w in zip(other,triple)) and any(v<w-1e-8 for v,w in zip(other,triple)) for other in population)

def proxy(deletions, corrections):
    removed = np.zeros(len(screen), dtype=np.int32)
    for i,j in deletions: removed += (1<<i)*values[original[(i,j)]].astype(np.int32)
    added = np.zeros(len(screen),dtype=np.int32)
    for col,op,ns in corrections:
        bits = [values[n] for n in ns]
        if op=='ONE': bit=values[o]
        elif op=='OR': bit=np.bitwise_or.reduce(bits)
        elif op=='AND': bit=np.bitwise_and.reduce(bits)
        elif op=='XOR': bit=np.bitwise_xor.reduce(bits)
        else: bit=bits[0]
        added += (1<<col)*bit.astype(np.int32)
    projected=np.floor((base_raw-removed+added)/128+0.5)
    delta=projected-ref
    rmse=float(np.mean(delta*delta)**.5)
    crossings=int(np.count_nonzero(projected != base_rounded))
    bias=float(delta.mean())
    variance=float(np.var(delta))
    # Reachable cone savings are measured on the real circuit later.
    priority=rmse + 0.0007*len(corrections)-0.00025*len(deletions)
    return priority, {'projected_rmse':rmse,'residual_bias':bias,'residual_variance':variance,
                       'rounding_boundary_crossings':crossings,'removed_slot_count':len(deletions),
                       'compensation_complexity':len(corrections)}

def options(deletions):
    """Search observation predicates among retained semantic nodes, 0..8 bits."""
    groups={i:[s for s in deletions if s[0]==i] for i in range(3,11)}
    result=[[]]
    # Conditional-mean ranking of 1-bit and two-input OR/AND/XOR observations.
    for i,group in groups.items():
        if not group: continue
        ordered=sorted(group)
        for chunk_size in (2,3,4):
            corrections=[]
            for offset in range(0,len(ordered),chunk_size):
                chunk=ordered[offset:offset+chunk_size]
                ns=[original[s] for s in chunk]
                if len(ns)==1: continue
                corrections.append((i,'OR',ns))
            if corrections and len(corrections)<=8: result.append(corrections)
        if len(group)>1:
            ns=[original[s] for s in ordered[:2]]
            result.extend([[(i,'OR',ns)],[(i,'AND',ns)],[(i,'XOR',ns)]])
    # Coordinate descent: alternate OR and AND pooling by column, and constant
    # mean compensation at independent weighted positions.
    combined=[]
    for i,g in groups.items():
        if len(g)>1:
            for offset in range(0,len(g)-1,2):
                combined.append((i,'OR',[original[s] for s in g[offset:offset+2]]))
    if len(combined)<=8: result.append(combined)
    for i in (3,4,5,6,7):
        if len(combined)<8: result.append(combined+[(i,'ONE',[])])
    return result

def source_for(deletions,corrections):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted slots; pool retained semantic predicates before compression."""',
           '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)']
    # Parent's preceding stage deletes original (3,1),(3,2),(3,3) and adds two
    # (3,4) observations. Reconstruct the exact parent layout before deleting.
    lines += ['        del columns[4][3]', '        del columns[4][0]',
              '        g_0 = 91', '        g_1 = 425',
              "        g_7 = self._gate('NOT', self._gate('NOT', g_0))",
              "        g_5 = self._gate('NOT', self._gate('NOT', g_1))",
              "        columns[4].append(self.add('OR', g_7, zero))",
              "        columns[4].append(self.add('OR', g_5, zero))"]
    for i,j in sorted(deletions,reverse=True):lines.append(f'        del columns[{i}][{j}]')
    for col,op,ns in corrections:
        if op=='ONE': expr='one'
        elif op=='COPY': expr=str(ns[0])
        else:
            method={'OR':'_or','AND':'_and','XOR':'_xor'}[op]
            expr=str(ns[0])
            for n in ns[1:]:expr=f'self.{method}({expr}, {n})'
        lines.append(f'        columns[{col}].append({expr})')
    lines.append('        return columns')
    return head+'\n'.join(lines)+'\n\ndef build_circuit():'+tail

# Progressive wide deletions: contiguous, sparse, repeated identity, bias ranked,
# seeded greedy, backward pruning, beam expansion and random restart hill climbing.
proposals=[]
for size in (2,3,4,5,6,8,10,12,16,20,24):
    for lo in range(3,9):
        group=[s for i in range(lo,min(lo+3,11)) for s in by_column[i]]
        proposals.append(tuple(group[:size]))
        proposals.append(tuple(group[-size:]))
    proposals.append(tuple(ranked[:size]))
    proposals.append(tuple(sorted(slots,key=lambda s:(s[0],rng.random()))[:size]))
    proposals.append(tuple(sorted(slots,key=lambda s:(s[0]+rng.random()*4,s[1]))[:size]))
for size in (3,6,10,16,24):
    for restart in range(5):
        chosen=rng.sample(slots,size)
        for step in range(12):
            if time.monotonic()>=deadline:break
            oldscore=min(proxy(chosen,c)[0] for c in options(chosen))
            rem=rng.choice(chosen)
            trial=[s for s in chosen if s!=rem]+[rng.choice(slots)]
            if len(set(trial))==size and min(proxy(trial,c)[0] for c in options(trial)) < oldscore:
                chosen=trial
        proposals.append(tuple(chosen))
        if size>3: proposals.append(tuple(chosen[:-1])) # backward deletion
# Score set and compensation jointly; capped beam keeps diverse removal widths.
choices=[]
seen=set()
for p in proposals:
    p=tuple(sorted(set(p)))
    if not p or p in seen or len(p)>24:continue
    seen.add(p)
    scored=sorted(((proxy(p,c)[0],c,proxy(p,c)[1]) for c in options(p)),key=lambda x:x[0])
    for score,c,meta in scored[:2]:choices.append((score,p,c,meta))
choices.sort(key=lambda x:x[0])
# Breadth per deletion size and diversity of contiguous/sparse groups.
selected=[]
for size in (2,3,4,5,6,8,10,12,16,20,24):
    band=[x for x in choices if max(2,size-1)<=len(x[1])<=size]
    selected.extend(band[:8])
selected.extend(choices[:35])
unique=[]
for item in selected:
    key=(item[1],tuple((i,op,tuple(nodes)) for i,op,nodes in item[2]))
    if key not in seen:
        # seen contains deletion tuples, not configuration tuples.
        pass
    if key not in {x[4] for x in unique}:
        unique.append((*item,key))

best=None
for score,deletions,corrections,meta,key in unique[:80]:
    if time.monotonic()>=deadline:break
    if len(deletions)-len(corrections)<1:continue
    number=len(manifest['trials'])
    folder=HERE/f'trial_{number:03d}'
    folder.mkdir(exist_ok=True)
    path=folder/'candidate.py'
    path.write_text(source_for(deletions,corrections))
    spec=importlib.util.spec_from_file_location(f'wide_{number}',path)
    candidate_module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate_module)
    circuit=candidate_module.build_circuit()
    cost=circuit.gatecost().total
    pp=circuit.partial_product_count
    if time.monotonic()+4>=deadline:break
    raw=np.array(circuit.simulate_many(screen.tolist()),dtype=np.int64)
    result=np.floor(raw/128+0.5)
    screen_error=result-ref
    screen_rmse=float(np.mean(screen_error**2)**.5)
    record={'number':number,'deletion_slots':deletions,'observations':[list(t[2]) for t in corrections],
            'compensation_bits':[(t[0],t[1],t[2]) for t in corrections],
            'proxy_score':score,'proxy':meta,'gate_cost':cost,'partial_product_count':pp,
            'screen_rmse':screen_rmse,'source':str(path)}
    manifest['trials'].append(record)
    (folder/'metrics.json').write_text(json.dumps(record,indent=2))
    if screen_rmse<0.318 and cost<1067 and pp<100 and time.monotonic()+8<deadline:
        vraw=np.array(circuit.simulate_many(validation.tolist()),dtype=np.int64)
        vref=(validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3])/128.
        vrmse=float(np.mean((np.floor(vraw/128+0.5)-vref)**2)**.5)
        record['validation_rmse']=vrmse
        if vrmse<0.317 and time.monotonic()+50<deadline:
            # Complete evaluator is authoritative; allow time for both scripts.
            env={**os.environ,'OPEN_QUESTION_SOLVER_ROOT':'/home/guoliang/open_question_solver'}
            cmd=['python',str(ROOT/'eval.py'),str(path),'--stimulus-file',str(STIM)]
            full=json.loads(subprocess.check_output(cmd,cwd=ROOT,env=env,timeout=max(1,int(deadline-time.monotonic()-4))))
            gc=json.loads(subprocess.check_output(['python',str(ROOT/'gate_cost.py'),str(path)],cwd=ROOT,env=env,timeout=10))
            record['full_eval']=full
            record['full_gate_cost']=gc
            manifest['finalists'].append(record)
            triple=(gc['gate_cost'],full['evm_db'],gc['partial_product_count'])
            if full['evm_db'] < -57.6 and not dominated(triple) and (best is None or triple[0]<best[0][0] or (triple[0]==best[0][0] and triple[1]<best[0][1])):
                best=(triple,str(path))
    (folder/'metrics.json').write_text(json.dumps(record,indent=2))
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['elapsed_search_seconds']=time.monotonic()-start
manifest['completed_trials']=len(manifest['trials'])
manifest['best']=best
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'elapsed':manifest['elapsed_search_seconds'],'trials':len(manifest['trials']),'best':best,'finalists':len(manifest['finalists'])}))
