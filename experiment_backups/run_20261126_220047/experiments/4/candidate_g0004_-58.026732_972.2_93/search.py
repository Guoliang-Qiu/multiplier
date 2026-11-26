"""Deterministic, deadline-bounded precompression deletion/compensation search.

Only the immutable parent is used as a template. Each trial is a separate standalone
source under trials/, with its own metrics in manifest.json. All sampling is from
stimulus.npy. Proxy never substitutes for complete evaluator verification.
"""
from __future__ import annotations
import importlib.util
import json
import math
from pathlib import Path
import random
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = (HERE / 'parent.py').read_text()
STIMULUS = ROOT / 'stimulus.npy'
ARCHIVE = ROOT / 'generations/pareto_archive/archive.json'
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
SEED = 48253
RNG = random.Random(SEED)
start = time.monotonic()
deadline = start + 30 * 60
MAX_TRIALS = 80
all_samples = np.load(STIMULUS, mmap_mode='r')
small = np.asarray(all_samples[::256], dtype=np.int64)
large = np.asarray(all_samples[::32], dtype=np.int64)
reference_small = (small[:, 0]*small[:, 1]+small[:, 2]*small[:, 3]).astype(float)/128
reference_large = (large[:, 0]*large[:, 1]+large[:, 2]*large[:, 3]).astype(float)/128
spec = importlib.util.spec_from_file_location('frozen_parent', HERE / 'parent.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parent = module.Candidate()
a,b,c,d,z,o = parent.setup()
columns = parent._product_columns(a,b,c,d,z,o)
assert sum(map(len, columns)) == 94
slotmap = {(col, pos): node for col, bucket in enumerate(columns[:11]) for pos, node in enumerate(bucket) if col >= 4 and node not in (z,o)}
parent_circuit = module.build_circuit()
parent_raw = np.asarray(parent_circuit.simulate_many(small.tolist()), dtype=np.int64)
parent_error = np.floor(parent_raw/128+.5) - reference_small
assert parent_circuit.gatecost().total == 980.2
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
node_ids = sorted(set(slotmap.values()))
signal = {node: np.zeros(len(small), dtype=np.uint8) for node in node_ids}
for offset in range(0, len(small), 64):
    chunk = small[offset:offset+64].tolist()
    values = _simulate_packed_values(parent, chunk, input_width=9)
    for node in node_ids:
        signal[node][offset:offset+len(chunk)] = [(values[node] >> i) & 1 for i in range(len(chunk))]
contribution = {slot: signal[node].astype(np.int64)*(1 << slot[0]) for slot,node in slotmap.items()}
original = PARENT.replace('        return cols\n\n    def _compress_columns(self):', '        # WIDE_DELETION_INSERT\n        return cols\n\n    def _compress_columns(self):')
assert original != PARENT

def render(deletions, compensation):
    grouped = {}
    for col,pos in deletions:
        grouped.setdefault(col, []).append(pos)
    ops = ['        # Explicit original pre-compression slots; reverse positions preserve indexing.']
    for col in sorted(grouped):
        ops.append(f'        for position in {tuple(sorted(grouped[col], reverse=True))!r}:')
        ops.append(f'            del cols[{col}][position]')
    if any(obs is not None for _, obs in compensation):
        observed = sorted({obs[:2] for _,obs in compensation if obs is not None})
        ops.insert(1, '        original_observations = {' + ', '.join(
            f'{slot!r}: cols[{slot[0]}][{slot[1]}]' for slot in observed) + '}')
    for col, observation in compensation:
        expr = 'one' if observation is None else f'original_observations[{observation[:2]!r}]'
        if observation is not None and observation[2]:
            expr = f'self._not({expr})'
        ops.append(f'        cols[{col}].append({expr})')
    return original.replace('        # WIDE_DELETION_INSERT', '\n'.join(ops))

def proxy(deletions, compensation):
    loss = sum((contribution[s] for s in deletions), np.zeros(len(small), dtype=np.int64))
    correction = np.zeros(len(small), dtype=np.int64)
    for col, obs in compensation:
        if obs is None:
            correction += 1 << col
        else:
            node = slotmap[obs[:2]]
            correction += (1-signal[node].astype(np.int64) if obs[2] else signal[node].astype(np.int64))*(1 << col)
    approx = np.floor((parent_raw - loss + correction)/128 + .5)
    err = approx-reference_small
    evm = 20*math.log10(float(np.linalg.norm(err)/np.linalg.norm(reference_small)))
    distinct = len({slotmap[s] for s in deletions})
    return evm, float(np.mean(err)), float(np.mean((err-parent_error)**2)), distinct

def best_comp(deletions):
    baseline = proxy(deletions, ())
    choices = []
    removed = set(deletions)
    obs_slots = [s for s in slotmap if s not in removed and s[0] <= 9]
    for col in range(4, 11):
        choices.append((col,None))
        for s in obs_slots:
            if abs(s[0]-col) <= 2:
                choices.extend(((col,(*s,False)),(col,(*s,True))))
    selected=[]; score=baseline[0]
    for _ in range(3):
        if time.monotonic() >= deadline: break
        best=(score,None)
        for item in choices:
            if time.monotonic() >= deadline: break
            if item in selected: continue
            value=proxy(deletions,selected+[item])[0]+.006*(len(selected)+1)
            if value < best[0]-.003: best=(value,item)
        if best[1] is None: break
        selected.append(best[1]); score=best[0]
    return tuple(selected),proxy(deletions,selected)

manifest={'seed':SEED,'budget_seconds':1800,'trial_cap':MAX_TRIALS,'stimulus':str(STIMULUS),
 'small_stride':256,'large_stride':32,'parent':{'gate_cost':980.2,'evm_db':-58.026732013627964,'partial_product_count':94},
 'original_columns':{str(i):[{'position':j,'node':int(n)} for j,n in enumerate(columns[i])] for i in range(11)},
 'archive_objectives':[r['objectives'] for r in json.loads(ARCHIVE.read_text())['records']],'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
def trial(deletions,compensation,predicted):
    if time.monotonic()+8>=deadline or len(manifest['trials'])>=MAX_TRIALS:return None
    number=len(manifest['trials']); trial_dir=TRIALS/f'{number:03d}'; trial_dir.mkdir(exist_ok=False)
    path=trial_dir/'candidate.py'; path.write_text(render(deletions,compensation))
    entry={'deletions':[list(x) for x in deletions], 'observations_and_compensation':[{'column':k,'observation':list(v) if v is not None else None} for k,v in compensation], 'proxy':predicted,'path':str(path),'seed':SEED}
    try:
        s=importlib.util.spec_from_file_location(f'trial_{number}',path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
        circuit=m.build_circuit(); circuit.validate(); cost=circuit.gatecost().total
        raws=np.asarray(circuit.simulate_many(small.tolist()),dtype=np.int64); err=np.floor(raws/128+.5)-reference_small
        evm=20*math.log10(np.linalg.norm(err)/np.linalg.norm(reference_small))
        entry.update(screen_evm_db=evm,gate_cost=cost,partial_product_count=circuit.partial_product_count)
        if evm < -57.43 and cost < 980.2 and time.monotonic()+12 < deadline:
            raws=np.asarray(circuit.simulate_many(large.tolist()),dtype=np.int64); err=np.floor(raws/128+.5)-reference_large
            entry['validation_evm_db']=20*math.log10(np.linalg.norm(err)/np.linalg.norm(reference_large))
    except Exception as exc: entry['failure']=repr(exc)
    manifest['trials'].append(entry); (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(number,len(deletions),len(compensation),entry.get('gate_cost'),entry.get('screen_evm_db'),entry.get('validation_evm_db'),flush=True)
    return entry

slots=sorted(slotmap)
ranked=sorted(slots,key=lambda s:(abs(float(np.mean(contribution[s]))),s[0],s[1]))
patterns=[]
for size in range(1,25):
    if time.monotonic()>=deadline:break
    patterns += [tuple(ranked[:size]),tuple(slots[:size])]
    for _ in range(2):
        pool=sorted(slots,key=lambda s:(s[0]+RNG.random()*3,RNG.random()))
        patterns.append(tuple(pool[:size]))
    if size>=3:
        deletion=tuple(ranked[:min(len(slots),size+4)])
        while len(deletion)>size and time.monotonic()<deadline:
            deletion=min((tuple(x for x in deletion if x!=s) for s in deletion),key=lambda x:(proxy(x,())[0]-.012*len(x),abs(proxy(x,())[1])))
        patterns.append(deletion)
seen=set()
for size in range(1,25):
    if time.monotonic()>=deadline:break
    candidates=[]
    for selection in patterns:
        if len(selection)!=size or selection in seen:continue
        seen.add(selection)
        if time.monotonic()>=deadline:break
        comp,estimate=best_comp(selection)
        score=estimate[0]-.006*size-.004*estimate[3]+.004*len(comp)
        candidates.append((score,selection,comp,estimate))
    candidates.sort(key=lambda x:x[0])
    for _,selection,comp,estimate in candidates[:3]:
        if time.monotonic()+8>=deadline or len(manifest['trials'])>=MAX_TRIALS:break
        trial(selection,comp,{'evm_db':estimate[0],'bias':estimate[1],'rounding_change_mse':estimate[2],'distinct_nodes':estimate[3]})
    if len(manifest['trials'])>=MAX_TRIALS:break
shortlist=sorted((e for e in manifest['trials'] if e.get('validation_evm_db',100)<-57.55 and e.get('gate_cost',10000)<980.2),key=lambda e:(e['gate_cost'],e['validation_evm_db']))[:5]
manifest['shortlist']=[e['path'] for e in shortlist]; manifest['search_elapsed_seconds']=time.monotonic()-start
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('DONE',len(manifest['trials']),'SHORTLIST',len(shortlist),'elapsed',manifest['search_elapsed_seconds'],flush=True)
