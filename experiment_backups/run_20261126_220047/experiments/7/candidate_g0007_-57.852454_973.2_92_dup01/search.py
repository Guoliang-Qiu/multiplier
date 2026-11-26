"""Deterministic bounded search over original weighted column slots.

Only the parent product-column return is altered in exported trial sources. Parent
compression and final output assembly are retained byte-for-byte.
"""
import json
import time
import random
import importlib.util
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0,str(ROOT.parent / 'open_question_solver'))
CLOCK = HERE / 'deadline.json'
if CLOCK.exists():
    timing = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    timing = {'start_monotonic': start, 'deadline_monotonic': start + 1800, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(timing, indent=2) + '\n')

def remaining():
    return timing['deadline_monotonic'] - time.monotonic()

def check_deadline():
    if remaining() <= 0:
        raise TimeoutError('original 30-minute search deadline reached')

PARENT = (HERE / 'parent.py').read_text()
assert PARENT.count('        return cols\n\n    def _compress_columns(self):') == 1
STIM = np.load(ROOT / 'stimulus.npy', allow_pickle=False)
REF = (STIM[:, 0].astype(np.int64) * STIM[:, 1] + STIM[:, 2].astype(np.int64) * STIM[:, 3]).astype(np.float64) / 128
rng = random.Random(70407)
MANIFEST = HERE / 'manifest.json'
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
population = [tuple(r['objectives']) for r in ARCHIVE['records']]
for path in (ROOT / 'generations').glob('*/candidate*.json'):
    try:
        record = json.loads(path.read_text())
        obj = record.get('objectives')
        if obj and len(obj) == 3:
            population.append(tuple(obj))
    except (ValueError, KeyError):
        pass
population.append((973.2, -57.852453944355204, 92))

def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

parent = load(HERE / 'parent.py').Candidate()
a,b,c,d,z,o = parent.setup()
original = parent._product_columns(a,b,c,d,z,o)
slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(original[col])]
(HERE / 'original_columns.json').write_text(json.dumps({str(i): [{'position': p, 'node': n, 'kind': parent.nodes[n].kind} for p,n in enumerate(col)] for i,col in enumerate(original)},indent=2)+'\n')
# Fixed input workload, deterministic evenly spaced validation and screening sets.
indices = np.arange(0,len(STIM),256,dtype=np.int64)
valid_indices = np.arange(0,len(STIM),32,dtype=np.int64)
parent_circuit = load(HERE / 'parent.py').build_circuit()
parent_raw = np.asarray(parent_circuit.simulate_many(STIM[indices].tolist()),dtype=np.int64)
parent_valid = np.asarray(parent_circuit.simulate_many(STIM[valid_indices].tolist()),dtype=np.int64)

# Evaluate precompression signal values with vectorized *semantic* simulation,
# independent of the compressor. Each distinct original column slot remains distinct.
def semantic_values(samples):
    values = [None] * len(parent.nodes)
    for bus, ids in enumerate(parent.input_ids[::9]):
        for bit in range(9):
            values[ids+bit] = ((samples[:,bus] >> bit) & 1).astype(np.int64)
    for i,node in enumerate(parent.nodes):
        if values[i] is not None:
            continue
        v = [values[j] for j in node.inputs]
        kind = node.kind
        if kind == 'ZERO': values[i] = np.zeros(len(samples),dtype=np.int64)
        elif kind == 'ONE': values[i] = np.ones(len(samples),dtype=np.int64)
        elif kind == 'AND': values[i] = v[0] & v[1]
        elif kind == 'OR': values[i] = v[0] | v[1]
        elif kind == 'XOR': values[i] = v[0] ^ v[1]
        elif kind == 'NOT': values[i] = 1 ^ v[0]
        elif kind == 'MUX_XOR': values[i] = v[4] ^ ((v[0] & v[1]) | (v[2] & v[3]))
        else: raise ValueError(kind)
    return values

values = semantic_values(STIM[indices])
features = [(col,pos,n,values[n]) for col,pos,n in slots]
# Estimate repeated-slot and shared-cone benefits without assuming independence.
frequency = {n:sum(x[2] == n for x in slots) for _,_,n in slots}
priority = sorted(range(len(features)), key=lambda i:(features[i][0], -frequency[features[i][2]], abs(float(np.mean(features[i][3]))-.5), features[i][1]))

def dominates(x,y):
    return all(u <= v + 1.e-8 for u,v in zip(x,y)) and any(u < v-1.e-8 for u,v in zip(x,y))

def scores(raw, idx):
    residual = REF[idx] - np.floor(raw.astype(np.float64)/128+.5)
    evm = 20*np.log10(np.linalg.norm(residual)/np.linalg.norm(REF[idx]))
    return {'evm_db':float(evm), 'rounded_rmse':float(np.sqrt(np.mean(residual**2))), 'rounded_bias':float(np.mean(residual))}

seen=set(); records=[]; finalists=[]; trial_number=0

def source_for(deletions, compensation):
    lines = ['        # Wide mutation: remove original (column, position) slots in reverse order.']
    bycol={}
    for col,pos in deletions: bycol.setdefault(col,[]).append(pos)
    for col,positions in sorted(bycol.items()):
        for pos in sorted(positions,reverse=True): lines.append(f'        del cols[{col}][{pos}]')
    if compensation:
        lines.append('        # Explicit retained-input observation; compensation remains weighted precompression.')
        for col, expr in compensation:
            lines.append(f'        cols[{col}].append({expr})')
    return PARENT.replace('        return cols\n\n    def _compress_columns(self):','\n'.join(lines)+'\n        return cols\n\n    def _compress_columns(self):')

# Retained semantic observations include direct input bits; they cost no new cones.
observations=[]
for bus,name in enumerate('abcd'):
    for bit in range(9):
        observations.append((f'{name}[{bit}]', ((STIM[indices,bus] >> bit)&1).astype(np.int64)))
for col,pos,node,signal in features:
    if col <= 8:
        observations.append((f'cols[{col}][{pos}]',signal))

def proxy(deletions):
    delta = sum((1<<col)*values[original[col][pos]] for col,pos in deletions)
    baseline = parent_raw - delta
    error = REF[indices] - np.floor(baseline/128+.5)
    bias = abs(float(error.mean()))
    variance = float(np.mean((error-error.mean())**2))
    crossings = float(np.count_nonzero((parent_raw+64)//128 != (baseline+64)//128))/len(indices)
    return variance + bias*bias + .001*crossings - .03*len(deletions), {'bias':bias,'variance':variance,'rounding_crossing_rate':crossings,'removed':len(deletions)}

def candidate_sets():
    # Progressive contiguous low-column, sparse weighted, repeated-node and seeded diverse sets.
    for width in range(1,25):
        for offset in (0,1,2,3,5,8,13):
            check_deadline()
            chosen=priority[offset:offset+width]
            if len(chosen)==width: yield tuple(sorted((features[i][0],features[i][1]) for i in chosen))
        for restart in range(9):
            check_deadline()
            if width > len(features): continue
            weights=[(1/(1+features[i][0]-4))**2 * (1+frequency[features[i][2]]*.15) for i in range(len(features))]
            pool=list(range(len(features))); chosen=[]
            for _ in range(width):
                chosen_i=rng.choices(pool,weights=[weights[i] for i in pool])[0]
                pool.remove(chosen_i);chosen.append(chosen_i)
            yield tuple(sorted((features[i][0],features[i][1]) for i in chosen))

def try_trial(deletions):
    global trial_number
    check_deadline()
    if len(records)>=80: return
    trial_number+=1
    folder=HERE / f'trial_{trial_number:03d}'
    folder.mkdir(exist_ok=True)
    variants=[()]
    # Use the actual rounded residual from a no-compensation trial to choose local
    # conditional-mean actions; the bit search is deterministic and bounded.
    for compensation in variants:
        check_deadline()
        path=folder/'candidate.py'
        path.write_text(source_for(deletions,compensation))
        circuit=load(path).build_circuit()
        cost=circuit.gatecost().total
        raw=np.asarray(circuit.simulate_many(STIM[indices].tolist()),dtype=np.int64)
        screen=scores(raw,indices)
        record={'deletions':deletions,'compensation':compensation,'cost':cost,'slots':circuit.partial_product_count,'screen':screen,'path':str(path),'seed':70407,'deadline':timing['deadline_monotonic']}
        if screen['evm_db'] < -57.45 and cost < 973.2:
            check_deadline()
            rawv=np.asarray(circuit.simulate_many(STIM[valid_indices].tolist()),dtype=np.int64)
            record['validation']=scores(rawv,valid_indices)
            if record['validation']['evm_db'] < -57.55:
                finalists.append(record)
        records.append(record)
        (folder/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

def main():
    global trial_number
    ranked=[]; shortlisted=[]
    try:
        for deletion in candidate_sets():
            check_deadline()
            if deletion not in seen:
                seen.add(deletion)
                p,detail=proxy(deletion)
                ranked.append((p,deletion,detail))
        # Beam ordering across widths, including backwards pruning and local seeded restarts.
        bysize={}
        for item in ranked: bysize.setdefault(len(item[1]),[]).append(item)
        for size in sorted(bysize):
            check_deadline()
            bysize[size].sort(key=lambda x:x[0])
            shortlisted.extend(bysize[size][:max(2,round(65/24))])
        shortlisted.sort(key=lambda item:(len(item[1]),item[0]))
        for score,deletion,detail in shortlisted:
            check_deadline()
            if len(records)>=80: break
            record=try_trial(deletion)
            record['proxy']={'score':score,**detail}
            MANIFEST.write_text(json.dumps({'timing':timing,'parent':[973.2,-57.852453944355204,92],'population':population,'original_column_sizes':[len(x) for x in original],'trials':records,'shortlist':finalists},indent=2)+'\n')
    except TimeoutError:
        pass
    MANIFEST.write_text(json.dumps({'timing':timing,'parent':[973.2,-57.852453944355204,92],'population':population,'original_column_sizes':[len(x) for x in original],'trials':records,'shortlist':finalists},indent=2)+'\n')
    print(json.dumps({'remaining':remaining(),'trials':len(records),'survivors':len(finalists),'best':sorted(finalists,key=lambda x:(x['cost'],x['validation']['evm_db']))[:4]},default=str))

if __name__=='__main__': main()
