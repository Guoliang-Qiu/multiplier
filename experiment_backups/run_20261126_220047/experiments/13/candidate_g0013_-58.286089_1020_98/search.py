"""Deterministic WIDE search on the configured workload, preserving original deadline."""
import json
import time
from pathlib import Path
HERE = Path(__file__).resolve().parent
CLOCK = HERE / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start_monotonic': start, 'deadline_monotonic': start + 30 * 60, 'budget_seconds': 1800}, indent=2) + '\n')
clock = json.loads(CLOCK.read_text())
start = clock['start_monotonic']
deadline = clock['deadline_monotonic']

import sys
import importlib.util
import numpy as np
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
SEED = 130004
rng = np.random.default_rng(SEED)
PARENT = (HERE / 'parent.py').read_text()
SAMPLES = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
POPULATION = [r['objectives'] for r in ARCHIVE['records']]
for path in (ROOT / 'generations/13').glob('candidate*.json'):
    try:
        item = json.loads(path.read_text())
        if 'objectives' in item: POPULATION.append(item['objectives'])
    except (ValueError, OSError): pass
MANIFEST = HERE / 'manifest.json'
trials = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []

def candidate_source(deletions, compensation):
    """Only change genuine pre-compression slots; retain both later stages verbatim."""
    anchor = '        return all_columns\n\n    def _compress_columns(self):'
    assert PARENT.count(anchor) == 1
    extra = '        # WIDE mutation: delete original positions in descending order.\n'
    for col, pos in sorted(deletions, reverse=True):
        extra += f'        all_columns[{col}].pop({pos})\n'
    extra += '        # Explicit locally observed compensation before compression.\n'
    for col, term in compensation:
        expr = 'one' if term == 'ONE' else f'all_columns[{term[0]}][{term[1]}]'
        extra += f'        all_columns[{col}].append({expr})\n'
    return PARENT.replace(anchor, extra + anchor)

def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Candidate()._build_circuit()

def metrics(circuit, indices):
    inp = SAMPLES[indices].tolist()
    raw = np.asarray(circuit.simulate_many(inp), dtype=np.int64)
    s = SAMPLES[indices]
    reference = (s[:, 0].astype(np.int64)*s[:, 1] + s[:, 2].astype(np.int64)*s[:, 3]) / 128.
    error = reference - np.floor(raw / 128. + .5)
    evm = 20*np.log10(np.linalg.norm(error)/np.linalg.norm(reference))
    return {'evm_db': float(evm), 'rmse': float(np.sqrt(np.mean(error**2))),
            'bias': float(np.mean(error)), 'gate_cost': circuit.gatecost().total,
            'partial_product_count': circuit.partial_product_count}

def dominates(pop, point):
    return all(x <= y for x, y in zip(pop, point)) and any(x < y for x, y in zip(pop, point))

def save(): MANIFEST.write_text(json.dumps(trials, indent=2) + '\n')

def main():
    if time.monotonic() >= deadline: return
    # Original parent columns before the new deletions; preserve repeats and constants.
    spec = importlib.util.spec_from_file_location('frozen_parent', HERE / 'parent.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    parent = mod.Candidate()
    a,b,c,d,zero,one = parent.setup()
    columns = parent._product_columns(a,b,c,d,zero,one)
    parent_layout = [[{'column': col, 'position': pos, 'node': node,
                       'kind': parent.nodes[node].kind} for pos,node in enumerate(bucket)]
                     for col,bucket in enumerate(columns)]
    (HERE / 'original_columns.json').write_text(json.dumps(parent_layout, indent=2)+'\n')
    # The packed logic evaluator computes the actual signed contribution of each
    # original slot, including separately numbered uses of the same node.
    rank_indices = np.arange(0, len(SAMPLES), 256, dtype=np.int64)[:4096]
    ids = sorted({item['node'] for col in parent_layout[2:11] for item in col})
    values = {i: np.zeros(len(rank_indices), dtype=np.uint8) for i in ids}
    for begin in range(0, len(rank_indices), 64):
        if time.monotonic() >= deadline: return
        chunk = SAMPLES[rank_indices[begin:begin+64]].tolist()
        packed = _simulate_packed_values(parent, chunk, input_width=9)
        for node in ids:
            word = packed[node]
            values[node][begin:begin+len(chunk)] = [(word >> k)&1 for k in range(len(chunk))]
    eligible = [(c,p) for c in range(3,11) for p in range(len(columns[c]))
                if columns[c][p] not in (zero,one)]
    stat = {}
    for c,p in eligible:
        v = values[columns[c][p]].astype(float) * (1<<c)
        stat[(c,p)] = (float(v.mean()), float(v.var()), int(columns[c][p]))
    (HERE / 'slot_statistics.json').write_text(json.dumps([
        {'column':c,'position':p,'mean':stat[(c,p)][0],
         'variance':stat[(c,p)][1],'node':stat[(c,p)][2]}
        for c,p in eligible],indent=2)+'\n')
    # Biased low-column, high-cone, sparse, repeated-node and contiguous seeds.
    ordered = sorted(eligible, key=lambda x: (stat[x][0]/(1+stat[x][1]**.5), -x[0]),reverse=True)
    seeds = [ordered, sorted(eligible,key=lambda x:x[0]),
             sorted(eligible,key=lambda x:abs(stat[x][0]-64)),
             sorted(eligible,key=lambda x:(stat[x][2],x[0])),
             sorted(eligible,key=lambda x:(x[0]%3,x[0])),
             sorted(eligible,key=lambda x:(x[0],x[1]%2))]
    for _ in range(7): seeds.append([tuple(map(int,x)) for x in rng.permutation(np.asarray(eligible))])
    proposed=[]; seen=set()
    for width in (1,2,3,4,5,6,8,10,12,16,20,24):
        for group in seeds:
            subset=tuple(sorted(tuple(x) for x in group[:width]))
            if subset not in seen:
                seen.add(subset); proposed.append(subset)
    # Greedy signed weighted bias compensation; coordinate descent over up to
    # eight nonconsecutive/repeated constant columns (no sampled don't-cares).
    for deletion in proposed:
        if time.monotonic() >= deadline or len(trials)>=80: break
        removed = sum(stat[p][0] for p in deletion)
        compensation=[]; residual=removed
        for _ in range(8):
            options=[(abs(residual-(1<<c)),c) for c in range(3,11)]
            best,c = min(options)
            if best >= abs(residual): break
            compensation.append((c,'ONE')); residual-=1<<c
        # Backward local deletion and beam ranking by bias, variance, number of
        # removals and estimated shared-cone savings before costly simulation.
        variance=sum(stat[p][1] for p in deletion)
        proxy=2.0*len(deletion)-.018*abs(residual)-.001*variance-.7*len(compensation)
        if len(deletion)>2 and proxy<0: continue
        tag=f'trial_{len(trials):03d}'
        directory=HERE/tag; directory.mkdir(exist_ok=True)
        path=directory/'candidate.py'; path.write_text(candidate_source(deletion,compensation))
        record={'name':tag,'seed':SEED,'deletions':deletion,
                'compensation':[{'column':c,'predicate':term} for c,term in compensation],
                'proxy':proxy,'estimated_removed_weight':removed,
                'estimated_variance':variance,'budget_seconds':1800}
        try:
            circuit=load(path)
            cost=circuit.gatecost().total
            if time.monotonic()+4 >= deadline: break
            record['screen']=metrics(circuit,np.arange(0,len(SAMPLES),256,dtype=np.int64))
            if (record['screen']['evm_db'] < -57.52 and cost < 1020
                    and time.monotonic()+12 < deadline):
                record['validation']=metrics(circuit,np.arange(0,len(SAMPLES),32,dtype=np.int64))
        except Exception as exc:
            record['error']=repr(exc)
        trials.append(record); save()
        print(json.dumps(record),flush=True)
    print('search_finished',len(trials),'remaining',deadline-time.monotonic(),flush=True)

if __name__ == '__main__': main()
