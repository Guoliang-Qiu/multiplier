"""Deterministic bounded wide-slot deletion search on the fixed external stimulus."""
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/13/candidate_g0013_0001'
PARENT = EXP / 'parent.py'
DEADLINE = json.loads((EXP / 'deadline.json').read_text())
STOP = DEADLINE['deadline']
SEED = 130001
RNG = random.Random(SEED)
DATA = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
SOURCE = PARENT.read_text()
ANCHOR = '        return all_columns\n\n    def _compress_columns(self):'
assert SOURCE.count(ANCHOR) == 1
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']
POP = [tuple(r['objectives']) for r in ARCHIVE]
for p in sorted((ROOT / 'generations').glob('*/candidate_*.json')):
    if p.parent.name.isdigit():
        try:
            obj = json.loads(p.read_text()).get('objectives')
            if obj and len(obj) == 3:
                POP.append(tuple(obj))
        except (ValueError, OSError):
            pass


def load(path):
    name = 'trial_' + str(abs(hash(str(path))))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_source(deletions, compensation):
    # Positions are always those of the original layout, prior to any deletion.
    ds = sorted(deletions, reverse=True)
    snippet = '        # Wide mutation: original column/position pairs, removed in reverse order.\n'
    snippet += '        for column, position in ' + repr(tuple(ds)) + ':\n'
    snippet += '            del all_columns[column][position]\n'
    for col, obs in compensation:
        if obs == 'ONE':
            node = 'one'
        elif obs == 'ZERO':
            node = 'zero'
        else:
            column, pos = obs
            node = 'original_observations[' + repr((column, pos)) + ']'
        snippet += f'        all_columns[{col}].append({node})\n'
    if any(obs not in ('ONE', 'ZERO') for col, obs in compensation):
        snippet = ('        original_observations = {' + ', '.join(
            f'{repr(k)}: all_columns[{k[0]}][{k[1]}]'
            for k in sorted({obs for _, obs in compensation if isinstance(obs, tuple)})) + '}\n' + snippet)
    return SOURCE.replace(ANCHOR, snippet + ANCHOR)


def measure(circ, indices):
    samples = DATA[indices].tolist()
    raw = np.asarray(circ.simulate_many(samples), dtype=np.int64)
    arr = np.asarray(samples, dtype=np.int64)
    reference = arr[:, 0]*arr[:, 1] + arr[:, 2]*arr[:, 3]
    delta = reference/128 - np.floor(raw/128+0.5)
    return float(np.mean(delta**2)), float(np.mean(delta)), raw


def dominated(v):
    return any(all(x <= y + 1e-9 for x, y in zip(p, v)) and any(x < y-1e-9 for x, y in zip(p, v)) for p in POP)


def run():
    manifest = {'seed': SEED, 'start': DEADLINE['start'], 'deadline': STOP, 'stimulus': str(ROOT/'stimulus.npy'), 'population_size': len(POP), 'trials': [], 'finalists': []}
    parent = load(PARENT).Candidate()
    a,b,c,d,z,o = parent.setup()
    columns = parent._product_columns(a,b,c,d,z,o)
    original_slots = {(col,pos): node for col in range(11) for pos,node in enumerate(columns[col])}
    layout = [{'column': col, 'nodes': [str(parent.nodes[n].kind) for n in columns[col]], 'ids': columns[col]} for col in range(11)]
    (EXP/'original_columns.json').write_text(json.dumps(layout, indent=2)+'\n')
    baseline = parent._build_circuit() if False else load(PARENT).build_circuit()
    cost0 = baseline.gatecost().total
    small = np.arange(0,len(DATA),257,dtype=np.int64)[:4096]
    medium = np.arange(0,len(DATA),31,dtype=np.int64)[:32768]
    mse0, bias0, raw0 = measure(baseline,small)
    manifest['parent'] = {'cost':cost0, 'slots':baseline.partial_product_count, 'screen_mse':mse0, 'screen_bias':bias0}
    # Estimate every original slot's weighted signed contribution on the fixed workload.
    # Reuse the actual existing input/semantic DAG to observe nodes; no sampled dont-care claims.
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    observations = {key: [] for key in original_slots}
    inputs = DATA[small].tolist()
    for start in range(0,len(inputs),64):
        chunk = inputs[start:start+64]
        vals = _simulate_packed_values(parent,chunk,input_width=9)
        for key,node in original_slots.items():
            packed = vals[node]
            observations[key].extend((packed>>j)&1 for j in range(len(chunk)))
    ranked = []
    for key,vals in observations.items():
        col,pos = key
        v = np.asarray(vals,dtype=np.float64)
        if parent.nodes[original_slots[key]].kind == 'ZERO':
            continue
        weight = 2**col
        mean = float(v.mean())*weight
        variance = float(v.var())*weight*weight
        # Low weights rarely cross the Q4.7 rounding boundary; favor actual cone savings.
        ranked.append((key, mean, variance))
    ranked.sort(key=lambda entry: (entry[0][0], entry[0][1]))
    manifest['slot_estimates'] = [{'slot': k,'signed_mean':m,'weighted_variance':v} for k,m,v in ranked]
    pool = [k for k,m,v in ranked if 3 <= k[0] <= 10]
    # Complete tested source remains in an isolated trial directory.
    tested = set()
    best = None
    def trial(ds, compensation=()):
        nonlocal best
        if time.monotonic() >= STOP-60 or len(manifest['trials']) >= 80:
            return None
        ds = tuple(sorted(set(ds)))
        compensation = tuple(compensation)
        key = (ds,compensation)
        if not ds or len(ds)>24 or len(compensation)>8 or key in tested:
            return None
        tested.add(key)
        number = len(manifest['trials'])
        folder = EXP / ('trial_%03d' % number)
        folder.mkdir(exist_ok=True)
        path = folder / 'candidate.py'
        path.write_text(build_source(ds,compensation))
        record = {'trial':number,'deletions':ds,'compensation':compensation,'seed':SEED,'proxy':None}
        try:
            circuit = load(path).build_circuit()
            cost = circuit.gatecost().total
            mse,bias,raw = measure(circuit,small)
            crossings = float(np.mean(raw != raw0))
            # Weighted cost, residual rounded error and slot count are joint priorities.
            proxy = (mse/mse0)*100 + 0.065*(cost-cost0) + 0.12*(circuit.partial_product_count-baseline.partial_product_count) + 2*crossings
            record.update(cost=cost,slots=circuit.partial_product_count,screen_mse=mse,screen_bias=bias,rounding_crossings=crossings,proxy=proxy)
            if cost < cost0 + 2 and mse < mse0*1.22 and time.monotonic()<STOP-90:
                vmse,vbias,_ = measure(circuit,medium)
                record.update(validation_mse=vmse,validation_bias=vbias)
                if vmse < mse0*1.14 and (best is None or proxy < best['proxy']+1):
                    # Complete official eval only on a promising, budget-safe finalist.
                    if time.monotonic() < STOP-90:
                        full = subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(80,max(20,STOP-time.monotonic()-10)))
                        if full.returncode == 0:
                            record['full_eval'] = json.loads(full.stdout)
                            gate = subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,timeout=20,check=True)
                            record['gate_cost_verification'] = json.loads(gate.stdout)
                            v = (cost, record['full_eval']['evm_db'], circuit.partial_product_count)
                            record['dominated'] = dominated(v)
                            if v[1] < -57.6 and not record['dominated'] and (best is None or proxy < best['proxy']):
                                best = {'path':str(path),'objectives':v,'proxy':proxy,'deletions':ds,'compensation':compensation}
                                manifest['finalists'].append(record.copy())
                        else:
                            record['eval_error'] = full.stderr[-1200:]
        except Exception as exc:
            record['error'] = repr(exc)
        manifest['trials'].append(record)
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return record
    # Seeded greedy expansion with bias-ranked and diverse contiguous/sparse initial groups.
    chosen = []
    for size in (1,2,3,4,6,8,10,12,16,20,24):
        if time.monotonic() >= STOP-90: break
        proposals = []
        for col in range(3,11):
            keys = [k for k in pool if k[0]==col]
            proposals.append(tuple((chosen + keys[:max(1,min(size//2,len(keys)))])[:size]))
        proposals += [tuple(pool[:size]),tuple(pool[-size:]),tuple(pool[::max(1,len(pool)//size)][:size])]
        for j in range(5):
            diverse = list(chosen)
            RNG.shuffle(pool)
            diverse.extend(pool[:max(0,size-len(diverse))])
            proposals.append(tuple(diverse[:size]))
        results = []
        for ds in proposals:
            if time.monotonic() >= STOP-90: break
            r = trial(ds)
            if r is not None and 'proxy' in r and r['proxy'] is not None:
                results.append(r)
        if results:
            results.sort(key=lambda r:r['proxy'])
            chosen = list(results[0]['deletions'])
        # Backward deletion, constant compensation, and retained semantic-bit reuse.
        if chosen and time.monotonic() < STOP-90:
            trial(chosen[:-1]); trial(chosen,((7,'ONE'),))
            trial(chosen,((8,'ONE'),))
            for obs in [k for k in chosen if k[0]>=6][:2]:
                trial(chosen,((obs[0],obs),))
        if len(manifest['trials'])>=80: break
    manifest['selected'] = best
    manifest['elapsed_search_seconds'] = time.monotonic()-DEADLINE['start']
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'trials':len(manifest['trials']),'best':best,'elapsed':manifest['elapsed_search_seconds']}))

if __name__ == '__main__':
    run()
