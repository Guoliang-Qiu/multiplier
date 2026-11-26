"""Deterministic bounded wide deletion search using only the configured stimulus."""
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}, indent=2) + '\n')
clock = json.loads(CLOCK.read_text())
start, deadline = clock['start'], clock['deadline']
def remaining():
    return deadline - time.monotonic()
def check_deadline():
    return remaining() > 0
PARENT = (HERE / 'parent.py').read_text()
PREFIX, SUFFIX = PARENT.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
SUFFIX = SUFFIX[SUFFIX.index('\ndef build_circuit():'):]
SOURCE = HERE / 'trials'
SOURCE.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import eval as evaluator
SAMPLES = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
SEED = 70117
RNG = random.Random(SEED)
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']
OBJECTIVES = [r['objectives'] for r in ARCHIVE]
MANIFEST = HERE / 'manifest.json'

def render(deletions, compensation=()):
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Remove original slots and add explicit weighted local compensation."""',
             '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for col, pos in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col, expression in compensation:
        lines.append(f'        columns[{col}].append({expression})')
    lines.append('        return columns')
    return PREFIX + '\n'.join(lines) + '\n' + SUFFIX

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def score(circuit, indices):
    samples = np.asarray(SAMPLES[indices], dtype=np.int64)
    reference = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]) / 128
    raw = np.asarray(circuit.simulate_many(samples.tolist()), dtype=np.float64)
    output = np.floor(raw / 128 + .5)
    evm = 20 * math.log10(np.linalg.norm(reference - output) / np.linalg.norm(reference))
    return {'evm_db': evm, 'mse': float(np.mean((reference-output)**2)), 'bias': float(np.mean(reference-output)), 'cases': len(samples)}

def dominant(vec):
    return any(all(a <= b for a, b in zip(v, vec)) and any(a < b for a, b in zip(v, vec)) for v in OBJECTIVES)

def main():
    if not check_deadline():
        print('Search deadline elapsed; no new trials.')
        return
    parent = load(HERE / 'parent.py', 'frozen_parent').build_circuit()
    parent_cost = parent.gatecost().total
    broad = np.arange(0, len(SAMPLES), 256, dtype=np.int64)
    validation = np.arange(0, len(SAMPLES), 32, dtype=np.int64)
    base = score(parent, broad)
    mod = load(HERE / 'parent.py', 'parent_slots')
    class Inspect(mod.Candidate):
        def _compress_columns(self):
            self.original = [bucket[:] for bucket in self._columns]
            super()._compress_columns()
    inspected = Inspect()._build_circuit()
    slots = [(col, p) for col in range(4, 11) for p, node in enumerate(inspected.original[col])
             if inspected.nodes[node].kind not in ('ZERO', 'ONE')]
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    packed = np.zeros((len(slots), len(broad)), dtype=np.uint8)
    for offset in range(0, len(broad), 64):
        if not check_deadline():break
        ss = np.asarray(SAMPLES[broad[offset:offset+64]], dtype=np.int64).tolist()
        vals = _simulate_packed_values(inspected, ss, input_width=9)
        for j, (col, p) in enumerate(slots):
            mask = vals[inspected.original[col][p]]
            packed[j, offset:offset+len(ss)] = [(mask >> k) & 1 for k in range(len(ss))]
    reference = np.asarray(SAMPLES[broad], dtype=np.int64)
    truth = reference[:, 0]*reference[:, 1]+reference[:, 2]*reference[:, 3]
    base_round = np.floor(np.asarray(parent.simulate_many(reference.tolist()))/128 + .5)
    baseline_error = truth/128 - base_round
    contributions = packed.astype(np.float64) * np.array([2**c for c,p in slots])[:,None] / 128
    ranking = []
    for j, (col,p) in enumerate(slots):
        x = contributions[j]
        change = np.floor((truth - x*128)/128 + .5) - np.floor(truth/128 + .5)
        pressure = np.mean(2*baseline_error*(-change) + change*change)
        ranking.append((float(pressure), col, p, j))
    ranking.sort()
    (HERE / 'slot_ranking.json').write_text(json.dumps([{'slot':[c,p], 'mean':float(contributions[j].mean()), 'variance':float(contributions[j].var()), 'boundary_proxy':float(z)} for z,c,p,j in ranking], indent=2)+'\n')
    manifest = {'seed': SEED, 'clock': clock, 'parent': {'gate_cost':parent_cost,'partial_product_count':parent.partial_product_count,'broad':base,'full_evm_db':-58.291617784559755}, 'slots':len(slots), 'trials':[], 'best':None}
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    index = {s:j for j,s in enumerate(slots)}
    tried = set()
    best_objective = None
    best_path = None
    seeds = []
    ranked = [(c,p) for _,c,p,_ in ranking]
    for n in (2, 4, 6, 8, 10, 12, 16, 20, 24):
        seeds.append(tuple(ranked[:n]))
        for low in (4,5,6,7,8):
            seeds.append(tuple(s for s in slots if low <= s[0] <= min(low+2,10))[:n])
        seeds.append(tuple(ranked[k] for k in range(0,min(2*n,len(ranked)),2))[:n])
        seeds.append(tuple(s for s in slots if s[1] % 2 == n % 2 and s[0] <= 8)[:n])
        seeds.append(tuple(RNG.sample(slots, min(n,len(slots)))))
    seeds += [tuple(ranked[:k]) for k in range(1,25)]
    pending = list(seeds)
    while pending and len(manifest['trials']) < 80 and check_deadline():
        deletion = tuple(sorted(set(pending.pop(0))))
        if not deletion or len(deletion)>24 or deletion in tried:continue
        tried.add(deletion)
        residual = contributions[[index[s] for s in deletion]].sum(axis=0)
        candidates = [(), ((5,'one'),), ((6,'one'),), ((7,'one'),),
                      ((4,'one'),(6,'one')), ((5,'one'),(7,'one'))]
        proxied = []
        for compensation in candidates:
            if not check_deadline():break
            correction = sum(2**c/128 for c,_ in compensation)
            predicted = np.floor((truth - 128*residual + 128*correction)/128+.5)
            predicted_error = truth/128 - predicted
            proxy = float(np.mean(predicted_error**2) + .00002*len(compensation) - .000005*len(deletion))
            proxied.append((proxy,compensation))
        if not proxied:break
        proxied.sort()
        for proxy,compensation in proxied[:2]:
            if not check_deadline() or remaining()<75 or len(manifest['trials'])>=80:break
            number = len(manifest['trials'])
            path = SOURCE / f'trial_{number:03d}.py'
            path.write_text(render(deletion,compensation))
            try:
                circuit = load(path, f'trial_{number}').build_circuit()
                cost = circuit.gatecost().total
                short = score(circuit,broad)
                record = {'source':str(path),'deletions':deletion,'compensation':compensation,
                          'proxy':proxy,'broad':short,'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
                if short['evm_db'] < -57.48 and (cost < parent_cost or circuit.partial_product_count < parent.partial_product_count):
                    valid = score(circuit,validation)
                    record['validation']=valid
                    if valid['evm_db'] < -57.56 and remaining()>65:
                        performance = evaluator.evaluate(load(path,f'final_{number}'),ROOT/'stimulus.npy')
                        record['full']=performance
                        obj = [cost,performance['evm_db'],circuit.partial_product_count]
                        record['objectives']=obj
                        if performance['evm_db'] < -57.6 and not dominant(obj) and (best_objective is None or (obj[0]+2*obj[2],obj[1]) < (best_objective[0]+2*best_objective[2],best_objective[1])):
                            best_objective = obj
                            best_path = path
                            manifest['best']=record
                            if len(deletion)<24:
                                pending[:0] = [tuple(list(deletion)+[s]) for s in ranked[:20] if s not in deletion]
                            if len(deletion)>2:
                                pending[:0] = [tuple(s for s in deletion if s!=drop) for drop in deletion[-5:]]
                manifest['trials'].append(record)
                MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
                print(number,len(deletion),compensation,cost,round(short['evm_db'],4),record.get('full',{}).get('evm_db'),flush=True)
            except Exception as exc:
                manifest['trials'].append({'source':str(path),'error':repr(exc),'deletions':deletion})
                MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
        if remaining()<75:break
    manifest['stopped_at']=time.monotonic()
    manifest['remaining_seconds']=remaining()
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    print('best',best_path,best_objective,'trials',len(manifest['trials']),'remaining',remaining())

if __name__ == '__main__':
    main()
