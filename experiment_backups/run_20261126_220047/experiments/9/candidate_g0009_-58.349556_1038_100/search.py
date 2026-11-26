"""Deterministic wide partial-product search; monotonic deadline persists across restarts."""
import json
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CLOCK = ROOT / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800, 'seed': 904}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
START, DEADLINE = clock['start'], clock['deadline']
def remaining():
    return DEADLINE - time.monotonic()

import importlib.util
import numpy as np
import random
import subprocess
import sys
from collections import defaultdict
SOLVER = '/home/guoliang/open_question_solver'
if SOLVER not in sys.path: sys.path.insert(0, SOLVER)
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import OUT_TOTAL
PARENT = ROOT / 'parent.py'
STIM = Path('/home/guoliang/multiplier/stimulus.npy')
TRIALS = ROOT / 'trials'
TRIALS.mkdir(exist_ok=True)
ARCHIVE = Path('/home/guoliang/multiplier/generations/pareto_archive/archive.json')

def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def inspect():
    parent = load(PARENT)
    class Inspector(parent.Candidate):
        def _compress_columns(self):
            self.original_columns = [tuple(c) for c in self._columns]
            return super()._compress_columns()
    circuit = Inspector()._build_circuit()
    return circuit, circuit.original_columns

def evaluate_fast(circuit, samples):
    # Full DAG, input-independent gate semantics, vectorized fixed-stimulus simulation.
    vals = [None] * len(circuit.nodes)
    n = len(samples)
    vals[circuit._zero] = np.zeros(n, dtype=np.uint8)
    vals[circuit._one] = np.ones(n, dtype=np.uint8)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus*9:bus*9+9]):
            vals[node] = ((samples[:, bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(circuit.nodes):
        if vals[i] is not None: continue
        ins = [vals[j] for j in node.inputs]
        if node.kind == 'NOT': vals[i] = 1 - ins[0]
        elif node.kind == 'AND': vals[i] = ins[0] & ins[1]
        elif node.kind == 'OR': vals[i] = ins[0] | ins[1]
        elif node.kind == 'XOR': vals[i] = ins[0] ^ ins[1]
        elif node.kind == 'MUX_XOR': vals[i] = ins[4] ^ ((ins[0] & ins[1]) | (ins[2] & ins[3]))
        else: raise ValueError((i,node))
    raw = np.zeros(n, dtype=np.int64)
    for col, node in enumerate(circuit.output_ids): raw += vals[node].astype(np.int64) << col
    raw -= ((raw >> 18) & 1) << 19
    return raw, vals

def evm(raw, samples):
    reference = (samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]) / 128.
    rounded = np.floor(raw / 128. + .5)
    return float(20*np.log10(np.linalg.norm(reference-rounded)/np.linalg.norm(reference)))

def source(slots, comps):
    text = PARENT.read_text()
    anchor = '        return all_columns\n\n    def _compress_columns(self):'
    block = ('        # Wide partial-product mutation: original (column, position) slots,\n'
             '        # removed in reverse position order before compression.\n'
             f'        removals = {sorted(slots)!r}\n'
             '        for col, pos in sorted(removals, reverse=True):\n'
             '            all_columns[col].pop(pos)\n')
    for col, expr in comps:
        block += f'        all_columns[{col}].append({expr})\n'
    block += '        return all_columns\n\n    def _compress_columns(self):'
    assert text.count(anchor) == 1
    return text.replace(anchor,block)

def proxy(slots, bits, base, samples, constant=0):
    residual = np.full(len(samples), constant, dtype=np.int64)
    for col, pos in slots: residual -= bits[(col,pos)].astype(np.int64) << col
    raw = base + residual
    error = np.floor(raw / 128. + .5) - (samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128.
    return float(np.mean(error**2)), float(np.mean(residual)), float(np.std(residual))

def run():
    rng = random.Random(clock['seed'])
    samples = np.load(STIM, mmap_mode='r')
    broad = np.asarray(samples[::256], dtype=np.int64)
    valid = np.asarray(samples[::32], dtype=np.int64)
    parent, columns = inspect()
    base, vals = evaluate_fast(parent,broad)
    bits = {(col,pos):vals[node] for col in range(2,11) for pos,node in enumerate(columns[col])}
    candidates = list(bits)
    baseline = evm(base,broad)
    archive = json.loads(ARCHIVE.read_text())['records']
    population = [r['objectives'] for r in archive]
    # Fixed compensation constants can be placed at any selected column, including repeats.
    constants = [sum(1<<c for c in cs) for cs in [(),(5,),(6,),(7,),(5,6),(6,7),(5,7),(4,6),(5,6,7),(6,8),(7,8),(5,8),(4,7),(4,5,7),(5,6,8)]]
    constants = sorted(set(constants))
    def score(slots):
        ranked = sorted((proxy(slots,bits,base,broad,k)[0],k) for k in constants)
        return ranked[0]
    # Seeded beam expansion plus backward removal and randomized hill-climbing.
    pool = set()
    beams = [((), 0.)]
    for size in range(1,25):
        if remaining() < 100: break
        expansions = {}
        for path,_ in beams:
            options = candidates if size < 5 else rng.sample(candidates,min(len(candidates),40))
            for item in options:
                if item in path: continue
                p = tuple(sorted((*path,item)))
                if p in expansions: continue
                metric,k = score(p)
                # Bias toward truly cheaper layouts but prioritize accuracy.
                expansions[p] = (metric + .0008 * (len(p)//5), k)
        beams = sorted(((p,v[0]) for p,v in expansions.items()),key=lambda x:x[1])[:10]
        for p,_ in beams: pool.add(p)
        if size in (3,5,8,12,16,20,24):
            print('beam',size,beams[0], 'remaining',round(remaining(),1), flush=True)
    # Contiguous, sparse, same-node repeated, weighted-bias and diverse sets.
    bycol = defaultdict(list)
    for p in candidates: bycol[p[0]].append(p)
    for k in (3,5,8,12,16,20,24):
        for offset in (2,3,4,5,6):
            arr = [p for c in range(offset,min(11,offset+5)) for p in bycol[c]]
            pool.add(tuple(sorted(arr[:k])))
        pool.add(tuple(sorted(rng.sample(candidates,k))))
    for col in range(2,11):
        grouped = defaultdict(list)
        for pos,node in enumerate(columns[col]): grouped[node].append((col,pos))
        for group in grouped.values():
            if len(group)>1: pool.add(tuple(sorted(group)))
    for _ in range(120):
        if remaining()<90: break
        p=tuple(sorted(rng.sample(candidates,rng.randint(2,24))))
        for step in range(8):
            if remaining()<90: break
            moves=[tuple(x for x in p if x!=q) for q in p]
            moves += [tuple(sorted((*p,q))) for q in rng.sample(candidates,12) if q not in p and len(p)<24]
            p=min((p,*moves),key=lambda x:score(x)[0])
        pool.add(p)
    ranked=[]
    for p in pool:
        metric,k=score(p)
        if p: ranked.append((metric-.00008*len(p),metric,p,k))
    ranked.sort()
    manifest = {'clock':clock,'parent':{'gate_cost':1038,'evm_db':-58.34955620145295,'partial_product_count':100},'original_columns':[[int(x) for x in c] for c in columns], 'baseline_broad_evm':baseline,'population':population,'trials':[]}
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    best = None
    seen = set()
    for _,metric,p,k in ranked:
        if remaining() < 85 or len(manifest['trials'])>=80: break
        if p in seen: continue
        seen.add(p)
        # Compensation output bits: constant correction selected by weighted action.
        cs = tuple(i for i in range(4,11) if (k>>i)&1)
        comps = tuple((c,'one') for c in cs)
        path = TRIALS / f'trial_{len(manifest["trials"]):03d}.py'
        path.write_text(source(p,comps))
        obj = load(path).build_circuit()
        cost = obj.gatecost().total
        bc = evm(evaluate_fast(obj,broad)[0],broad)
        trial={'source':str(path),'deletions':p,'observations':[],'compensation':comps,'seed':clock['seed'],'proxy_mse':metric,'broad_evm_db':bc,'gate_cost':cost,'partial_product_count':obj.partial_product_count}
        if bc < -57.4 and cost < 1038 and len(p)>len(comps):
            vc = evm(evaluate_fast(obj,valid)[0],valid)
            trial['validation_evm_db']=vc
            if vc < -57.59:
                trial['full_pending']=True
                # Full verification after search; prefer nondominated preliminary candidates.
                if best is None or (cost,vc,obj.partial_product_count)<(best[0],best[1],best[2]):
                    best=(cost,vc,obj.partial_product_count,str(path))
        manifest['trials'].append(trial)
        if len(manifest['trials'])%5==0:
            (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('trial',len(manifest['trials']),trial['deletions'],cost,bc,'best',best,'remain',round(remaining()),flush=True)
    manifest['preliminary_best']=best
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('SEARCH_STOP',len(manifest['trials']),best,'remaining',remaining(),flush=True)

if __name__ == '__main__':
    print(json.dumps({'remaining_seconds': remaining(), 'clock': clock}),flush=True)
    if remaining()>90: run()
