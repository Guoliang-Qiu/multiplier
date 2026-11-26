"""Deterministic bounded wide deletion and local compensation search.

The first invocation persists an absolute monotonic deadline; subsequent invocations
never extend it. All trials use only the configured stimulus.
"""
import json
import os
import time
from pathlib import Path

ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/12/candidate_g0012_0005'
CLOCK = HERE / 'search_clock.json'
START = time.monotonic()
if CLOCK.exists():
    state = json.loads(CLOCK.read_text())
else:
    state = {'start': START, 'deadline': START + 30 * 60, 'pid': os.getpid(), 'seed': 120005}
    CLOCK.write_text(json.dumps(state, indent=2) + '\n')
DEADLINE = state['deadline']

import importlib.util
import sys
import numpy as np

sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import gate_cost as cost_api
import eval as eval_api

SOURCE = (HERE / 'parent.py').read_text()
STIMULUS = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
RNG = np.random.default_rng(state['seed'])
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
MANIFEST = HERE / 'manifest.json'
RECORDS = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []
ARCHIVE = [r['objectives'] for r in json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']]

def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def score(circuit, samples):
    inputs = samples.tolist()
    raw = np.asarray(circuit.simulate_many(inputs), dtype=np.float64)
    truth = (samples[:, 0]*samples[:, 1]+samples[:, 2]*samples[:, 3])/128.0
    error = truth - np.floor(raw/128.0+0.5)
    return float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(truth))), float(error.mean()), float(np.mean(error**2))

def node_values(circuit, samples):
    """Vectorized semantic node evaluation, used only for search, never in candidate."""
    n = len(samples)
    values = [None]*len(circuit.nodes)
    for j, node in enumerate(circuit.nodes):
        kind = node.kind
        if kind.startswith('IN_'):
            bus = 'ABCD'.index(kind[-1])
            ix = circuit.input_ids.index(j) % 9
            values[j] = ((samples[:, bus] >> ix) & 1).astype(np.int8)
        elif kind in ('ZERO', 'ONE'):
            values[j] = np.full(n, kind == 'ONE', dtype=np.int8)
        else:
            v = [values[i] for i in node.inputs]
            if kind == 'NOT': values[j] = 1-v[0]
            elif kind == 'AND': values[j] = v[0]&v[1]
            elif kind == 'OR': values[j] = v[0]|v[1]
            elif kind == 'XOR': values[j] = v[0]^v[1]
            elif kind == 'MUX_XOR': values[j] = v[4]^((v[0]&v[1])|(v[2]&v[3]))
            else: raise ValueError(kind)
    return values

def source_for(deletions, compensation):
    """Delete ORIGINAL positions in descending order, then append semantic bits."""
    lines = ['        # Wide mutation: original pre-compression positions, removed in reverse order.']
    observations = sorted({tuple(x) for _, op, args in compensation if op in ('COPY','NOT') for x in [args]} |
                          {tuple(x) for _, op, args in compensation if op in ('OR','AND','XOR') for x in args})
    if observations:
        lines.append('        # Capture retained semantic signals before modifying original columns.')
        for col,pos in observations:
            lines.append(f'        obs_{col}_{pos} = columns[{col}][{pos}]')
    grouped = {}
    for col, pos in deletions: grouped.setdefault(col, []).append(pos)
    for col in sorted(grouped):
        for pos in sorted(grouped[col], reverse=True):
            lines.append(f'        del columns[{col}][{pos}]')
    for col, op, args in compensation:
        ref = lambda x: f'obs_{x[0]}_{x[1]}'
        expr = {'ONE': 'one', 'ZERO': 'zero', 'COPY': ref(args) if op == 'COPY' else '',
                'NOT': f'self._not({ref(args)})' if op == 'NOT' else '',
                'INPUT': f'(a, b, c, d)[{args[0]}][{args[1]}]' if op == 'INPUT' else ''}.get(op)
        if op in ('OR','AND','XOR'):
            expr = f'self._{op.lower()}({ref(args[0])}, {ref(args[1])})'
        if not expr: raise ValueError(op)
        lines.append(f'        columns[{col}].append({expr})')
    needle = '        return columns\n\ndef build_circuit():'
    assert SOURCE.count(needle) == 1
    return SOURCE.replace(needle, '\n'.join(lines) + '\n' + needle)

def trial(deletions, compensation, expected_time=15):
    if time.monotonic()+expected_time >= DEADLINE or len(RECORDS) >= 80: return None
    idx = len(RECORDS)
    dest = TRIALS / f'trial_{idx:03d}'
    dest.mkdir(exist_ok=True)
    src = dest / 'candidate.py'
    src.write_text(source_for(deletions, compensation))
    try:
        circuit = load(src).build_circuit()
        circuit.validate()
        gate = circuit.gatecost().total
        screen = score(circuit, STIMULUS[::256].copy())
        validation = score(circuit, STIMULUS[::32].copy()) if screen[0] < -57.15 else None
        record = {'index': idx, 'deletions': deletions, 'compensation': compensation,
                  'gate_cost': gate, 'partial_product_count': circuit.partial_product_count,
                  'screen': screen, 'validation': validation, 'source': str(src),
                  'seed': state['seed'], 'time': time.monotonic()}
    except Exception as exc:
        record = {'index': idx, 'deletions': deletions, 'compensation': compensation,
                  'failure': repr(exc), 'time': time.monotonic()}
    RECORDS.append(record)
    MANIFEST.write_text(json.dumps(RECORDS, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    return record

if __name__ == '__main__':
    parent = load(HERE/'parent.py').build_circuit()
    samples = STIMULUS[::128].copy()
    values = node_values(parent, samples)
    for col, bucket in enumerate(parent._columns[:11]):
        print('COMPRESSED', col, len(bucket))
    # Inspect original layout via the same product stage, before compression.
    original = load(HERE/'parent.py').Candidate()
    a,b,c,d,z,o = original.setup()
    columns = original._product_columns(a,b,c,d,z,o)
    print('ORIGINAL', [(j,len(x)) for j,x in enumerate(columns)])
    (HERE/'original_columns.json').write_text(json.dumps([[{'position':i,'node':int(node),
          'kind':original.nodes[node].kind} for i,node in enumerate(bucket)]
          for bucket in columns],indent=2)+'\n')
    # Proxy models signed weighted slot contributions and exact Q4.7 boundaries.
    slots = [(col,pos,node) for col,bucket in enumerate(columns[:11]) for pos,node in enumerate(bucket)
             if original.nodes[node].kind not in ('ZERO','ONE')]
    vec = { (col,pos): values[node].astype(np.int64)*(1<<col)
             for col,pos,node in slots if node < len(values)}
    raw = np.asarray(parent.simulate_many(samples.tolist()),dtype=np.int64)
    truth = (samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128.0
    norm = np.linalg.norm(truth)
    def proxy(selected, addition=0):
        delta = sum((vec[x] for x in selected),np.zeros(len(samples),dtype=np.int64))
        error = truth - np.floor((raw-delta+addition)/128+0.5)
        return float(20*np.log10(np.linalg.norm(error)/norm))
    indexed = [s[:2] for s in slots if s[:2] in vec]
    # Beam expansion explores low contiguous, sparse weighted, and repeated-node
    # patterns. Stochastic restarts are seeded, with deterministic tie breaking.
    beam = [()]
    ranked = []
    for size in range(1,25):
        if time.monotonic()+60 >= DEADLINE: break
        proposals = set()
        for seed in beam:
            for x in indexed:
                if x not in seed: proposals.add(tuple(sorted(seed+(x,))))
        if size > 3:
            for _ in range(100):
                proposals.add(tuple(sorted(tuple(map(tuple, RNG.choice(indexed,size,replace=False))))))
        scored = []
        for group in sorted(proposals):
            if time.monotonic()+45 >= DEADLINE: break
            # One or two constant bits; residual weighted bias and boundary MSE
            # determine preferred correction. Larger compensation is explored
            # below through observed Boolean predictors.
            opts = [(0,()), (1<<4,((4,'ONE',()),)), (1<<5,((5,'ONE',()),)),
                    (1<<6,((6,'ONE',()),)), (3<<5,((5,'ONE',()),(6,'ONE',())))]
            choices = [(proxy(group, offset), bits) for offset,bits in opts]
            err, bits = min(choices)
            objective = err + 0.002*len(bits) - .0008*len(group)
            scored.append((objective,err,group,bits))
        scored.sort(key=lambda x:(x[0],x[2]))
        if not scored: break
        beam = [x[2] for x in scored[:10]]
        ranked.extend(scored[:12])
        if size in (1,2,3,4,6,8,12,16,20,24):
            print('SIZE',size,'proxy',[(round(x[1],4),len(x[2])) for x in scored[:3]],flush=True)
        # Broad screening of distinct high-ranking sets; respect remaining time.
        if size in (1,2,3,4,6,8,12,16,20,24):
            for _,estimate,group,bits in scored[:3]:
                if time.monotonic()+45 >= DEADLINE or len(RECORDS)>=80: break
                trial(group,bits)
    print('SEARCH END',time.monotonic()-state['start'], 'remaining', DEADLINE-time.monotonic(),flush=True)


