"""Deterministic wide pre-compression deletion search on the configured workload.

The proxy is for ranking only; all selected finalists receive standalone full verification.
"""
import importlib.util
import json
import math
import pathlib
import random
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/5/candidate_g0005_0006'
PARENT = (HERE / 'parent.py').read_text()
STIMULUS = ROOT / 'stimulus.npy'
SEED = 50624
rng = random.Random(SEED)
start = time.monotonic()
deadline = start + 30 * 60
MAX_TRIALS = 80
manifest = {'seed': SEED, 'budget_seconds': 1800, 'start_monotonic': start,
            'parent': {'gate_cost': 960.2, 'evm_db': -57.61668813404249,
                       'partial_product_count': 90}, 'trials': [], 'finalists': []}


def remaining():
    return deadline - time.monotonic()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parent = load(HERE / 'parent.py', 'wide_parent')
probe = parent.Candidate()
a, b, c, d, zero, one = probe.setup()
columns = probe._product_columns(a, b, c, d, zero, one)
assert sum(map(len, columns)) == 90
samples = np.load(STIMULUS, mmap_mode='r')
# Deterministic spaced subsets: no synthetic stimulus replaces the fixed workload.
screen_idx = np.arange(0, len(samples), 128, dtype=np.int64)
validation_idx = np.arange(0, len(samples), 32, dtype=np.int64)
subset = samples[screen_idx]
n = len(subset)
values = [None] * len(probe.nodes)
values[zero] = np.zeros(n, dtype=np.bool_)
values[one] = np.ones(n, dtype=np.bool_)
for busno, bus in enumerate((a, b, c, d)):
    for bit, node in enumerate(bus):
        values[node] = ((subset[:, busno] >> bit) & 1).astype(np.bool_)
for i, node in enumerate(probe.nodes):
    if values[i] is not None:
        continue
    op = node.kind
    v = [values[j] for j in node.inputs]
    if op == 'AND': values[i] = v[0] & v[1]
    elif op == 'OR': values[i] = v[0] | v[1]
    elif op == 'XOR': values[i] = v[0] ^ v[1]
    elif op == 'NOT': values[i] = ~v[0]
    elif op == 'MUX_XOR': values[i] = v[4] ^ ((v[0] & v[1]) | (v[2] & v[3]))
    else: raise ValueError((i, op))
slots = [(k, i) for k in range(4, 11) for i, v in enumerate(columns[k]) if v != one]
weights = {(k, i): 1 << k for k, i in slots}
vec = {(k, i): values[columns[k][i]].astype(np.int16) for k, i in slots}
reference = (subset[:, 0].astype(np.int64) * subset[:, 1] +
             subset[:, 2].astype(np.int64) * subset[:, 3]).astype(np.int64)
# Parent sampled outputs form an anchor; local weighted differences are only a proxy.
anchor = np.asarray(probe._build_circuit().simulate_many(subset.tolist()), dtype=np.int64)

def proxy(deletions, comp):
    delta = np.zeros(n, dtype=np.int32)
    for slot in deletions:
        delta -= weights[slot] * vec[slot]
    for column, signal in comp:
        if signal == 'ONE': term = np.ones(n, dtype=np.int16)
        elif isinstance(signal, tuple) and isinstance(signal[0], str):
            op, members = signal
            bits = [vec[x].astype(np.bool_) for x in members]
            term = bits[0]
            for bit in bits[1:]:
                if op == 'OR': term = term | bit
                elif op == 'AND': term = term & bit
                elif op == 'XOR': term = term ^ bit
            term = term.astype(np.int16)
        else: term = vec[signal]
        delta += (1 << column) * term
    rounded = np.floor_divide(anchor + delta + 64, 128)
    e = reference / 128. - rounded
    # Crossings are explicitly measured in the proxy, as are bias and dispersion.
    crossings = np.count_nonzero(np.floor_divide(anchor + 64, 128) != rounded) / n
    bias = float(np.mean(e)); variance = float(np.var(e))
    estimate = math.sqrt(float(np.mean(e * e)))
    saving = len(deletions) * 5 - len(comp) * 5
    return estimate + .0007 * len(comp) - .00012 * saving + .0001 * crossings, {
        'estimated_rmse': estimate, 'bias': bias, 'variance': variance,
        'boundary_crossing_rate': crossings, 'rough_cone_savings': saving}


def expression(slot):
    k, ix = slot
    return f'columns[{k}][{ix}]'


def source(deletions, comp):
    # Capture observation IDs before deleting anything, then delete the ORIGINAL
    # (column, position) coordinates in reverse order for each column.
    ordered = sorted(deletions)
    lines = ['        # Wide local partial-product deletion and compensation.']
    used = sorted({s for _, signal in comp if signal != 'ONE' for s in (
        signal[1] if isinstance(signal, tuple) and isinstance(signal[0], str) else (signal,))})
    for slot in used:
        lines.append(f'        observation_{slot[0]}_{slot[1]} = {expression(slot)}')
    for col, ix in sorted(ordered, reverse=True):
        lines.append(f'        del columns[{col}][{ix}]')
    for col, signal in comp:
        if signal == 'ONE': expr = 'one'
        elif isinstance(signal, tuple) and isinstance(signal[0], str):
            op, members = signal
            expr = f'self._{op.lower()}(' + f'observation_{members[0][0]}_{members[0][1]}, observation_{members[1][0]}_{members[1][1]}' + ')'
            for member in members[2:]:
                expr = f'self._{op.lower()}({expr}, observation_{member[0]}_{member[1]})'
        else: expr = f'observation_{signal[0]}_{signal[1]}'
        lines.append(f'        columns[{col}].append({expr})')
    lines.append('        return columns')
    target = '        return columns\n\ndef build_circuit():'
    assert PARENT.count(target) == 1
    return PARENT.replace(target, '\n'.join(lines) + '\n\ndef build_circuit():')


def score_subset(candidate, inds):
    circuit = candidate.build_circuit()
    subset = samples[inds].astype(np.int64)
    raw = np.asarray(circuit.simulate_many(subset.tolist()), dtype=np.float64)
    ref = (subset[:, 0]*subset[:, 1] + subset[:, 2]*subset[:, 3]).astype(np.float64) / 128
    e = ref - np.floor(raw / 128 + .5)
    evm = float(20 * np.log10(np.linalg.norm(e) / np.linalg.norm(ref)))
    return {'gate_cost': circuit.gatecost().total,
            'partial_product_count': circuit.partial_product_count,
            'evm_db': evm, 'rmse': float(np.sqrt(np.mean(e*e)))}


def save_manifest():
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')


def evaluate_trial(deletions, comp, label):
    if len(manifest['trials']) >= MAX_TRIALS or remaining() < 110:
        return None
    idx = len(manifest['trials'])
    directory = HERE / 'trials' / f'{idx:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'candidate.py'
    path.write_text(source(deletions, comp))
    _, detail = proxy(deletions, comp)
    record = {'trial': idx, 'label': label, 'deletions': sorted(deletions),
              'compensation': repr(comp), 'proxy': detail, 'source': str(path)}
    try:
        module = load(path, f'wide_trial_{idx}')
        record['screen'] = score_subset(module, screen_idx)
        if record['screen']['evm_db'] < -57.40 and remaining() > 100:
            record['validation'] = score_subset(module, validation_idx)
    except Exception as exc:
        record['failure'] = repr(exc)
    manifest['trials'].append(record)
    save_manifest()
    print(json.dumps(record), flush=True)
    return record


# Greedy expansions, backward trimming, randomized restarts and a small beam.
# The low bit columns are favored because their weighted residual and rounding
# crossings are often less costly, while 8-10 receive deliberately diverse tests.
pool = sorted(slots, key=lambda s: (weights[s] * float(vec[s].mean()), s))
sets = [tuple()]
for width in (1, 2, 3, 4, 6, 8, 12, 16, 20, 24):
    if remaining() < 130: break
    candidates = set()
    for base in sets[-6:] + [tuple()]:
        for extra in pool[:25]:
            expanded = set(base)
            expanded.add(extra)
            while len(expanded) < width:
                choices = [s for s in pool if s not in expanded]
                if not choices: break
                s = min(choices[:40], key=lambda x: proxy(expanded | {x}, [])[0])
                expanded.add(s)
            if len(expanded) == width:
                candidates.add(tuple(sorted(expanded)))
    for restart in range(25):
        if remaining() < 130: break
        sample = tuple(sorted(rng.sample(pool[:min(len(pool), 25 + width * 2)], width)))
        candidates.add(sample)
    ranked = sorted(candidates, key=lambda x: proxy(x, [])[0])
    sets.extend(ranked[:4])
    diverse = [tuple(sorted(rng.sample(slots, width))) for _ in range(2)]
    for ds in ranked[:3] + diverse:
        if remaining() < 110 or len(manifest['trials']) >= MAX_TRIALS: break
        deleted = set(ds)
        # Observe retained and removed original pre-compression semantic signals;
        # no sampled absence is ever construed as a Boolean don't-care.
        options = [([], 'bare'), ([(6, 'ONE')], 'rounding_one')]
        for k in sorted({s[0] for s in ds}):
            same = [s for s in ds if s[0] == k]
            if len(same) >= 2:
                options.append(([(k, ('OR', tuple(same[:min(4, len(same))])))], 'shared_or'))
                options.append(([(k, ('XOR', tuple(same[:2])))], 'shared_xor'))
        if len(ds) >= 4:
            picked = sorted(ds, key=lambda x: weights[x])[:4]
            options.append(([(s[0], s) for s in picked], 'retained_observation'))
        # Coordinate-descent selection of compensation actions on actual rounded
        # proxy error; actions may be placed in nonconsecutive columns.
        actions = [(k, 'ONE') for k in (4, 5, 6, 7)]
        actions += [(k, s) for s in ds[:8] for k in (s[0], min(10, s[0]+1))]
        cur = []
        for iteration in range(3):
            if remaining() < 110: break
            best = min(actions, key=lambda action: proxy(ds, cur + [action])[0])
            if proxy(ds, cur + [best])[0] >= proxy(ds, cur)[0]: break
            cur.append(best)
        options.append((cur, 'coordinate_descent'))
        options = sorted(options, key=lambda p: proxy(ds, p[0])[0])
        for comp, label in options[:2]:
            if len(comp) > 8: continue
            evaluate_trial(ds, comp, f'width_{width}_{label}')
    if len(manifest['trials']) >= MAX_TRIALS: break

# Finalization follows search: only completed shortlists undergo full evaluation.
manifest['search_elapsed_seconds'] = time.monotonic() - start
manifest['search_budget_remaining_seconds'] = remaining()
survivors = [t for t in manifest['trials'] if 'validation' in t and
             t['validation']['evm_db'] < -57.56 and
             t['validation']['partial_product_count'] < 90]
survivors.sort(key=lambda t: (t['validation']['gate_cost'], t['validation']['evm_db']))
for t in survivors[:3]:
    path = pathlib.Path(t['source'])
    gc = subprocess.run([sys.executable, str(ROOT/'gate_cost.py'), str(path)],
                        capture_output=True, text=True, check=True)
    ev = subprocess.run([sys.executable, str(ROOT/'eval.py'), str(path),
                         '--stimulus-file', str(STIMULUS)],
                        capture_output=True, text=True, check=True)
    t['complete'] = {'cost': json.loads(gc.stdout), 'evaluation': json.loads(ev.stdout)}
    manifest['finalists'].append(t['trial'])
    save_manifest()
save_manifest()
print('SEARCH_COMPLETE', json.dumps({'trials': len(manifest['trials']),
      'finalists': manifest['finalists'], 'elapsed': time.monotonic()-start}), flush=True)
