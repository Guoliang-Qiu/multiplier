"""Deterministic wide partial-product search; monotonic deadline never resets.

All scores and signals originate from the fixed external stimulus. The arithmetic
proxy ranks candidates only; every survivor is simulated as a full circuit.
"""
from __future__ import annotations
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CLOCK = HERE / 'search_clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}, indent=2) + '\n')
else:
    start = json.loads(CLOCK.read_text())['start']
deadline = start + 30 * 60
SEED = 140001
RNG = random.Random(SEED)
STIMULUS = Path('/home/guoliang/multiplier/stimulus.npy')
PARENT = HERE / 'parent.py'
MANIFEST = HERE / 'manifest.json'
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
ROOT = HERE.parents[2]
sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

def remaining():
    return deadline - time.monotonic()

def load(path):
    name = 'trial_' + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def metrics(raw, inputs):
    reference = (inputs[:, 0].astype(np.float64) * inputs[:, 1] + inputs[:, 2] * inputs[:, 3]) / 128
    error = reference - np.floor(np.asarray(raw, dtype=np.float64) / 128 + .5)
    return {'evm_db': float(20 * np.log10(np.linalg.norm(error) / np.linalg.norm(reference))),
            'mse': float(np.mean(error * error)), 'bias': float(np.mean(error))}

def emit(deletions, additions, path):
    source = PARENT.read_text()
    old = '''        # Original column 2 contains [ZERO, ONE, ZERO, ONE]. Removing its
        # two redundant ZERO slots changes compressor grouping and leaves the
        # existing ONE correction slots intact; no new compensation is needed.
        # Positions refer to the original layout and are removed backwards.
        for column, position in ((2, 2), (2, 0)):
            del all_columns[column][position]
        return all_columns'''
    assert source.count(old) == 1
    lines = ['        # Original pre-compression positions; reverse order preserves indices.']
    lines += [f'        del all_columns[{col}][{pos}]' for col, pos in sorted(deletions, reverse=True)]
    for col, expression in additions:
        lines += [f'        all_columns[{col}].append({expression})']
    lines += ['        return all_columns']
    path.write_text(source.replace(old, '\n'.join(lines)))

def main():
    if remaining() < 120:
        print('Insufficient time to search; preserving parent')
        return
    inputs = np.load(STIMULUS, mmap_mode='r')
    n = len(inputs)
    # Deterministic stratified subsets of the exact external workload.
    indices = np.linspace(0, n - 1, 2048, dtype=np.int64)
    big_indices = np.linspace(0, n - 1, 8192, dtype=np.int64)
    small = np.asarray(inputs[indices], dtype=np.int64)
    big = np.asarray(inputs[big_indices], dtype=np.int64)
    parent = load(PARENT).Candidate()
    a, b, c, d, zero, one = parent.setup()
    cols = parent._product_columns(a, b, c, d, zero, one)
    assert sum(map(len, cols)) == 98
    original = [(j, k) for j in range(2, 11) for k in range(len(cols[j]))]
    # Evaluate semantic pre-compression signals without replacing the circuit.
    observations = {p: np.empty(len(small), dtype=np.int8) for p in original}
    for offset in range(0, len(small), 64):
        batch = small[offset:offset + 64].tolist()
        values = _simulate_packed_values(parent, batch, input_width=9)
        for p in original:
            node = cols[p[0]][p[1]]
            observations[p][offset:offset + len(batch)] = [(values[node] >> j) & 1 for j in range(len(batch))]
    raw_parent = np.asarray(load(PARENT).build_circuit().simulate_many(small.tolist()), dtype=np.int64)
    norm = (small[:, 0] * small[:, 1] + small[:, 2] * small[:, 3]).astype(np.float64) / 128
    # Effective boundary distance captures threshold crossings at half-integers.
    near = (np.abs((raw_parent % 128) - 64) <= 16).astype(np.float64)
    ranked = sorted(original, key=lambda p: ((2 ** p[0]) * np.mean(observations[p]), p))
    shortlist = [p for p in ranked if p[0] <= 10]
    # Low-weight contiguous, sparse, bias-ranked and random-restart constructions.
    trial_sets = []
    seen = set()
    def offer(items):
        t = tuple(sorted(set(items)))
        if t and len(t) <= 24 and t not in seen:
            seen.add(t); trial_sets.append(t)
    for limit in (4, 5, 6, 7, 8, 9, 10):
        group = [p for p in original if p[0] <= limit and p[0] >= 3]
        for k in (2, 4, 6, 8, 12, 16, 20, 24):
            offer(group[:k]); offer(group[::2][:k]); offer(group[::-1][:k]); offer(shortlist[:k]); offer(shortlist[::3][:k])
    # Seeded greedy expansion with boundary-aware weighted residual proxy.
    for restart in range(12):
        group = [p for p in original if p[0] <= (7 + restart % 4) and p[0] >= 3]
        RNG.shuffle(group)
        chosen = []
        residual = np.zeros(len(small), dtype=np.float64)
        while len(chosen) < 24 and group and remaining() > 100:
            options = group[:min(14, len(group))]
            p = min(options, key=lambda x: np.mean((residual + (2 ** x[0]) * observations[x].astype(np.int64)) ** 2 * (1 + near)) - 5 * len(chosen))
            chosen.append(p); group.remove(p)
            residual += 2 ** p[0] * observations[p].astype(np.int64)
            if len(chosen) in (3, 5, 8, 12, 16, 20, 24):
                offer(chosen)
                # Backward deletion from a greedy set creates diverse local neighbors.
                if len(chosen) > 5:
                    offer(chosen[:-2])
    # Each trial uses at most 8 independently placed Boolean compensation slots.
    # Weighted conditional-mean actions are decomposed into nonconsecutive bits.
    def compensation(deletions):
        weighted = sum((2 ** col) * observations[col, pos].astype(np.int64) for col, pos in deletions)
        actions = []
        for scale in (0.0, .5, 1.0):
            target = int(np.median(weighted) * scale)
            bits = [j for j in range(2, 11) if target & (1 << j)]
            actions.append([(j, 'one') for j in bits[:8]])
        # Conditional stumps on retained weighted semantic slots share existing cones.
        remaining_slots = [p for p in original if p not in deletions and 3 <= p[0] <= 8 and not any(x[0] == p[0] for x in deletions)]
        correlations = sorted(remaining_slots, key=lambda p: abs(np.mean((observations[p] - np.mean(observations[p])) * (weighted - np.mean(weighted)))), reverse=True)
        for p in correlations[:2]:
            for j in (p[0], min(10, p[0] + 1)):
                actions.append([(j, f'all_columns[{p[0]}][{p[1] - sum((x[0] == p[0] and x[1] < p[1]) for x in deletions)}]')])
        return actions
    manifest = {'seed': SEED, 'start': start, 'deadline': deadline, 'parent': {'cost': 1040, 'evm_db': -58.361045012361075, 'slots': 98}, 'trials': [], 'finalists': [], 'fixed_stimulus': str(STIMULUS)}
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    archive_obj = [r['objectives'] for r in archive['records']]
    def nondominated(o):
        return o[1] < -57.6 and not any(all(q <= v + 1e-8 for q, v in zip(r, o)) for r in archive_obj)
    # Rank sets with signed slot contribution, rounding crossings, and estimated cost.
    def proxy(t):
        lost = sum(2 ** p[0] * observations[p].astype(np.int64) for p in t)
        e = np.floor((raw_parent - lost) / 128 + .5) - norm
        penalty = float(np.mean(e * e))
        crossings = float(np.mean(np.floor(raw_parent / 128 + .5) != np.floor((raw_parent - lost) / 128 + .5)))
        return penalty + .02 * crossings - .00007 * len(t) + .00000005 * np.var(lost)
    trial_sets.sort(key=proxy)
    count = 0
    best = None
    for deletions in trial_sets:
        if remaining() < 110 or count >= 80:
            break
        # Probe multiple compensation options using analytic proxy, verify only best.
        variants = compensation(deletions)
        choice = []
        best_score = float('inf')
        lost = sum(2 ** p[0] * observations[p].astype(np.int64) for p in deletions)
        for variant in variants:
            if remaining() < 110:
                break
            added = np.zeros(len(small), dtype=np.int64)
            for col, expr in variant:
                if expr == 'one':
                    added += 1 << col
                else:
                    src_col = int(expr.split('[')[1].split(']')[0]); src_pos = int(expr.split('[')[2].split(']')[0])
                    original_pos = src_pos + sum(p[0] == src_col and p[1] <= src_pos for p in deletions)
                    if (src_col, original_pos) in observations:
                        added += (1 << col) * observations[src_col, original_pos].astype(np.int64)
            error = norm - np.floor((raw_parent - lost + added) / 128 + .5)
            score = float(np.mean(error ** 2) + .0002 * len(variant) + .00001 * sum(expr != 'one' for _, expr in variant))
            if score < best_score:
                best_score = score; choice = variant
        count += 1
        path = TRIALS / f'trial_{count:03d}.py'
        emit(deletions, choice, path)
        circuit = load(path).build_circuit()
        circuit.validate()
        cost = circuit.gatecost().total
        slots = circuit.partial_product_count
        screen = metrics(circuit.simulate_many(small.tolist()), small)
        entry = {'id': count, 'source': str(path), 'deletions': deletions, 'compensation': choice, 'observations': [x for _, x in choice if x != 'one'], 'proxy': proxy(deletions), 'compensation_proxy': best_score, 'screen': screen, 'gate_cost': cost, 'partial_product_count': slots}
        if screen['evm_db'] < -57.57 and (cost < 1040 or slots < 98) and remaining() > 95:
            validation = metrics(circuit.simulate_many(big.tolist()), big)
            entry['validation'] = validation
            if validation['evm_db'] < -57.58 and remaining() > 90:
                # Full tool evaluation is authoritative; no replacement stimulus.
                result = subprocess.run([sys.executable, str(ROOT / 'eval.py'), str(path), '--stimulus-file', str(STIMULUS)], capture_output=True, text=True, timeout=min(75, max(35, remaining() - 20)))
                if result.returncode:
                    entry['eval_error'] = result.stderr[-2000:]
                else:
                    entry['full'] = json.loads(result.stdout)
                    objective = [cost, entry['full']['evm_db'], slots]
                    entry['nondominated'] = nondominated(objective)
                    if entry['nondominated']:
                        manifest['finalists'].append(count)
                        if best is None or objective[0] < best[0][0] or (objective[0] == best[0][0] and objective[1] < best[0][1]):
                            best = (objective, str(path))
        manifest['trials'].append(entry)
        MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
        if count % 10 == 0:
            print('trials', count, 'remaining', round(remaining()), 'best', best, flush=True)
    manifest['completed_trials'] = count
    manifest['remaining_at_stop'] = remaining()
    manifest['best'] = best
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print('Search finished', count, 'best', best)

if __name__ == '__main__':
    print(json.dumps({'start': start, 'deadline': deadline, 'remaining_seconds': remaining()}), flush=True)
    main()
