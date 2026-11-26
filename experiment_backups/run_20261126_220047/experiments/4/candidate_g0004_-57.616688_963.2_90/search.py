"""Deterministic bounded wide partial-product mutation; only fixed workload is used."""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/4/candidate_g0004_0002'
PARENT = EXP / 'parent.py'
SOURCE = PARENT.read_text()
STIM = ROOT / 'stimulus.npy'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import eval as evaluator
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

start = time.monotonic()
deadline = start + 30 * 60
seed = 20261125
rng = random.Random(seed)
manifest = {'start_monotonic': start, 'deadline_monotonic': deadline, 'seed': seed,
            'budget_seconds': 1800, 'max_trials': 80, 'parent': {'gate_cost': 963.2,
            'evm_db': -57.61668813404249, 'partial_product_count': 90}, 'trials': []}
rawdata = np.load(STIM, mmap_mode='r')
assert rawdata.shape[1] == 4
small = np.asarray(rawdata[::137], dtype=np.int64)
large = np.asarray(rawdata[::17], dtype=np.int64)
module = evaluator.load_module(PARENT)

class Layout(module.Candidate):
    def _compress_columns(self):
        self.original_columns = [list(x) for x in self._columns]
        return super()._compress_columns()

layout = Layout()._build_circuit()
columns = layout.original_columns
assert sum(map(len, columns)) == 90
# Record every original slot before mutation, including constants and repeated nodes.
manifest['original_columns'] = [[{'position': j, 'node': n, 'kind': layout.nodes[n].kind}
                                  for j, n in enumerate(bucket)] for bucket in columns]
slots = [(col, j, n) for col in range(4, 11) for j, n in enumerate(columns[col])]

# Packed evaluation of every original semantic slot on an external-stimulus subset.
# The library's exact truth tables are authoritative, including MUX_XOR.
def slot_values(samples):
    out = np.zeros((len(slots), len(samples)), dtype=np.uint8)
    for start_i in range(0, len(samples), 64):
        block = samples[start_i:start_i + 64]
        values = _simulate_packed_values(layout, block.tolist(), input_width=9)
        for i, (_, _, node) in enumerate(slots):
            out[i, start_i:start_i + len(block)] = [(values[node] >> k) & 1 for k in range(len(block))]
    return out

print('initializing signal table', len(small), flush=True)
sv = slot_values(small)
lsv = None
inputs = list(map(tuple, small.tolist()))
base_raw = np.asarray(layout.simulate_many(inputs), dtype=np.int64)
ref = (small[:, 0] * small[:, 1] + small[:, 2] * small[:, 3]).astype(np.float64) / 128
parent_pred = np.floor(base_raw / 128 + 0.5)
margin = (base_raw % 128).astype(np.int64)
# Exact reachable fanout proxy from the parent DAG; shared cones are charged once.
def reachable_cost(c):
    seen = set()
    def visit(n):
        if n in seen: return
        seen.add(n)
        for m in c.nodes[n].inputs: visit(m)
    for n in c.output_ids: visit(n)
    return seen
reach = reachable_cost(layout)
fanout = [0] * len(layout.nodes)
for n in reach:
    for p in layout.nodes[n].inputs: fanout[p] += 1
weights = np.array([1 << col for col, _, _ in slots], dtype=np.int64)
values = sv.astype(np.int64) * weights[:, None]
# Fast weighted-error proxy: signed bias, variance, and output rounding crossings.
def proxy(indices, correction=None):
    if not indices: return -1e5
    delta = -values[list(indices)].sum(axis=0)
    if correction is not None: delta += correction
    predicted = np.floor((base_raw + delta) / 128 + 0.5)
    e = predicted - ref
    crossing = np.count_nonzero(predicted != parent_pred) / len(predicted)
    isolated = sum(fanout[slots[i][2]] <= 1 for i in indices)
    return (len(indices) * 0.008 + isolated * 0.012
            - np.mean(e * e) * 1.8 - np.abs(delta.mean()) / 8192
            - np.std(delta) / 8192 - crossing * 0.025)

def compensation(indices):
    """Greedy rounded-error reduction using real original retained slot signals.

    Each selected Boolean term is one retained node, a shared AND/OR/XOR pair,
    or its complement, placed at any column 4..10. Selected repeated columns
    and nonconsecutive columns are allowed. No sampled don't-care assumption.
    """
    current = -values[list(indices)].sum(axis=0)
    deleted = set(indices)
    available = [i for i, (col, j, n) in enumerate(slots) if i not in deleted and n not in (layout._zero, layout._one)]
    # Prioritize similar-weight and near-boundary retained observations.
    available = sorted(available, key=lambda i: (-np.var(sv[i]), abs(slots[i][0] - 7), i))[:34]
    features = [(f'slot_{slots[i][0]}_{slots[i][1]}', f'columns[{slots[i][0]}][{slots[i][1]}]', sv[i]) for i in available]
    for i in available[:12]:
        for j in available[:12]:
            if j <= i: continue
            x, y = sv[i], sv[j]
            features.append((f'and_{i}_{j}', f'self._and(columns[{slots[i][0]}][{slots[i][1]}], columns[{slots[j][0]}][{slots[j][1]}])', x & y))
            features.append((f'or_{i}_{j}', f'self._or(columns[{slots[i][0]}][{slots[i][1]}], columns[{slots[j][0]}][{slots[j][1]}])', x | y))
    chosen = []
    def loss(delta):
        e = np.floor((base_raw + delta) / 128 + .5) - ref
        return float(np.mean(e * e))
    best = loss(current)
    for _ in range(min(8, max(0, len(indices) - 1))):
        if time.monotonic() >= deadline: break
        winner = None
        # Exhaustive coordinate search over bit weight, polarity and shared observation.
        for col in range(4, 11):
            for name, expr, v in features:
                for invert in (False, True):
                    bit = (1 - v if invert else v).astype(np.int64) * (1 << col)
                    score = loss(current + bit) + 0.00012 * (len(chosen) + 1) + (0.00008 if name.startswith(('and_', 'or_')) else 0)
                    if winner is None or score < winner[0]: winner = (score, col, name, expr, invert, bit)
        if winner is None or winner[0] >= best - 0.00002: break
        best, col, name, expr, inv, bit = winner
        current = current + bit
        chosen.append({'column': col, 'feature': name, 'expression': expr, 'invert': inv})
    return chosen, best, proxy(indices, current + values[list(indices)].sum(axis=0))

def source_for(indices, actions):
    # Expressions address the original columns; resolve all observations before
    # deleting original (column, position) pairs in reverse position order.
    lines = ['        # Wide original-slot deletion and explicit local Boolean compensation.']
    for k, action in enumerate(actions):
        lines.append(f"        observation_{k} = {action['expression']}")
        if action['invert']: lines.append(f'        observation_{k} = self._not(observation_{k})')
    by_col = {}
    for i in indices:
        col, pos, _ = slots[i]
        by_col.setdefault(col, []).append(pos)
    for col, positions in sorted(by_col.items()):
        for pos in sorted(positions, reverse=True): lines.append(f'        del columns[{col}][{pos}]')
    for k, action in enumerate(actions): lines.append(f"        columns[{action['column']}].append(observation_{k})")
    # Exact tail of current _product_columns only; all other parent methods unchanged.
    needle = '        return columns\n\ndef build_circuit():'
    assert SOURCE.count(needle) == 1
    return SOURCE.replace(needle, '\n'.join(lines) + '\n        return columns\n\ndef build_circuit():')

def evaluate_trial(indices, rank):
    if time.monotonic() >= deadline or len(manifest['trials']) >= 80: return False
    actions, loss, approx_proxy = compensation(indices)
    if time.monotonic() >= deadline: return False
    directory = EXP / f'trial_{len(manifest["trials"]):03d}'
    directory.mkdir(exist_ok=True)
    path = directory / 'candidate.py'
    path.write_text(source_for(indices, actions))
    record = {'directory': str(directory), 'deletions': [slots[i][:2] for i in indices],
              'removed_nodes': [slots[i][2] for i in indices], 'compensation': actions,
              'proxy': rank, 'compensated_proxy': approx_proxy, 'heuristic_loss': loss}
    manifest['trials'].append(record)
    try:
        candidate = evaluator.load_module(path).build_circuit()
        candidate.validate()
        cost = candidate.gatecost().total
        record['gate_cost'] = cost
        record['partial_product_count'] = candidate.partial_product_count
        if candidate.partial_product_count >= 90 or cost > 965: return False
        preds = np.asarray(candidate.simulate_many(inputs))
        e = np.floor(preds / 128 + .5) - ref
        record['screen_mse'] = float(np.mean(e * e))
        if record['screen_mse'] > 0.104: return False
        if time.monotonic() >= deadline: return False
        wide = np.asarray(candidate.simulate_many(list(map(tuple, large.tolist()))))
        r = (large[:, 0]*large[:, 1]+large[:, 2]*large[:, 3]) / 128
        record['validation_mse'] = float(np.mean((np.floor(wide/128+.5)-r)**2))
        if record['validation_mse'] > 0.1025: return False
        # A full evaluator run takes roughly 40 seconds; no new run can cross deadline.
        if deadline - time.monotonic() < 75: return False
        cmd = [sys.executable, str(ROOT / 'eval.py'), str(path), '--stimulus-file', str(STIM)]
        result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=max(1, deadline-time.monotonic()-3))
        if result.returncode: raise RuntimeError(result.stderr)
        record['full_metrics'] = json.loads(result.stdout)
        record['complete_evm_db'] = record['full_metrics']['evm_db']
        (directory / 'metrics.json').write_text(json.dumps(record, indent=2))
        print('FULL', len(manifest['trials']), cost, candidate.partial_product_count, record['complete_evm_db'], flush=True)
        return record['complete_evm_db'] < -57.6
    except Exception as exc:
        record['failure'] = repr(exc)
        print('failure', repr(exc), flush=True)
        return False

# Seeded beam expansion, stochastic restarts, and backward deletion create
# contiguous, sparse weighted, same-node repeated, bias-ranked, diverse sets.
ordered = sorted(range(len(slots)), key=lambda i: (slots[i][0], slots[i][1]))
bias_rank = sorted(range(len(slots)), key=lambda i: -abs(values[i].mean()))
repeats = [[i for i, (_, _, n) in enumerate(slots) if n == node]
           for node in set(n for _, _, n in slots)]
seeds = [tuple(ordered[k:k+2]) for k in range(len(ordered)-1)]
seeds += [tuple(x[:2]) for x in repeats if len(x) >= 2]
seeds += [tuple(sorted((bias_rank[k], bias_rank[k+1]))) for k in range(min(len(bias_rank)-1, 15))]
seeds += [tuple(sorted(rng.sample(range(len(slots)), 2))) for _ in range(65)]
beam = sorted({tuple(sorted(x)) for x in seeds}, key=proxy, reverse=True)[:40]
visited = set()
finalists = []
for width in range(2, 25):
    if time.monotonic() >= deadline or len(manifest['trials']) >= 80: break
    ranked = sorted(beam, key=proxy, reverse=True)
    for state in ranked[:max(3, 18 - width // 2)]:
        if time.monotonic() >= deadline or len(manifest['trials']) >= 80: break
        if state in visited: continue
        visited.add(state)
        if evaluate_trial(state, proxy(state)): finalists.append(manifest['trials'][-1])
    if width == 24: break
    expanded = set()
    for state in ranked[:24]:
        if time.monotonic() >= deadline: break
        candidates = [i for i in range(len(slots)) if i not in state]
        # Greedy extension plus random restart and backward deletion on wide states.
        for i in sorted(candidates, key=lambda i: proxy(tuple(sorted(state+(i,)))), reverse=True)[:6]:
            expanded.add(tuple(sorted(state + (i,))))
        for _ in range(4): expanded.add(tuple(sorted(state + (rng.choice(candidates),))))
        if len(state) > 3:
            shortened = tuple(x for x in state if x != rng.choice(state))
            for i in rng.sample([x for x in range(len(slots)) if x not in shortened], min(3, len(slots)-len(shortened))):
                if i not in state: expanded.add(tuple(sorted(shortened + (i, rng.choice(candidates)))))
    beam = sorted((x for x in expanded if len(x) == width + 1), key=proxy, reverse=True)[:45]
    if not beam: break
    print('width', width, 'trials', len(manifest['trials']), 'time', round(time.monotonic()-start, 1), flush=True)
manifest['elapsed_search_seconds'] = time.monotonic() - start
manifest['finalists'] = [x['directory'] for x in finalists]
(EXP / 'search_manifest.json').write_text(json.dumps(manifest, indent=2))
print('FINISHED', len(manifest['trials']), len(finalists), manifest['elapsed_search_seconds'], flush=True)
