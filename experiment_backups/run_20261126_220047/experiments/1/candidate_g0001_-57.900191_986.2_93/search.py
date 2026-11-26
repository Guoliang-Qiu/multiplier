"""Deterministic fixed-stimulus, deadline-bounded wide slot mutation search.

Only generates construction-time deletions and local precompression compensation.
All screening uses samples from the configured external stimulus; complete evaluation
uses the authoritative workspace gate_cost.py and eval.py entry points.
"""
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
EXP = ROOT / 'experiments/1/candidate_g0001_0005'
PARENT = EXP / 'parent.py'
STIM = ROOT / 'stimulus.npy'
sys.path.insert(0, '/home/guoliang/open_question_solver')
SEED = 27051
rng = random.Random(SEED)
start = time.monotonic()
deadline = start + 30 * 60
CAP = 25
SOURCE = PARENT.read_text()
PREFIX = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
SUFFIX = SOURCE[SOURCE.index('\ndef build_circuit():'):]
archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
population = [r['objectives'] for r in archive['records']]
parent_objectives = [986.2, -57.90019115841574, 93]
samples = np.load(STIM, mmap_mode='r')
ref_denom = None


def module_at(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def score(circuit, batch):
    raw = np.asarray(circuit.simulate_many(batch.tolist()), dtype=np.int64)
    exact = batch[:, 0] * batch[:, 1] + batch[:, 2] * batch[:, 3]
    err = exact - ((raw + 64) // 128) * 128
    return float(10 * np.log10(np.dot(err.astype(np.float64), err.astype(np.float64)) /
                                np.dot(exact.astype(np.float64), exact.astype(np.float64))))


def evaluate_signal(circ, batch):
    """Offline deterministic SIMD-like Boolean observation evaluation, no DAG rewrite."""
    vals = [None] * len(circ.nodes)
    for n, kind in enumerate(('IN_A', 'IN_B', 'IN_C', 'IN_D')):
        for bit, node in enumerate(circ.input_ids[n * 9:(n + 1) * 9]):
            vals[node] = ((batch[:, n] >> bit) & 1).astype(np.int16)
    ones = np.ones(len(batch), dtype=np.int16)
    zeros = np.zeros(len(batch), dtype=np.int16)
    for i, node in enumerate(circ.nodes):
        if vals[i] is not None:
            continue
        k = node.kind
        if k == 'ZERO': vals[i] = zeros
        elif k == 'ONE': vals[i] = ones
        else:
            v = [vals[x] for x in node.inputs]
            if k == 'AND': vals[i] = v[0] & v[1]
            elif k == 'OR': vals[i] = v[0] | v[1]
            elif k == 'XOR': vals[i] = v[0] ^ v[1]
            elif k == 'NOT': vals[i] = 1 - v[0]
            elif k == 'MUX_XOR': vals[i] = v[4] ^ ((v[0] & v[1]) | (v[2] & v[3]))
            else: raise ValueError(k)
    return vals


def source_for(deletions, compensation):
    ds = sorted(set(deletions) | {(4, 0), (4, 2), (4, 3)})
    cs = [(4, 3, 4, False), (4, 0, 5, False)] + sorted(compensation)
    text = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Remove original column slots; reuse retained semantic signals for
        bounded weighted compensation before the original compressor. No
        arithmetic compression or output synthesis occurs in this stage.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        originals = [row[:] for row in columns]
        deletions = ''' + repr(ds) + '''
        for col, position in sorted(deletions, reverse=True):
            del columns[col][position]
        # Prefix correction preserves original compressor ordering of retained slots.
        insertions = {}
        for src_col, src_position, dst_col, inverted in ''' + repr(cs) + ''':
            observation = originals[src_col][src_position]
            insertions.setdefault(dst_col, []).append(self._not(observation) if inverted else observation)
        for col in insertions:
            columns[col][:0] = insertions[col]
        return columns
'''
    return PREFIX + text + SUFFIX


def dominance(obj):
    return any(all(a <= b + 1e-9 for a, b in zip(p, obj)) and
               any(a < b - 1e-9 for a, b in zip(p, obj)) for p in population)


def run_tool(tool, path, timeout):
    cmd = [sys.executable, str(ROOT / tool), str(path)]
    if tool == 'eval.py': cmd += ['--stimulus-file', str(STIM)]
    return json.loads(subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True,
                                     text=True, timeout=timeout).stdout)


def manifest():
    (EXP / 'manifest.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')


# Snapshot original pre-compression positions explicitly, never inferred from compressed DAG.
parent = module_at(PARENT).Candidate()
a, b, c, d, zero, one = parent.setup()
columns = parent._product_columns_before_compensation(a, b, c, d, zero, one)
original = [row[:] for row in columns]
original_slots = sum(map(len, original))
parent_actual = parent._product_columns(a, b, c, d, zero, one)
assert sum(map(len, parent_actual)) == 93
batch_small = np.asarray(samples[np.linspace(0, len(samples) - 1, 4096, dtype=np.int64)])
batch_large = np.asarray(samples[np.linspace(0, len(samples) - 1, 24576, dtype=np.int64)])
batch_proxy = batch_small[::8]
values = evaluate_signal(parent, batch_proxy)
slots = [(col, pos) for col in range(4, 11) for pos in range(len(original[col]))
         if (col, pos) not in {(4, 0), (4, 2), (4, 3)}]
contrib = {slot: values[original[slot[0]][slot[1]]].astype(np.float64) * (2. ** slot[0])
           for slot in slots}
# Original parent differs from "before compensation"; compare proxy to the same
# parent's original deletion/compensation arithmetic layout.
base_weight = np.zeros(len(batch_proxy), dtype=np.float64)
for col, row in enumerate(parent_actual):
    for node in row:
        base_weight += (2. ** col) * values[node]
exact = batch_proxy[:, 0] * batch_proxy[:, 1] + batch_proxy[:, 2] * batch_proxy[:, 3]
base_residual = exact - 128 * np.floor((base_weight + 64) / 128)
node_repeats = {node: sum(row.count(node) for row in original) for node in set(sum(original, []))}
# Observation search includes retained original slots, input signals and constants;
# a reference to a removed original slot is forbidden to avoid deceptive cost claims.
observations = [(col, pos) for col in range(4, 11) for pos in range(len(original[col]))]
slot_records = []
for sl in slots:
    delta = contrib[sl]
    err = exact - 128 * np.floor((base_weight - delta + 64) / 128)
    penalty = float(np.mean(err * err) - np.mean(base_residual * base_residual))
    slot_records.append({'slot': sl, 'node': original[sl[0]][sl[1]],
                         'mean_weight': float(np.mean(delta)),
                         'weighted_variance': float(np.var(delta)),
                         'boundary_penalty': penalty,
                         'node_reuses': node_repeats[original[sl[0]][sl[1]]]})
ranked = sorted(slots, key=lambda sl: (
    next(x['boundary_penalty'] for x in slot_records if x['slot'] == sl) /
    (1 + next(x['node_reuses'] for x in slot_records if x['slot'] == sl)), sl))
record = {'seed': SEED, 'budget_seconds': 1800, 'start_monotonic': start,
          'deadline_monotonic': deadline, 'stimulus': str(STIM), 'trial_cap': CAP,
          'original_slot_count': original_slots,
          'original_column_layout': {str(i): row for i, row in enumerate(original)},
          'parent': {'objectives': parent_objectives, 'deletions': [[4, 0], [4, 2], [4, 3]],
                     'compensation': [[4, 3, 4, False], [4, 0, 5, False]]},
          'population': population, 'slot_statistics': slot_records,
          'trials': [], 'shortlist': [], 'selection': None}
manifest()

# Progressive greedy deletion, reverse pruning and random restart hill-climb on
# the rounded-output proxy. Each candidate has deterministic compensated actions.
seen = set()
proposals = []


def propose(ds, family):
    ds = frozenset(ds)
    if not ds or len(ds) > 21 or ds in seen: return
    seen.add(ds)
    removed = sum((contrib[s] for s in ds), np.zeros(len(batch_proxy)))
    rem_nodes = {original[c][p] for c, p in ds}
    # Greedy coordinate descent: conditional mean on retained original signals,
    # nearest weighted action, and repeated/nonconsecutive correction destinations.
    actions = []
    target = base_weight - removed
    current = np.zeros(len(batch_proxy))
    eligible = [(c, p) for c, p in observations if (c, p) not in ds and
                (c, p) not in {(4, 0), (4, 2), (4, 3)} and
                original[c][p] not in rem_nodes]
    # Compress observation space to low-cone reused nodes, plus constants.
    eligible.sort(key=lambda x: (abs(x[0] - 7), -node_repeats[original[x[0]][x[1]]], x))
    eligible = eligible[:38]
    for iteration in range(min(6, max(1, len(ds) // 3))):
        if time.monotonic() >= deadline: break
        old_err = exact - 128 * np.floor((target + current + 64) / 128)
        old_mse = np.mean(old_err ** 2)
        best = None
        for src in eligible:
            v = values[original[src[0]][src[1]]]
            for dst in range(4, 11):
                for invert in (False, True):
                    if time.monotonic() >= deadline: break
                    term = (1 - v if invert else v) * (2 ** dst)
                    err = exact - 128 * np.floor((target + current + term + 64) / 128)
                    mse = np.mean(err ** 2)
                    # Proxy explicitly prices complexity/slots, error bias and crossings.
                    gain = old_mse - mse - 0.17 * (2 ** (dst - 4)) - 0.12 * (invert + 1)
                    if best is None or gain > best[0]: best = (gain, src, dst, invert, term)
        if best is None or best[0] <= 0: break
        _, src, dst, invert, term = best
        current += term
        actions.append((src[0], src[1], dst, invert))
    err = exact - 128 * np.floor((target + current + 64) / 128)
    proxy = float(np.mean(err * err) + 2 * abs(np.mean(err)) +
                  len(actions) * 4 - len(ds) * 0.7)
    proposals.append((proxy, tuple(sorted(ds)), tuple(actions), family))


for width in range(1, 22):
    if time.monotonic() >= deadline: break
    for family, chosen in (
        ('bias_greedy', ranked[:width]),
        ('sparse', ranked[::2][:width]),
        ('contiguous_low', [s for s in slots if s[0] <= 4 + (width // 6)][:width]),
        ('repeated_node', sorted(slots, key=lambda s: (-node_repeats[original[s[0]][s[1]]], s))[:width]),
        ('seeded_diverse', rng.sample(slots, min(width, len(slots))))):
        if time.monotonic() >= deadline: break
        propose(chosen, family)
# Beam search over deletion sets, with a bounded random-restart hill climb.
beam = [tuple()]
for width in range(1, 22):
    if time.monotonic() >= deadline: break
    successors = set()
    for partial in beam:
        for sl in ranked[:min(len(ranked), 18 + width)]:
            if sl not in partial: successors.add(tuple(sorted((*partial, sl))))
    beam = []
    for ds in sorted(successors):
        if time.monotonic() >= deadline: break
        propose(ds, 'beam')
    beam = [p[1] for p in sorted((p for p in proposals if len(p[1]) == width), key=lambda p:p[0])[:5]]
for _ in range(60):
    if time.monotonic() >= deadline: break
    width = rng.randrange(2, 22)
    ds = set(rng.sample(ranked[:min(len(ranked), 42)], min(width, len(ranked[:42]))))
    for _ in range(5):
        if time.monotonic() >= deadline: break
        propose(ds, 'restart_hill')
        if rng.randrange(2) and ds: ds.remove(rng.choice(sorted(ds)))
        if len(ds) < 21: ds.add(rng.choice(slots))

# Screening is full actual-circuit simulation on deterministic slices of the
# external workload, not a local error oracle. Wider deletions appear explicitly.
proposals.sort(key=lambda p:p[0])
selected = []
for width in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24):
    eligible = [p for p in proposals if len(p[1]) >= width]
    if eligible: selected.extend(eligible[:min(4, max(1, (width + 3) // 5))])
selected.extend(proposals[:55])
selected = list(dict.fromkeys((p[1], p[2], p[3], p[0]) for p in selected))
selected.sort(key=lambda p:(len(p[0]), p[3], p[0]))

for ds, actions, family, proxy in selected:
    if len(record['trials']) >= CAP or time.monotonic() >= deadline - 50: break
    idx = len(record['trials'])
    trial = EXP / f'refined_trial_{idx:03d}'
    trial.mkdir(exist_ok=True)
    source = trial / 'candidate.py'
    source.write_text(source_for(ds, actions))
    info = {'id': idx, 'family': family, 'deletions': ds, 'compensation': actions,
            'proxy': proxy, 'source': str(source), 'elapsed': time.monotonic() - start}
    try:
        circuit = module_at(source).build_circuit()
        circuit.validate()
        cost = circuit.gatecost().total
        slots_count = circuit.partial_product_count
        info.update(cost=cost, slots=slots_count)
        if not dominance([cost, -57.6, slots_count]) and time.monotonic() < deadline - 45:
            info['screen_evm'] = score(circuit, batch_small)
            if info['screen_evm'] < -57.47 and time.monotonic() < deadline - 40:
                info['validation_evm'] = score(circuit, batch_large)
                if info['validation_evm'] < -57.52 and time.monotonic() < deadline - 37:
                    # A full result is committed only if the whole authoritative
                    # evaluation can finish within the remaining search budget.
                    remaining = deadline - time.monotonic()
                    if remaining > 37:
                        info['gate_cost_tool'] = run_tool('gate_cost.py', source, min(15, remaining - 32))
                        info['full_metrics'] = run_tool('eval.py', source, min(55, deadline - time.monotonic() - 2))
                        obj = [info['gate_cost_tool']['gate_cost'], info['full_metrics']['evm_db'],
                               info['gate_cost_tool']['partial_product_count']]
                        info['objectives'] = obj
                        info['eligible'] = obj[1] < -57.6 and not dominance(obj)
                        if info['eligible']: record['shortlist'].append(info['id'])
    except Exception as exc:
        info['exception'] = repr(exc)
    record['trials'].append(info)
    (trial / 'metrics.json').write_text(json.dumps(info, indent=2, sort_keys=True) + '\n')
    manifest()

record['search_elapsed_seconds'] = time.monotonic() - start
record['search_ended_at_deadline'] = time.monotonic() >= deadline
record['trial_count'] = len(record['trials'])
manifest()
print(json.dumps({'elapsed': record['search_elapsed_seconds'], 'trials': record['trial_count'],
                  'shortlist': [(i, record['trials'][i].get('objectives')) for i in record['shortlist']],
                  'best_screen': sorted([(v.get('screen_evm', 0), v['id'],v.get('cost'),v.get('slots'))
                                         for v in record['trials']])[:10]}, indent=2), flush=True)
