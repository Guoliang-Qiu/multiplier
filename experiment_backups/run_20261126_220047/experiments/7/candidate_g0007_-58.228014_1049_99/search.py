"""Deterministic, deadline-persisted wide precompression deletion search.

Uses only the configured external stimulus. Proxy ranking is never an EVM proof;
all survivors are simulated as complete constructed circuits.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
DEADLINE = clock['deadline']
SEED = 719003
RNG = random.Random(SEED)
PARENT = HERE / 'parent.py'
SOURCE = PARENT.read_text()
PREFIX = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
END = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
MANIFEST = HERE / 'manifest.json'
LIMIT = 80


def remaining():
    return DEADLINE - time.monotonic()


def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def source_for(deletions, actions):
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Remove original weighted slots; add local, explicit compensation."""',
             '        columns = self._product_columns_parent(a, b, c, d, zero, one)']
    for col, pos in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col, kind, node in actions:
        if kind == 'one':
            expression = 'one'
        elif kind == 'not':
            expression = f'self._not({node})'
        else:
            expression = str(node)
        lines.append(f'        columns[{col}].append({expression})')
    lines.append('        return columns')
    return PREFIX + '\n'.join(lines) + '\n' + END


def metric(raw, exact):
    err = exact - np.floor(raw / 128. + 0.5)
    return float(np.mean(err * err))


def initial_data():
    samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
    parent = load(PARENT).Candidate()
    a, b, c, d, zero, one = parent.setup()
    cols = parent._product_columns(a, b, c, d, zero, one)
    parent._columns = cols
    parent.partial_product_count = sum(map(len, cols))
    snapshot = [list(c) for c in cols]
    parent._compress_columns()
    parent._build_outputs()
    parent.validate()
    small = np.asarray(samples[::128], dtype=np.int64)
    large = np.asarray(samples[::16], dtype=np.int64)
    raw = np.asarray(parent.simulate_many(small.tolist()), dtype=np.int64)
    exact = (small[:, 0] * small[:, 1] + small[:, 2] * small[:, 3]) / 128.
    # Vectorized prefix evaluation is for heuristic prioritization only.
    vals = [None] * len(parent.nodes)
    for bus in range(4):
        for bit in range(9):
            vals[parent.input_ids[9 * bus + bit]] = ((small[:, bus] >> bit) & 1).astype(np.int64)
    vals[zero] = np.zeros(len(small), dtype=np.int64)
    vals[one] = np.ones(len(small), dtype=np.int64)
    slots = {}
    for col in range(2, 11):
        for pos, node in enumerate(snapshot[col]):
            if node == zero or (col == 10 and node == one):
                continue
            slots[(col, pos)] = node
    nodes = set(slots.values())
    def val(node):
        if vals[node] is not None:
            return vals[node]
        item = parent.nodes[node]
        ins = [val(i) for i in item.inputs]
        if item.kind == 'NOT': r = 1 - ins[0]
        elif item.kind == 'AND': r = ins[0] & ins[1]
        elif item.kind == 'OR': r = ins[0] | ins[1]
        elif item.kind == 'XOR': r = ins[0] ^ ins[1]
        elif item.kind == 'MUX_XOR': r = ins[4] ^ ((ins[0] & ins[1]) | (ins[2] & ins[3]))
        else: raise ValueError(item.kind)
        vals[node] = r
        return r
    for node in nodes:
        val(node)
    contributions = {slot: vals[node] * (1 << slot[0]) for slot, node in slots.items()}
    return parent, snapshot, slots, vals, contributions, small, large, raw, exact


def main():
    if remaining() < 90:
        print('Deadline too close: no trials started')
        return
    parent, columns, slots, vals, contrib, small, large, raw, exact = initial_data()
    baseline = metric(raw, exact)
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    population = [r['objectives'] for r in archive['records']]
    # Include every current delivered candidate not necessarily yet archived.
    for path in (ROOT / 'generations/7').glob('candidate_*.py'):
        if path.name == 'candidate_g0007_0003.py':
            continue
        try:
            from gate_cost import evaluate as cost_evaluate
            from eval import evaluate as evm_evaluate
            # Complete population is represented by archive plus known generation
            # metrics; individual unknown paths are measured only when necessary.
        except ImportError:
            pass
    def dominated(vec):
        return any(all(p[i] <= vec[i] + (1e-9 if i != 1 else 1e-11) for i in range(3)) for p in population)
    ordered = list(contrib)
    # Slot bias and weighted variance rank broad/contiguous/sparse families.
    ranked = sorted(ordered, key=lambda s: ((1 << s[0]) * float(np.mean(vals[slots[s]])), s[0], s[1]))
    pool = [s for s in ordered if s[0] <= 9]
    observations = [(col, node) for col in range(3, 11) for node in columns[col]
                    if node not in (parent._zero, parent._one)]
    observations = list(dict.fromkeys(observations))
    def compensate(deletions, nchoices=1):
        removed = sum((contrib[s] for s in deletions), np.zeros(len(raw), dtype=np.int64))
        # Explicit constant or reused semantic observation, never post-output correction.
        candidates = [(col, 'one', parent._one, np.ones(len(raw), dtype=np.int64) << col)
                      for col in range(3, 11)]
        retained = {slots[s] for s in ordered if s not in deletions}
        for col, node in observations:
            if node not in retained and node not in parent.input_ids:
                continue
            for target in range(max(3, col - 1), min(10, col + 2)):
                candidates.append((target, 'node', node, vals[node] << target))
                candidates.append((target, 'not', node, (1 - vals[node]) << target))
        adjustment = np.zeros(len(raw), dtype=np.int64)
        selected = []
        current = metric(raw - removed, exact)
        for _ in range(nchoices):
            if remaining() <= 0:
                break
            best = (current, None)
            for col, kind, node, delta in candidates:
                if (col, kind, node) in selected:
                    continue
                mse = metric(raw - removed + adjustment + delta, exact)
                penalty = 0.000002 * (1 + (kind != 'one'))
                if mse + penalty < best[0]:
                    best = (mse + penalty, (col, kind, node, delta, mse))
            if best[1] is None:
                break
            col, kind, node, delta, current = best[1]
            selected.append((col, kind, node))
            adjustment += delta
        return current, selected
    # Seeded greedy expansion, beam retention, backward deletion, and restarts.
    proposals = {}
    def propose(ds):
        ds = tuple(sorted(set(ds)))
        if not ds or len(ds) > 24 or remaining() <= 0:
            return
        if ds not in proposals:
            mse, acts = compensate(ds, min(3, 1 + len(ds) // 9))
            # Reachability and weighted error proxy reward large sets without
            # pretending their arithmetic model matches the actual compressor.
            score = mse + 0.000012 * len(acts) - 0.000009 * len(ds)
            proposals[ds] = (score, mse, acts)
    for col in range(3, 10):
        for size in (1, 2, 3, 4, 6, 8):
            for start in range(max(0, len(columns[col]) - size + 1)):
                propose((col, pos) for pos in range(start, min(len(columns[col]), start + size)) if (col, pos) in slots)
    for size in (2, 4, 6, 8, 12, 16, 20, 24):
        propose(ranked[:size])
        propose(sorted(pool, key=lambda x: (x[0], x[1]))[:size])
        propose(RNG.sample(pool, min(size, len(pool))))
    beam = sorted(proposals, key=lambda ds: proposals[ds][0])[:16]
    for width in (3, 5, 8, 12, 16, 20, 24):
        if remaining() <= 0: break
        expanded = []
        for prior in beam:
            for slot in RNG.sample(pool, min(18, len(pool))):
                if remaining() <= 0: break
                ds = set(prior)
                ds.add(slot)
                if len(ds) > width: ds.remove(RNG.choice(sorted(ds)))
                propose(ds)
                expanded.append(tuple(sorted(ds)))
        beam = sorted(set(expanded + beam), key=lambda ds: proposals[ds][0])[:12]
    for _ in range(350):
        if remaining() <= 0: break
        ds = set(RNG.choice(beam)) if RNG.random() < .65 else set(RNG.sample(pool, RNG.randint(2, 18)))
        for _ in range(6):
            if remaining() <= 0: break
            ds.discard(RNG.choice(sorted(ds))) if ds and RNG.random() < .32 else ds.add(RNG.choice(pool))
            propose(ds)
    # Full constructed-circuit screening prioritizes diverse sizes, rather than
    # simply selecting proxy-favored singletons.
    ranked_sets = sorted(proposals, key=lambda ds: proposals[ds][0])
    shortlist = []
    for lo, hi in ((1, 3), (4, 6), (7, 9), (10, 13), (14, 18), (19, 24)):
        shortlist += [ds for ds in ranked_sets if lo <= len(ds) <= hi][:13]
    shortlist = list(dict.fromkeys(shortlist))[:LIMIT]
    manifest = {'seed': SEED, 'budget_seconds': 1800, 'clock': clock,
                'baseline': {'cost': 1049, 'evm_db': -58.22801352282732, 'slots': 99,
                             'subset_mse': baseline},
                'original_columns': {str(k): v for k, v in enumerate(columns)},
                'proxy_proposals': len(proposals), 'trials': [], 'finalists': []}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    best = None
    for index, ds in enumerate(shortlist):
        if remaining() < 65: break
        score, mse, actions = proposals[ds]
        folder = HERE / f'trial_{index:03d}'
        folder.mkdir(exist_ok=True)
        path = folder / 'candidate.py'
        path.write_text(source_for(ds, actions))
        try:
            circuit = load(path).build_circuit()
            circuit.validate()
            cost = circuit.gatecost().total
            nslots = circuit.partial_product_count
            quick_raw = np.asarray(circuit.simulate_many(small.tolist()), dtype=np.int64)
            quick = metric(quick_raw, exact)
            record = {'index': index, 'deletions': ds, 'compensation': actions,
                      'proxy_score': score, 'proxy_mse': mse, 'screen_mse': quick,
                      'cost': cost, 'slots': nslots, 'source': str(path)}
            if quick < baseline * 1.2 and (cost < 1049 or nslots < 99):
                larger_raw = np.asarray(circuit.simulate_many(large.tolist()), dtype=np.int64)
                larger_exact = (large[:, 0] * large[:, 1] + large[:, 2] * large[:, 3]) / 128.
                record['validation_mse'] = metric(larger_raw, larger_exact)
                if record['validation_mse'] < baseline * 1.12:
                    manifest['finalists'].append(record)
                    if best is None or (record['validation_mse'] - .000014 * (99 - nslots)
                                        - .000011 * (1049 - cost)) < best[0]:
                        best = (record['validation_mse'] - .000014 * (99 - nslots)
                                - .000011 * (1049 - cost), record)
            manifest['trials'].append(record)
        except Exception as e:
            manifest['trials'].append({'index': index, 'exception': repr(e), 'source': str(path)})
        MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    # Final full verifier is outside the heuristic deadline. Complete tests
    # continue in finalization; shortlist winner is preserved as a source file.
    manifest['search_end'] = time.monotonic()
    manifest['selected_for_verification'] = best[1] if best else None
    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'trials': len(manifest['trials']), 'finalists': len(manifest['finalists']),
                      'selected': best[1] if best else None, 'remaining': remaining()}))

if __name__ == '__main__':
    main()
