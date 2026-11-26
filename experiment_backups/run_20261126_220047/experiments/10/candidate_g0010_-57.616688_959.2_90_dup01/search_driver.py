"""Deterministic, deadline-bounded weighted partial-product search.

Proxies approximate the effect of deleting original weighted slots; every survivor
is constructed and screened as a complete circuit on the fixed evaluator workload.
"""
import json
import random
import time
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
SEED = 10003
MAX_TRIALS = 80
STIMULUS = WORKSPACE / 'stimulus.npy'
PARENT = ROOT / 'parent.py'
sys.path.insert(0, str(WORKSPACE))
import gate_cost
import eval as evaluator


def clock():
    if not CLOCK.exists():
        start = time.monotonic()
        CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60,
                                    'budget_seconds': 1800}, indent=2) + '\n')
    return json.loads(CLOCK.read_text())


def allowed(deadline, reserve=70):
    return time.monotonic() + reserve < deadline


def columns_before_compression(module):
    circuit = module.Candidate()
    a, b, c, d, z, o = circuit.setup()
    cols = circuit._product_columns(a, b, c, d, z, o)
    return circuit, cols


def prefix_values(circuit, samples):
    """Vectorized offline semantic node evaluation, not a candidate gate primitive."""
    n = len(samples)
    vals = [None] * len(circuit.nodes)
    vals[circuit._zero] = np.zeros(n, dtype=np.uint8)
    vals[circuit._one] = np.ones(n, dtype=np.uint8)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus * 9:(bus + 1) * 9]):
            vals[node] = ((samples[:, bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(circuit.nodes):
        if vals[i] is not None:
            continue
        x = [vals[j] for j in node.inputs]
        if node.kind == 'NOT':
            vals[i] = 1 ^ x[0]
        elif node.kind == 'AND':
            vals[i] = x[0] & x[1]
        elif node.kind == 'OR':
            vals[i] = x[0] | x[1]
        elif node.kind == 'XOR':
            vals[i] = x[0] ^ x[1]
        elif node.kind == 'MUX_XOR':
            vals[i] = x[4] ^ ((x[0] & x[1]) | (x[2] & x[3]))
        else:
            raise ValueError(node.kind)
    return vals


def source_for(parent, deletions, compensation):
    start = parent.index('    def _product_columns(self, a, b, c, d, zero, one):')
    end = parent.index('\ndef build_circuit():', start)
    # Keep every original pre-compression expression, and keep both later stages
    # literally intact. Only original slot positions are removed, in reverse.
    original = parent[start:end].replace('    def _product_columns(', '    def _parent_product_columns(', 1)
    lines = [original, '    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original weighted slots and insert local Boolean corrections."""',
             '        columns = self._parent_product_columns(a, b, c, d, zero, one)']
    for col, pos in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col, kind, operands in compensation:
        if kind == 'ONE':
            expr = 'one'
        elif kind == 'SIGNAL':
            expr = str(operands[0])
        else:
            expr = 'self._' + kind.lower() + '(' + ', '.join(map(str, operands)) + ')'
        lines.append(f'        columns[{col}].append({expr})')
    lines.extend(['        return columns', ''])
    return parent[:start] + '\n'.join(lines) + parent[end:]


def norm_error(raw, samples):
    target = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]) / 128.
    e = target - np.floor(np.asarray(raw) / 128. + .5)
    return float(np.mean(e * e)), float(np.mean(e))


def dominance(obj, archive):
    return any(all(x <= y + 1e-8 for x, y in zip(other, obj)) and
               any(x < y - 1e-8 for x, y in zip(other, obj)) for other in archive)


def main():
    stamp = clock()
    deadline = stamp['deadline']
    if not allowed(deadline):
        print('Search deadline expired; preserve parent')
        return
    rng = random.Random(SEED)
    parent_src = PARENT.read_text()
    parent_mod = gate_cost.load_module(PARENT)
    prefix, cols = columns_before_compression(parent_mod)
    samples = np.load(STIMULUS, allow_pickle=False)
    # Every subset consists solely of indices from the evaluator's configured file.
    indices = np.random.default_rng(SEED).permutation(len(samples))[:16384]
    small = samples[indices[:2048]].astype(np.int64)
    large = samples[indices[:8192]].astype(np.int64)
    vals = prefix_values(prefix, small)
    parent_circ = parent_mod.build_circuit()
    base_raw = np.asarray(parent_circ.simulate_many(small.tolist()), dtype=np.int64)
    weights = {(j, i): (1 << j) * vals[node].astype(np.int64)
               for j in range(4, 11) for i, node in enumerate(cols[j])}
    slots = list(weights)
    true_raw = small[:, 0] * small[:, 1] + small[:, 2] * small[:, 3]
    # Baseline objective already includes inherited approximate compressors.
    baseline, _ = norm_error(base_raw, small)
    observed = []
    for j in range(4, 11):
        for i, node in enumerate(cols[j]):
            if node not in (prefix._zero, prefix._one):
                observed.append((node, vals[node]))
    observed = list({node: (node, v) for node, v in observed}.values())
    observations = [(prefix._one, vals[prefix._one])] + observed
    # Predicted incremental weighted contribution, retaining candidate input nodes.
    def proxy(group, with_comp=False):
        removed = sum((weights[s] for s in group), np.zeros(len(small), dtype=np.int64))
        predicted = base_raw - removed
        baseline_err = (true_raw / 128. - np.floor(predicted / 128. + .5))
        action = None
        best = float(np.mean(baseline_err ** 2))
        if with_comp:
            for j in range(4, 11):
                w = 1 << j
                for node, v in observations:
                    corrected = true_raw / 128. - np.floor((predicted + w * v.astype(np.int64)) / 128. + .5)
                    score = float(np.mean(corrected ** 2)) + (0.000001 if node == prefix._one else 0.000025)
                    if score < best:
                        best, action = score, (j, 'ONE' if node == prefix._one else 'SIGNAL',
                                                () if node == prefix._one else (node,))
        return best, action

    # Seeded greedy expansion with beam diversity, backward deletion, random restarts.
    groups = []
    ranked = sorted(slots, key=lambda s: proxy((s,))[0])
    seeds = ranked[:12] + rng.sample(slots, min(12, len(slots)))
    for seed in seeds:
        if not allowed(deadline, 95):
            break
        group = (seed,)
        for length in (1, 2, 3, 4, 5, 7, 9, 12, 16, 20, 24):
            if not allowed(deadline, 95):
                break
            if length > 1:
                while len(group) < length:
                    if not allowed(deadline, 95):
                        break
                    neighbors = [s for s in slots if s not in group]
                    # Favor adjacent columns, but retain sparse and random possibilities.
                    candidates = sorted(neighbors, key=lambda s: (min(abs(s[0]-g[0]) for g in group), s))[:22]
                    candidates += rng.sample(neighbors, min(18, len(neighbors)))
                    group = tuple(sorted((*group, min(candidates, key=lambda s: proxy((*group, s))[0]))))
            groups.append((proxy(group)[0], group))
        # Backward deletion hill-climbing improves the proxy without fixing size.
        if len(group) >= 4:
            for _ in range(4):
                if not allowed(deadline, 95):
                    break
                group = min((tuple(s for s in group if s != drop) for drop in group),
                            key=lambda g: proxy(g)[0])
                groups.append((proxy(group)[0], group))
    # Contiguous, same-node, sparse and weighted-bias-ranked sets supplement beam.
    for j in range(4, 11):
        for span in (2, 4, 8):
            groups.append((0, tuple(s for s in slots if j <= s[0] < j + span)[:24]))
    by_node = {}
    for s in slots:
        by_node.setdefault(cols[s[0]][s[1]], []).append(s)
    for repeated in by_node.values():
        if len(repeated) > 1:
            groups.append((0, tuple(repeated[:24])))
    archive = [r['objectives'] for r in json.loads((WORKSPACE / 'generations/pareto_archive/archive.json').read_text())['records']]
    pool = sorted({g for _, g in groups if g and len(g) <= 24}, key=lambda g: (proxy(g)[0] - baseline - .00006 * len(g), len(g), g))
    manifest = {'seed': SEED, 'start': stamp['start'], 'deadline': deadline,
                'parent': {'gate_cost': 959.2, 'evm_db': -57.61668813404249, 'partial_product_count': 90},
                'original_column_node_ids': [list(x) for x in cols], 'trials': [], 'best': None,
                'stimulus': str(STIMULUS), 'archive_objectives': archive}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    seen = set()
    for group in pool:
        if not allowed(deadline, 95) or len(manifest['trials']) >= MAX_TRIALS:
            break
        score, action = proxy(group, with_comp=True)
        for comp in ([action] if action else []) + [None]:
            if not allowed(deadline, 95) or len(manifest['trials']) >= MAX_TRIALS:
                break
            key = (group, comp)
            if key in seen:
                continue
            seen.add(key)
            trial_id = len(manifest['trials'])
            folder = ROOT / f'trial_{trial_id:03d}'
            folder.mkdir(exist_ok=True)
            path = folder / 'candidate.py'
            path.write_text(source_for(parent_src, group, [comp] if comp else []))
            record = {'id': trial_id, 'deletions': group, 'compensation': comp,
                      'proxy_mse': score, 'proxy_parent_mse': baseline, 'seed': SEED}
            try:
                module = gate_cost.load_module(path)
                cost = gate_cost.evaluate(module)
                record['cost'] = cost
                circuit = module.build_circuit()
                raw = circuit.simulate_many(small.tolist())
                mse, bias = norm_error(raw, small)
                record['screen_mse'] = mse
                record['screen_bias'] = bias
                # A failed broad screen is not proof; it only prioritizes effort.
                if mse < baseline + .003 or cost['partial_product_count'] <= 85:
                    raw_l = circuit.simulate_many(large.tolist())
                    record['validation_mse'], record['validation_bias'] = norm_error(raw_l, large)
                if 'validation_mse' in record and (record['validation_mse'] < baseline + .0015):
                    if allowed(deadline, 85):
                        complete = evaluator.evaluate(module, STIMULUS)
                        record['full'] = complete
                        obj = [cost['gate_cost'], complete['evm_db'], cost['partial_product_count']]
                        record['objectives'] = obj
                        record['eligible'] = complete['evm_db'] < -57.6 and not dominance(obj, archive)
                        if record['eligible'] and (manifest['best'] is None or
                            (obj[0], obj[2], obj[1]) <
                            (manifest['best']['objectives'][0], manifest['best']['objectives'][2], manifest['best']['objectives'][1])):
                            manifest['best'] = {'path': str(path), 'objectives': obj, 'trial_id': trial_id}
            except Exception as exc:
                record['error'] = repr(exc)
            manifest['trials'].append(record)
            (folder / 'record.json').write_text(json.dumps(record, indent=2) + '\n')
            (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
            print(json.dumps({k: v for k, v in record.items() if k in ('id', 'deletions', 'compensation', 'screen_mse', 'validation_mse', 'objectives', 'eligible', 'error')}), flush=True)
    manifest['finished_monotonic'] = time.monotonic()
    manifest['status'] = 'search_finished'
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('BEST', manifest['best'], flush=True)


if __name__ == '__main__':
    main()
