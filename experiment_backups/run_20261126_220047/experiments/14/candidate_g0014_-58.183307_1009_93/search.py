"""Deterministic bounded search for wide original-slot deletion and local compensation.

Clock is recorded once at stage start; no script invocation resets it. All
screening uses slices of the external evaluator stimulus.npy, never new data.
"""
import json
import time
import random
import sys
import shutil
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'deadline.json'
PARENT = (HERE / 'parent.py').read_text()
STIMULUS = ROOT / 'stimulus.npy'
SEED = 140005


def deadline():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    data = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(data, indent=2) + '\n')
    return data


def source(deletions, compensation):
    assert len(deletions) <= 24 and len(compensation) <= 8
    assert all(0 <= col <= 10 for col, _ in deletions)
    marker = '        return all_columns\n'
    assert PARENT.count(marker) == 1
    text = '        # Wide mutation: coordinates refer to immutable parent pre-compression columns.\n'
    for col, pos in sorted(deletions, reverse=True):
        text += f'        del all_columns[{col}][{pos}]\n'
    for col, typ, arg in compensation:
        if typ == 'one':
            expr = 'one'
        elif typ == 'retain':
            assert (arg[0], arg[1]) not in deletions
            expr = f'all_columns[{arg[0]}][{arg[1]}]'
            # Retained original positions must be adjusted after deletion.
            shift = sum(c == arg[0] and p < arg[1] for c, p in deletions)
            expr = f'all_columns[{arg[0]}][{arg[1] - shift}]'
        elif typ == 'not':
            shift = sum(c == arg[0] and p < arg[1] for c, p in deletions)
            expr = f'self._not(all_columns[{arg[0]}][{arg[1] - shift}])'
        else:
            raise ValueError(typ)
        text += f'        all_columns[{col}].append({expr})\n'
    return PARENT.replace(marker, text + marker)


def save_trial(index, deletions, compensation):
    folder = HERE / 'trials' / f'{index:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'candidate.py'
    path.write_text(source(deletions, compensation))
    return path


def load_circuit(path):
    import gate_cost
    circuit = gate_cost.load_module(path).build_circuit()
    circuit.validate()
    return circuit


def simulate(circuit, data):
    return np.asarray(circuit.simulate_many(data.tolist()), dtype=np.int64)


def evm(raw, data):
    exact = (data[:, 0] * data[:, 1] + data[:, 2] * data[:, 3]).astype(np.float64) / 128
    rounded = np.floor(raw / 128 + 0.5)
    return float(20 * np.log10(np.linalg.norm(exact - rounded) / np.linalg.norm(exact)))


def slot_values(circuit, columns, samples):
    # Vectorized semantic evaluation of the uncompressed parent gate DAG.
    values = []
    masks = samples.astype(np.int64) & 511
    for node in circuit.nodes:
        kind = node.kind
        if kind == 'ZERO':
            result = np.zeros(len(samples), dtype=np.uint8)
        elif kind == 'ONE':
            result = np.ones(len(samples), dtype=np.uint8)
        elif kind.startswith('IN_'):
            result = ((masks[:, 'ABCD'.index(kind[-1])] >> sum(
                circuit.nodes[k].kind == kind for k in range(len(values))) ) & 1).astype(np.uint8)
        else:
            v = [values[i] for i in node.inputs]
            if kind == 'AND': result = v[0] & v[1]
            elif kind == 'OR': result = v[0] | v[1]
            elif kind == 'XOR': result = v[0] ^ v[1]
            elif kind == 'NOT': result = 1 - v[0]
            elif kind == 'MUX_XOR': result = v[4] ^ ((v[0] & v[1]) | (v[2] & v[3]))
            else: raise ValueError(kind)
        values.append(result)
    return {(col, pos): values[node] for col, bucket in enumerate(columns) for pos, node in enumerate(bucket)}


def run():
    clock = deadline()
    limit = clock['deadline']
    if time.monotonic() >= limit:
        print('Deadline already reached; no new trial', flush=True)
        return
    sys.path.insert(0, str(ROOT))
    import gate_cost
    rng = random.Random(SEED)
    data = np.load(STIMULUS, mmap_mode='r')
    parent = gate_cost.load_module(HERE / 'parent.py').Candidate()
    a, b, c, d, zero, one = parent.setup()
    columns = parent._product_columns(a, b, c, d, zero, one)
    original = {(col, p) for col in range(11) for p in range(len(columns[col]))
                if columns[col][p] != one}
    parent_circuit = load_circuit(HERE / 'parent.py')
    subset = np.asarray(data[::256][:4105], dtype=np.int64)
    validation = np.asarray(data[::32][:32832], dtype=np.int64)
    signals = slot_values(parent, columns, subset)
    parent_raw = simulate(parent_circuit, subset)
    residual = ((subset[:, 0] * subset[:, 1] + subset[:, 2] * subset[:, 3]) - parent_raw).astype(np.float64)
    weights = {s: (1 << s[0]) * signals[s].astype(np.float64) for s in original}
    # Rank original slot deletions by approximate raw-domain residual variance,
    # bias, quantization crossings and topological per-node sharing.
    def proxy(ds):
        delta = sum((weights[s] for s in ds), np.zeros(len(subset)))
        corrected = residual + delta
        nearest = round(float(np.mean(corrected)) / 16) * 16
        quant = np.floor((parent_raw - delta + nearest) / 128 + .5)
        exact = (subset[:, 0] * subset[:, 1] + subset[:, 2] * subset[:, 3]) / 128
        crossings = np.mean((quant - exact) ** 2)
        return crossings + 0.000002 * np.var(corrected) - .00025 * len(ds)
    ordered = sorted(original, key=lambda s: (proxy((s,)), s))
    # Diverse seeded beam/greedy groups, contiguous low columns, sparse weighted
    # groups, same-node repeated slots and stochastic restart hill-climbing.
    pools = []
    low = sorted(original, key=lambda s: (s[0], s[1]))
    for size in (1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24):
        for seed in (ordered[:], low[:], sorted(original, key=lambda s: (s[0] % 2, s[0], s[1]))):
            selected = set(seed[:size])
            # Greedy backward deletion from each seeded group.
            if len(selected) > 3:
                drop = min(selected, key=lambda s: proxy(selected - {s}))
                pools.append(frozenset(selected - {drop}))
            pools.append(frozenset(selected))
        for restart in range(4):
            if time.monotonic() >= limit: break
            chosen = set(rng.sample(ordered[:min(len(ordered), 38)], min(size, len(ordered))))
            for step in range(12):
                if time.monotonic() >= limit: break
                outgoing = rng.choice(sorted(chosen))
                incoming = rng.choice(ordered[:min(40, len(ordered))])
                new = chosen - {outgoing} | {incoming}
                if len(new) == len(chosen) and proxy(new) < proxy(chosen):
                    chosen = new
            pools.append(frozenset(chosen))
    # Beam diversification: expand the best short sets with second-order ranks.
    beam = sorted(set(pools), key=lambda ds: proxy(ds))[:12]
    for width in (5, 8, 12, 16, 20, 24):
        if time.monotonic() >= limit: break
        expanded = set(beam)
        for ds in beam:
            if time.monotonic() >= limit: break
            for s in ordered[:32]:
                if len(ds) < width: expanded.add(ds | {s})
        beam = sorted(expanded, key=lambda ds: proxy(ds))[:12]
        pools += beam
    pools = sorted(set(pools), key=lambda ds: (len(ds), proxy(ds)))
    # Constant compensation via coordinate descent on rounded-output error,
    # with input-independent precompression ones and retained semantic signals.
    manifest = {'seed': SEED, 'budget_seconds': 1800, 'start': clock['start'],
                'deadline': limit, 'parent': {'cost': 1009, 'evm_db': -58.18330682718984,
                'slots': 93}, 'original_columns': [list(map(int, bucket)) for bucket in columns],
                'trials': [], 'finalists': []}
    manifest_path = HERE / 'manifest.json'
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    population = [r['objectives'] for r in archive['records']]
    best = None
    cache = {}
    for ds in pools:
        if time.monotonic() >= limit - 90 or len(manifest['trials']) >= 80: break
        if not ds or len(ds) > 24: continue
        index = len(manifest['trials'])
        ds = sorted(ds)
        delta = sum((weights[s] for s in ds), np.zeros(len(subset)))
        # Optimize compensation on quantization boundaries, rather than only
        # the unrounded mean. Limit to eight weighted bit slots total.
        retained = [s for s in sorted(original) if s not in ds and s[0] <= 8]
        candidates = [(k, 'one', None) for k in range(4, 11)]
        for s in retained:
            for k in (s[0], min(10, s[0]+1)):
                candidates += [(k, 'retain', s), (k, 'not', s)]
        exact = (subset[:, 0] * subset[:, 1] + subset[:, 2] * subset[:, 3]) / 128
        def pred(bit):
            k, typ, arg = bit
            if typ == 'one': return np.full(len(subset), 1 << k)
            v = signals[arg].astype(np.int64)
            return (1 << k) * (v if typ == 'retain' else 1-v)
        approx = parent_raw.astype(np.float64) - delta
        chosen = []
        best_proxy = np.mean((np.floor(approx / 128 + .5) - exact)**2)
        for _ in range(5):
            if time.monotonic() >= limit - 90: break
            choices = sorted(candidates, key=lambda bit: (
                np.mean((np.floor((approx + pred(bit)) / 128 + .5) - exact)**2)
                + .00002 * (len(chosen)+1) + (.00005 if bit[1] == 'not' else 0), str(bit)))
            bit = choices[0]
            score = np.mean((np.floor((approx + pred(bit)) / 128 + .5) - exact)**2)
            if score >= best_proxy - .00001: break
            chosen.append(bit)
            approx += pred(bit)
            best_proxy = score
        # Evaluate diverse constant nearest-action alternatives as well.
        mean = np.mean(residual + delta)
        masks = [chosen, []]
        for offset in (-64, 0, 64):
            action = max(0, min(1279, round(mean + offset)))
            bits = [(k, 'one', None) for k in range(4, 11) if action & (1 << k)]
            masks.append(bits[:8])
        # Deduplicate, then circuit-screen at most two compensations per deletion.
        masks = sorted({tuple(m) for m in masks}, key=lambda m: (
            np.mean((np.floor((parent_raw - delta + sum((pred(b) for b in m), np.zeros(len(subset)))) / 128 + .5) - exact)**2)
            + .00005 * len(m)))[:2]
        for bits in masks:
            if time.monotonic() >= limit - 90 or len(manifest['trials']) >= 80: break
            idx = len(manifest['trials'])
            try:
                path = save_trial(idx, ds, bits)
                circuit = load_circuit(path)
                small = evm(simulate(circuit, subset), subset)
                cost = float(circuit.gatecost().total)
                count = circuit.partial_product_count
                record = {'index': idx, 'path': str(path), 'deletions': ds,
                          'compensation': bits, 'proxy': proxy(ds),
                          'screen_evm_db': small, 'cost': cost, 'slots': count}
                if small < -57.54 and cost < 1009 and count < 93 and time.monotonic() < limit - 90:
                    validation_evm = evm(simulate(circuit, validation), validation)
                    record['validation_evm_db'] = validation_evm
                    if validation_evm < -57.58 and time.monotonic() < limit - 65:
                        import eval as evaluator
                        complete = evaluator.evaluate(gate_cost.load_module(path), STIMULUS)
                        record['full'] = complete
                        obj = [cost, complete['evm_db'], count]
                        record['objectives'] = obj
                        dominated = any(all(x <= y + 1e-9 for x, y in zip(p, obj)) for p in population)
                        record['dominated'] = dominated
                        if complete['evm_db'] < -57.6 and not dominated:
                            if best is None or (cost, count, complete['evm_db']) < (best['cost'], best['slots'], best['full']['evm_db']):
                                best = record
                                manifest['best_index'] = idx
                manifest['trials'].append(record)
                manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                print('trial', idx, 'deleted', len(ds), 'bits', len(bits), 'evm', round(small, 4), 'cost', cost,
                      'full', round(record['full']['evm_db'], 5) if 'full' in record else '-', flush=True)
            except Exception as e:
                manifest['trials'].append({'index': idx, 'error': repr(e), 'deletions': ds, 'compensation': bits})
                manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
                print('trial error', idx, repr(e), flush=True)
    manifest['finished_monotonic'] = time.monotonic()
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('SEARCH FINISHED', len(manifest['trials']), 'best', manifest.get('best_index'), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--init']:
        print(deadline(), flush=True)
    elif sys.argv[1:] == ['--search']:
        run()
    else:
        raise SystemExit('Expected --init or --search')
