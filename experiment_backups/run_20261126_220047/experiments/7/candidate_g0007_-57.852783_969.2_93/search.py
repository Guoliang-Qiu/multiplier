"""Deterministic bounded deletion search on the fixed evaluator workload.

Proxy arithmetic ranks candidates only; all accepted metrics simulate complete circuits.
"""
import importlib.util
import json
import pathlib
import random
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = HERE / 'search_clock.json'
STIMULUS = ROOT / 'stimulus.npy'
SEED = 70008


def clock():
    if STATE.exists():
        return json.loads(STATE.read_text())
    start = time.monotonic()
    state = {'start': start, 'deadline': start + 1800, 'budget_seconds': 1800, 'seed': SEED}
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    return state


def load(path, label):
    spec = importlib.util.spec_from_file_location(label, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(raw, stimulus):
    ref = (stimulus[:, 0] * stimulus[:, 1] + stimulus[:, 2] * stimulus[:, 3]).astype(float) / 128
    err = ref - np.floor(np.asarray(raw) / 128 + .5)
    evm = float(20 * np.log10(np.linalg.norm(err) / np.linalg.norm(ref)))
    return {'evm_db': evm, 'mse': float(np.mean(err * err)), 'bias': float(np.mean(err)),
            'mae': float(np.mean(np.abs(err)))}


def source(parent, deletion, compensation):
    # All positions refer to the original, unmodified joint columns.
    lines = ['        # Wide weighted-slot mutation; positions are original pre-compression positions.']
    for col in sorted({col for col, pos in deletion}):
        positions = sorted((pos for c, pos in deletion if c == col), reverse=True)
        lines.append(f'        for position in {tuple(positions)!r}:')
        lines.append(f'            del cols[{col}][position]')
    for col, expr in compensation:
        lines.append(f'        cols[{col}].append({expr})')
    anchor = '        cols[4][1] = self._or(selected, two)\n        return cols'
    assert parent.count(anchor) == 1
    return parent.replace(anchor, '        cols[4][1] = self._or(selected, two)\n' + '\n'.join(lines) + '\n        return cols')


def slot_data(circuit, samples, columns):
    # Evaluate pre-compression semantic nodes directly; no replacement workload.
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    nodes = sorted(set(node for col in columns for node in col))
    arrays = {node: np.empty(len(samples), dtype=np.int8) for node in nodes}
    for lo in range(0, len(samples), 64):
        chunk = samples[lo:lo + 64].tolist()
        values = _simulate_packed_values(circuit, chunk, input_width=9)
        for node in nodes:
            arrays[node][lo:lo + len(chunk)] = [(values[node] >> j) & 1 for j in range(len(chunk))]
    return arrays


def main():
    state = clock()
    deadline = state['deadline']
    if time.monotonic() >= deadline:
        print('Deadline expired; no further trials.')
        return
    randomizer = random.Random(SEED)
    parent_path = HERE / 'parent.py'
    parent_source = parent_path.read_text()
    parent_mod = load(parent_path, 'wide_parent')
    class Snapshot(parent_mod.Candidate):
        def _compress_columns(self):
            self.original_columns = [col[:] for col in self._columns]
            super()._compress_columns()
    parent = Snapshot()._build_circuit()
    cols = parent.original_columns
    print('ORIGINAL COLUMN LENGTHS', [len(x) for x in cols], 'TOTAL', sum(map(len, cols)), flush=True)
    samples = np.load(STIMULUS, allow_pickle=False)
    screen = samples[::512][:2048]
    validation = samples[::64][:16384]
    parent_raw = np.asarray(parent.simulate_many(screen.tolist()), dtype=np.int64)
    parent_metrics = metrics(parent_raw, screen)
    vectors = slot_data(parent, screen, cols)
    slots = [(col, pos) for col in range(4, 11) for pos in range(len(cols[col]))]
    slot_weight = {s: vectors[cols[s[0]][s[1]]].astype(np.int64) * (1 << s[0]) for s in slots}
    # Shared node and light-cone heuristics favor repeated semantic signals.
    frequency = {node: sum(bucket.count(node) for bucket in cols) for node in set(cols[c][p] for c, p in slots)}
    refs = (screen[:, 0] * screen[:, 1] + screen[:, 2] * screen[:, 3])
    def proxy(deletion, compensation=()):
        delta = sum((slot_weight[s] for s in deletion), np.zeros(len(screen), dtype=np.int64))
        for col, expr in compensation:
            if expr == 'one':
                delta -= 1 << col
        raw = parent_raw - delta
        rounded = np.floor(raw / 128 + .5)
        error = refs / 128 - rounded
        shared = sum(frequency[cols[c][p]] > 1 for c, p in deletion)
        boundary = np.mean((parent_raw // 128) != (raw // 128))
        return float(np.mean(error * error) + .00015 * len(compensation) - .000012 * len(deletion)
                     - .000003 * shared + .000004 * boundary)
    ranks = sorted(slots, key=lambda s: (np.mean(slot_weight[s]), s[0], s[1]))
    print('SLOT SAMPLE', [(s, int(cols[s[0]][s[1]]), round(float(np.mean(slot_weight[s])), 2)) for s in ranks[:20]], flush=True)
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    population = [r['objectives'] for r in archive['records']]
    manifest = {'clock': state, 'parent': {'cost': 970.2, 'evm_db': -58.026732013627964,
                'slots': sum(map(len, cols)), 'screen': parent_metrics},
                'columns': [len(c) for c in cols], 'population': population, 'trials': [], 'selected': None}
    manifest_path = HERE / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    # Seeded greedy expansion and beam variants, interspersed with sparse,
    # contiguous, repeated-node, bias-ranked and random-restart neighborhoods.
    pool = [tuple()]
    visited = set()
    best = None
    for width in range(1, 25):
        if time.monotonic() + 12 >= deadline or len(manifest['trials']) >= 80:
            break
        candidates = set()
        for base in pool[:5]:
            choices = ranks[:min(28, len(ranks))] + randomizer.sample(slots, min(16, len(slots)))
            for s in choices:
                if s not in base:
                    candidates.add(tuple(sorted(base + (s,))))
        # Deliberately diverse contiguous and sparse weighted groups.
        for start in range(4, 10):
            candidates.add(tuple(sorted((s for s in slots if start <= s[0] <= start + 2),
                                        key=lambda s: (s[0], s[1]))[:width]))
        for _ in range(12):
            candidates.add(tuple(sorted(randomizer.sample(slots, min(width, len(slots))))))
        candidates = [s for s in candidates if len(s) == width and s not in visited]
        if not candidates:
            continue
        scored = sorted(((proxy(s), s) for s in candidates), key=lambda x: x[0])
        pool = [s for _, s in scored[:8]]
        if width >= 4:
            for s in pool[:3]:
                for deleted in s:
                    reduced = tuple(x for x in s if x != deleted)
                    if reduced not in visited:
                        pool.append(reduced)
        print('WIDTH', width, 'BEAM PROXY', round(scored[0][0], 7), 'CANDIDATES', len(candidates), flush=True)
        trial_sets = [s for _, s in scored[:3]]
        for deletion in trial_sets:
            if time.monotonic() + 12 >= deadline or len(manifest['trials']) >= 80:
                break
            visited.add(deletion)
            # Coordinate search over constant weighted actions; repeated columns permitted.
            compensation = []
            current = proxy(deletion)
            for step in range(8):
                if time.monotonic() + 12 >= deadline:
                    break
                options = [(proxy(deletion, compensation + [(col, 'one')]), col)
                           for col in range(4, 11)]
                score, col = min(options)
                if score >= current - .000005:
                    break
                compensation.append((col, 'one'))
                current = score
            text = source(parent_source, deletion, compensation)
            number = len(manifest['trials'])
            trial_dir = HERE / 'trials' / f'{number:03d}'
            trial_dir.mkdir(parents=True, exist_ok=True)
            path = trial_dir / 'candidate.py'
            path.write_text(text)
            record = {'id': number, 'deleted_original_slots': deletion, 'compensation': compensation,
                      'proxy': current, 'seed': SEED, 'screen_cases': len(screen)}
            try:
                circ = load(path, f'wide_trial_{number}').build_circuit()
                circ.validate()
                record['gate_cost'] = circ.gatecost().total
                record['partial_product_count'] = circ.partial_product_count
                record['screen'] = metrics(circ.simulate_many(screen.tolist()), screen)
                if record['screen']['evm_db'] < -57.58 and time.monotonic() + 15 < deadline:
                    record['validation'] = metrics(circ.simulate_many(validation.tolist()), validation)
                else:
                    record['validation'] = None
                # No proxy-based acceptance: complete evaluation for screened survivors only.
                promising = record['validation'] and record['validation']['evm_db'] < -57.58
                dominated_cost = all((p[0] <= record['gate_cost'] and p[2] <= record['partial_product_count']) for p in population)
                if promising and not dominated_cost and time.monotonic() + 65 < deadline:
                    import subprocess, sys
                    command = [sys.executable, str(ROOT / 'eval.py'), str(path), '--stimulus-file', str(STIMULUS)]
                    outcome = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
                    if outcome.returncode != 0:
                        record['eval_error'] = outcome.stderr
                    else:
                        record['full'] = json.loads(outcome.stdout)
                        objectives = (record['gate_cost'], record['full']['evm_db'], record['partial_product_count'])
                        record['objectives'] = objectives
                        if objectives[1] < -57.6 and not any(all(x <= y for x, y in zip(p, objectives)) for p in population):
                            if best is None or objectives[0] < best['objectives'][0] or (objectives[0] == best['objectives'][0] and objectives[1] < best['objectives'][1]):
                                best = record
                                manifest['selected'] = number
            except Exception as exc:
                record['error'] = repr(exc)
            manifest['trials'].append(record)
            (trial_dir / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
            print('TRIAL', number, 'width', width, 'cost', record.get('gate_cost'),
                  'screen', record.get('screen', {}).get('evm_db'), 'full', record.get('full', {}).get('evm_db'), flush=True)
    manifest['end_monotonic'] = time.monotonic()
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print('SEARCH DONE', len(manifest['trials']), 'SELECTED', manifest['selected'], flush=True)


if __name__ == '__main__':
    main()
