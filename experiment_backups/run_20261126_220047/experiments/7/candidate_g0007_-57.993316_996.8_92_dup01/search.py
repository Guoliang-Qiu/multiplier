"""Deterministic bounded heuristic partial-product search, fixed-workload only."""
import importlib.util
import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLOCK = HERE / 'search_clock.json'
PARENT = HERE / 'parent.py'
STIMULUS = Path('/home/guoliang/multiplier/stimulus.npy')
SEED = 7004


def clock():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    record = {'start': start, 'deadline': start + 30 * 60, 'wall_start': time.time()}
    CLOCK.write_text(json.dumps(record, indent=2) + '\n')
    return record


def load(path):
    spec = importlib.util.spec_from_file_location('trial_' + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def source(slots, compensation):
    text = PARENT.read_text()
    begin = text.index('    def _product_columns(self, a, b, c, d, zero, one):')
    end = text.index('\ndef build_circuit():', begin)
    extra = '''        # Wide mutation: delete original parent slots in descending position order.
        # Local Boolean compensation is inserted before the inherited compressor.
'''
    bycol = {}
    for col, pos in slots:
        bycol.setdefault(col, []).append(pos)
    for col, positions in sorted(bycol.items()):
        for pos in sorted(positions, reverse=True):
            extra += f'        del columns[{col}][{pos}]\n'
    for col, obs in compensation:
        # Observations are retained semantic pre-compression bits, not post-build signals.
        if obs is None:
            expression = 'one'
        else:
            ocol, opos, inverted = obs
            expression = f'columns[{ocol}][{opos}]'
            if inverted:
                expression = f'self._not({expression})'
        extra += f'        columns[{col}].append({expression})\n'
    method = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Mutate original weighted columns with explicit local correction."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        # Preserve every parent deletion and compensation term without alteration.
        del columns[3][1]
        del columns[3][0]
        columns[4].append(self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        columns[4].append(zero)
        del columns[4][6]
''' + extra + '''        return columns
'''
    return text[:begin] + method + text[end:]


def main():
    record = clock()
    deadline = record['deadline']
    rng = random.Random(SEED)
    samples = np.load(STIMULUS, mmap_mode='r')
    broad = samples[::251][:4096].astype(np.int64)
    validation = samples[::29][:32768].astype(np.int64)
    base = load(PARENT)
    parent = base.build_circuit()
    original = {}
    class Observe(base.Candidate):
        def _product_columns(self, *args):
            cols = super()._product_columns(*args)
            original.update({j: [(i, self.nodes[n].kind) for i, n in enumerate(cols[j])]
                             for j in range(11)})
            return cols
    Observe()._build_circuit()
    slots = [(col, pos) for col in range(4, 11) for pos, kind in original[col]
             if kind != 'ONE']
    # Signed weighted contribution estimate: E[bit] * 2^column. All
    # nonconstant Boolean nodes are roughly balanced; bias compensation is
    # subsequently judged by rounded-output simulation, never by this proxy.
    weights = {(c, p): 2**c for c, p in slots}
    patterns = []
    for c in (4, 5, 6, 7, 8, 9, 10):
        row = [(x, p) for x, p in slots if x == c]
        for n in (1, 2, 3, 4, 6, 8):
            if n <= len(row):
                patterns.extend([tuple(row[:n]), tuple(row[-n:])])
    ranked = sorted(slots, key=lambda z: (weights[z], original[z[0]][z[1]][1] != 'MUX_XOR', z))
    for n in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24):
        patterns.append(tuple(ranked[:n]))
        patterns.append(tuple(sorted(slots, key=lambda z: (z[0] + ((z[1]*7)%5), z[1]))[:n]))
    # Seeded greedy expansions and diverse sparse/random-restart large sets.
    for k in range(40):
        if time.monotonic() >= deadline:
            break
        count = rng.choice((2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24))
        pool = [s for s in slots if s[0] <= rng.choice((6, 7, 8, 9, 10))]
        patterns.append(tuple(rng.sample(pool, min(count, len(pool)))))
    seen = set()
    ordered = []
    for pattern in patterns:
        key = tuple(sorted(set(pattern)))
        if key and key not in seen and len(key) <= 24:
            seen.add(key)
            ordered.append(key)
    # The rounded output boundary at raw bit 7 makes low columns unusually
    # cheap. Prioritize removed-slot count, low weighted variance, and reuse.
    ordered.sort(key=lambda s: (sum(weights[x]**2 for x in s) / (len(s)**0.8),
                                -len(s), s))
    out = HERE / 'trials'
    out.mkdir(exist_ok=True)
    archive = json.loads(Path('/home/guoliang/multiplier/generations/pareto_archive/archive.json').read_text())['records']
    population = [x['objectives'] for x in archive]
    manifest = {'clock': record, 'seed': SEED, 'parent': {'gate_cost': parent.gatecost().total,
                 'partial_product_count': parent.partial_product_count,
                 'evm_db': -57.99331559074916}, 'original_columns': original,
                'archive_objectives': population, 'trials': [], 'finalists': []}
    denom_b = np.mean(((broad[:,0]*broad[:,1] + broad[:,2]*broad[:,3])/128.)**2)
    denom_v = np.mean(((validation[:,0]*validation[:,1] + validation[:,2]*validation[:,3])/128.)**2)
    def evm(circuit, data, denom):
        raw = np.asarray(circuit.simulate_many(data.tolist()), dtype=np.int64)
        reference = (data[:,0]*data[:,1] + data[:,2]*data[:,3])/128.
        err = reference - np.floor(raw/128. + .5)
        return 10 * math.log10(np.mean(err*err)/denom), float(np.mean(err)), float(np.mean(err*err))
    baseline_b = evm(parent, broad, denom_b)
    baseline_v = evm(parent, validation, denom_v)
    manifest['parent']['broad'] = baseline_b
    manifest['parent']['validation'] = baseline_v
    count = 0
    for deletion in ordered:
        if time.monotonic() >= deadline or count >= 80:
            break
        # Coordinate descent over constant actions and one retained semantic
        # observation; nonconsecutive/repeated columns are allowed.
        proposals = [()]
        weighted = sum(weights[x]*.5 for x in deletion)
        for col in (4, 5, 6, 7, 8):
            if time.monotonic() >= deadline:
                break
            proposals.extend([((col, None),), ((col, None), (col, None))])
        if weighted > 32:
            proposals.extend([((4, None), (5, None)), ((5, None), (6, None)),
                              ((6, None), (7, None))])
        best = None
        for comp in proposals:
            if time.monotonic() >= deadline or count >= 80:
                break
            count += 1
            trial = out / f'trial_{count:03d}'
            trial.mkdir()
            code = trial / 'candidate.py'
            code.write_text(source(deletion, comp))
            item = {'number': count, 'deletions': deletion, 'compensation': comp,
                    'proxy_weight': weighted, 'proxy_variance': sum(weights[x]**2 for x in deletion)/4,
                    'source': str(code)}
            try:
                circuit = load(code).build_circuit()
                circuit.validate()
                item['gate_cost'] = circuit.gatecost().total
                item['partial_product_count'] = circuit.partial_product_count
                item['broad'] = evm(circuit, broad, denom_b)
                # Validate when competitive at the rounding boundary.
                if item['broad'][0] < -57.40 and (best is None or item['broad'][0] < best['broad'][0]+.15):
                    if time.monotonic() + 6 < deadline:
                        item['validation'] = evm(circuit, validation, denom_v)
                        if item['validation'][0] < -57.58:
                            item['promising'] = True
                            manifest['finalists'].append(item['number'])
                if best is None or item['broad'][0] < best['broad'][0]:
                    best = item
            except Exception as exc:
                item['failure'] = repr(exc)
            manifest['trials'].append(item)
            (trial / 'metrics.json').write_text(json.dumps(item, indent=2) + '\n')
            (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    manifest['search_end'] = time.monotonic()
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'count': count, 'finalists': manifest['finalists'],
                      'remaining_seconds': deadline-time.monotonic()}))

if __name__ == '__main__':
    main()
