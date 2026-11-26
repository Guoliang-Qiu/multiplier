"""Deterministic bounded wide partial-product mutation; no generated workload."""
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'search_clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'seed': 150007}, indent=2) + '\n')
CLOCK_DATA = json.loads(CLOCK.read_text())

def remaining():
    return CLOCK_DATA['deadline'] - time.monotonic()

sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
SOURCE = HERE / 'parent.py'
ORIGINAL = SOURCE.read_text()
ANCHOR = ORIGINAL.index('    def _product_columns(self, a, b, c, d, zero, one):\n')
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
SAMPLES = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']
POPULATION = [r['objectives'] for r in ARCHIVE]
RNG = random.Random(CLOCK_DATA['seed'])


def load(path):
    spec = importlib.util.spec_from_file_location('trial_module', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def node_values(circuit, samples):
    """Vectorized semantic evaluation of only the fixed evaluator stimulus."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    values[circuit._zero] = np.zeros(n, dtype=np.bool_)
    values[circuit._one] = np.ones(n, dtype=np.bool_)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[bus * 9 + bit]] = ((samples[:, bus] >> bit) & 1).astype(np.bool_)
    for i, node in enumerate(circuit.nodes):
        if values[i] is not None:
            continue
        x = [values[j] for j in node.inputs]
        if node.kind == 'NOT': values[i] = ~x[0]
        elif node.kind == 'AND': values[i] = x[0] & x[1]
        elif node.kind == 'OR': values[i] = x[0] | x[1]
        elif node.kind == 'XOR': values[i] = x[0] ^ x[1]
        elif node.kind == 'MUX_XOR': values[i] = x[4] ^ ((x[0] & x[1]) | (x[2] & x[3]))
        else: raise ValueError((i, node.kind))
    return values


def metrics(circuit, samples):
    v = node_values(circuit, samples)
    raw = np.zeros(len(samples), dtype=np.int64)
    for bit, i in enumerate(circuit.output_ids): raw += v[i].astype(np.int64) << bit
    raw -= ((raw >> 18) & 1) << 19
    reference = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]).astype(np.float64) / 128
    error = reference - np.floor(raw / 128 + .5)
    evm = 20 * np.log10(np.linalg.norm(error) / np.linalg.norm(reference))
    return {'evm_db': float(evm), 'mae': float(np.mean(abs(error))), 'bias': float(np.mean(reference - raw / 128))}, raw


def source_for(deletions, compensation):
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original weighted slots; add explicit local correction bits."""',
             '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for col, pos in sorted(deletions, reverse=True): lines.append(f'        del columns[{col}][{pos}]')
    for col, expr in compensation:
        lines.append(f'        columns[{col}].append({expr})')
    lines += ['        return columns', '', 'def build_circuit():', '    return Candidate()._build_circuit()', '']
    return ORIGINAL[:ANCHOR] + '\n'.join(lines)


def dominance(x, y):
    return all(a <= b + 1e-9 for a,b in zip(x,y)) and any(a < b - 1e-9 for a,b in zip(x,y))


def main():
    parent = load(SOURCE).Candidate()
    buses = parent.setup()
    columns = parent._product_columns_before_compensation(*buses)
    print('columns', [len(c) for c in columns], 'precomp_slots', sum(map(len, columns)), flush=True)
    parents = load(SOURCE).build_circuit()
    indices = np.arange(0, len(SAMPLES), 256)
    screen = SAMPLES[indices]
    validation = SAMPLES[np.arange(0, len(SAMPLES), 32)]
    pv = node_values(parent, screen)
    pval, praw = metrics(parents, screen)
    ref = screen[:, 0] * screen[:, 1] + screen[:, 2] * screen[:, 3]
    # Honor signed weighting while judging rounded error and quantization boundaries.
    slots = [(col, pos) for col in range(4, 11) for pos in range(len(columns[col]))]
    vectors = {s: pv[columns[s[0]][s[1]]].astype(np.float64) * (1 << s[0]) for s in slots}
    order = sorted(slots, key=lambda s: (np.mean(vectors[s]) / 128, s[0], s[1]))
    pool = order[:22] + order[-12:]
    base_residual = ref - praw
    visited = set()
    manifest = {'seed': CLOCK_DATA['seed'], 'start': CLOCK_DATA['start'], 'deadline': CLOCK_DATA['deadline'],
                'parent': {'objectives': [952., -57.65402447296011, 91], 'screen': pval, 'columns': [len(c) for c in columns]},
                'trials': [], 'shortlist': []}
    candidate_sets = []
    # Progressive contiguous columns, sparse groups, repeated nodes, bias ranking, seeded restarts.
    for size in [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]:
        for offset in range(0, len(pool), max(1, size // 2)):
            candidate_sets.append(tuple(sorted(pool[offset:offset + size])))
        for _ in range(8):
            candidate_sets.append(tuple(sorted(RNG.sample(slots, min(size, len(slots))))))
    repeats = {}
    for s in slots: repeats.setdefault(columns[s[0]][s[1]], []).append(s)
    candidate_sets += [tuple(sorted(group[:24])) for group in repeats.values() if len(group) >= 2]
    candidate_sets += [tuple(sorted(s for s in slots if lo <= s[0] <= hi)[:24]) for lo,hi in [(4,5),(4,6),(5,7),(6,8),(7,9),(8,10)]]
    ranked = []
    for deletion in candidate_sets:
        if not deletion or deletion in visited or len(deletion) > 24: continue
        visited.add(deletion)
        delta = sum((vectors[s] for s in deletion), np.zeros(len(screen)))
        # Deterministic coordinate choices of up to 8 correction bits, including repeated/nonconsecutive columns.
        options = [(col, 'one', np.full(len(screen), 1 << col, dtype=np.float64)) for col in range(4, 11)]
        options += [(col, f'self._and({bus}[{bit}], {other}[{k}])',
                     ((screen[:, j] >> bit) & 1) * ((screen[:, jj] >> k) & 1) * (1 << col))
                    for col in (5,6,7,8,9,10) for bus,j,other,jj in [('a',0,'b',1),('c',2,'d',3)]
                    for bit,k in [(0,0),(1,0),(0,1),(2,0),(1,1)]]
        corr = np.zeros(len(screen))
        chosen = []
        for iteration in range(8):
            if remaining() < 75: break
            def loss(d):
                err = ref / 128 - np.floor((praw + d) / 128 + .5)
                return np.mean(err * err)
            current = loss(corr - delta)
            best = min(options, key=lambda opt: loss(corr + opt[2] - delta) + .000002 * (len(chosen) + 1))
            newloss = loss(corr + best[2] - delta)
            if newloss >= current - .000002: break
            corr += best[2]
            chosen.append((best[0], best[1]))
        proxy = float(np.mean((ref / 128 - np.floor((praw + corr - delta) / 128 + .5)) ** 2))
        proxy += .000004 * len(chosen) - .000002 * len(deletion)
        ranked.append((proxy, deletion, chosen))
    ranked.sort(key=lambda x: x[0])
    print('proxy_candidates', len(ranked), 'best', [(r[0],len(r[1]),r[2]) for r in ranked[:5]], flush=True)
    # Screen diverse widths rather than letting one local family monopolize trials.
    selected = []
    for width in [1,2,3,4,6,8,10,12,16,20,24]:
        selected.extend([r for r in ranked if len(r[1]) == width][:6])
    selected.extend(ranked[:16])
    seen = set()
    for proxy, deletion, compensation in selected:
        if remaining() < 85 or len(manifest['trials']) >= 80: break
        if deletion in seen: continue
        seen.add(deletion)
        index = len(manifest['trials'])
        directory = TRIALS / f'{index:03d}'
        directory.mkdir(exist_ok=True)
        path = directory / 'candidate.py'
        path.write_text(source_for(deletion, compensation))
        try:
            circuit = load(path).build_circuit()
            circuit.validate()
            cost = circuit.gatecost().total
            small, _ = metrics(circuit, screen)
            objective = [cost, small['evm_db'], circuit.partial_product_count]
            record = {'deletions': deletion, 'compensation': compensation, 'proxy': proxy, 'screen': small,
                      'cost': cost, 'slots': circuit.partial_product_count, 'source': str(path)}
            if small['evm_db'] < -57.55 and cost < 955 and circuit.partial_product_count < 92 and remaining() > 75:
                medium, _ = metrics(circuit, validation)
                record['validation'] = medium
                if medium['evm_db'] < -57.60 and not any(dominance(p, [cost, medium['evm_db'], circuit.partial_product_count]) for p in POPULATION):
                    manifest['shortlist'].append(record)
            manifest['trials'].append(record)
            print('trial',index, 'deletions',len(deletion),'comp',len(compensation), 'objective', objective, 'validation',record.get('validation'), flush=True)
        except Exception as exc:
            manifest['trials'].append({'deletions': deletion, 'compensation': compensation, 'exception': repr(exc)})
            print('trial',index,'error',repr(exc),flush=True)
        (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('completed',len(manifest['trials']),'shortlisted',len(manifest['shortlist']),'remaining',remaining(),flush=True)

def refine_parent():
    """Backward/neighbor search retaining the parent's exact correction structure."""
    manifest_path = HERE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    base = ((4,1),(4,4),(10,10))
    neighbors = [[(10,9)],[(5,6)],[(4,2)],[(10,4)],[(9,4)],[(4,0)],[(10,3)]]
    screen = SAMPLES[::256]
    validation = SAMPLES[::32]
    for extra in neighbors:
        if remaining() < 85 or len(manifest['trials']) >= 80: break
        deletion = sorted(base + tuple(extra), reverse=True)
        index = len(manifest['trials'])
        directory = TRIALS / f'{index:03d}'
        directory.mkdir(exist_ok=True)
        path = directory / 'candidate.py'
        compensation = [(10,'one'),(5,'one')]
        path.write_text(source_for(deletion, compensation))
        circuit = load(path).build_circuit()
        circuit.validate()
        small, _ = metrics(circuit, screen)
        cost = circuit.gatecost().total
        record = {'deletions': deletion, 'compensation': compensation, 'source': str(path), 'cost': cost,
                  'slots': circuit.partial_product_count, 'screen': small, 'parent_refinement': True}
        if small['evm_db'] < -57.55 and remaining() > 85:
            medium, _ = metrics(circuit, validation)
            record['validation'] = medium
            if medium['evm_db'] < -57.60 and not any(dominance(p, [cost, medium['evm_db'], circuit.partial_product_count]) for p in POPULATION):
                manifest['shortlist'].append(record)
        manifest['trials'].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print('refine',index,record,flush=True)
    print('completed',len(manifest['trials']),'shortlist',len(manifest['shortlist']), 'remaining',remaining(),flush=True)

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'refine': refine_parent()
    else: main()
