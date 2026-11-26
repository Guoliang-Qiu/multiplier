"""Deterministic wide column-deletion screening with persisted monotonic deadline.

Proxy models signed slot contributions and rounding boundaries; only measured
complete circuits determine acceptance. All trials use the fixed workload.
"""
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
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800, 'seed': 120008}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
START, DEADLINE = clock['start'], clock['deadline']
SEED = clock['seed']
PARENT = HERE / 'parent.py'
STIMULUS = ROOT / 'stimulus.npy'
BASE_DELETED = {(3, 0), (3, 1), (4, 1), (4, 3), (4, 5)}
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)


def remaining():
    return DEADLINE - time.monotonic()


def check(reserve=0):
    return remaining() > reserve


def source_for(deleted, compensation):
    text = PARENT.read_text()
    begin = text.index('    def _product_columns(self, a, b, c, d, zero, one):')
    end = text.index('\ndef build_circuit():', begin)
    assert BASE_DELETED <= set(deleted)
    assert len(deleted) <= 24 and len(compensation) <= 8
    insertion = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete original weighted column slots; insert local compensation.

        Original slot positions are deleted descending within each column.
        The inherited product generator provides real pre-compression cells;
        compression and output stages remain precisely the frozen parent.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        for col, pos in %r:
            del columns[col][pos]
        columns[4].append(one)
        columns[4].append(self._or(d[0], d[1]))
''' % (tuple(sorted(deleted, reverse=True)),)
    for col, expression in compensation:
        insertion += '        columns[%d].append(%s)\n' % (col, expression)
    insertion += '        return columns\n'
    return text[:begin] + insertion + text[end:]


def load_parent():
    sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
    spec = importlib.util.spec_from_file_location('frozen_wide_parent', PARENT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def node_arrays(circuit, samples):
    """Vectorized semantic gate evaluation, not a rebuilt circuit."""
    n = len(samples)
    arr = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            arr[circuit.input_ids[bus * 9 + bit]] = ((samples[:, bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(circuit.nodes):
        if arr[i] is not None:
            continue
        ins = node.inputs
        kind = node.kind
        if kind == 'ZERO': arr[i] = np.zeros(n, dtype=np.uint8)
        elif kind == 'ONE': arr[i] = np.ones(n, dtype=np.uint8)
        elif kind == 'NOT': arr[i] = arr[ins[0]] ^ 1
        elif kind == 'AND': arr[i] = arr[ins[0]] & arr[ins[1]]
        elif kind == 'OR': arr[i] = arr[ins[0]] | arr[ins[1]]
        elif kind == 'XOR': arr[i] = arr[ins[0]] ^ arr[ins[1]]
        elif kind == 'MUX_XOR':
            a, b, c, d, e = (arr[j] for j in ins)
            arr[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(kind)
    return arr


def proxy_setup(samples, module):
    obj = module.Candidate()
    a, b, c, d, z, o = obj.setup()
    columns = obj._product_columns_before_compensation(a, b, c, d, z, o)
    nodes = node_arrays(obj, samples)
    parent = module.build_circuit()
    raws = np.asarray(parent.simulate_many(samples.tolist()), dtype=np.int64)
    target = samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]
    candidates = [(col, pos) for col in range(3, 11) for pos in range(len(columns[col]))
                  if (col, pos) not in BASE_DELETED]
    signals = {(col, pos): nodes[columns[col][pos]].astype(np.int64) * (1 << col)
               for col, pos in candidates}
    return signals, raws, target, columns, nodes


def proxy(deleted, comp, signals, raw, target, complexity=0):
    correction = -sum((signals[s] for s in deleted if s in signals), np.zeros(len(raw), dtype=np.int64))
    if comp is not None:
        correction += comp
    err = target / 128. - np.floor((raw + correction) / 128. + 0.5)
    bias = float(np.mean(err))
    variance = float(np.mean((err - bias) ** 2))
    return variance + bias * bias + .0002 * complexity - .00003 * len(deleted)


def rank_search(signals, raw, target, nodes, columns, samples):
    rng = random.Random(SEED)
    options = list(signals)
    # Compact retained semantic observations: input low bits, existing partial cells.
    observations = [('d0', ((samples[:, 3] >> 0) & 1).astype(np.int64), 'd[0]'),
                    ('d1', ((samples[:, 3] >> 1) & 1).astype(np.int64), 'd[1]'),
                    ('c0', ((samples[:, 2] >> 0) & 1).astype(np.int64), 'c[0]'),
                    ('a0', ((samples[:, 0] >> 0) & 1).astype(np.int64), 'a[0]')]
    for col in (6, 7, 8, 9):
        for pos in (0, min(4, len(columns[col]) - 1)):
            node = columns[col][pos]
            # Expressions for the exact retained original cells are only used
            # as observations through simple retained input leaves below.
            if node in (columns[col][0],):
                pass
    sets = []
    # Greedy expansion, beam-search variants, backward removal and seeded restarts.
    for restart in range(10):
        chosen = set(BASE_DELETED)
        order = options[:]
        rng.shuffle(order)
        if restart == 0: order.sort(key=lambda p: (p[0], p[1]))
        if restart == 1: order.sort(key=lambda p: (-p[0], p[1]))
        if restart == 2: order.sort(key=lambda p: (p[1], p[0]))
        for size in range(6, 25):
            if not check(90): return sets, observations
            avail = [x for x in order if x not in chosen]
            if not avail: break
            # Restrict breadth but include bias-ranked and diverse patterns.
            ranked = sorted(avail, key=lambda x: proxy(chosen | {x}, None, signals, raw, target))
            choice = ranked[0] if restart < 4 else rng.choice(ranked[:min(5, len(ranked))])
            chosen.add(choice)
            if size in (6, 8, 10, 12, 16, 20, 24): sets.append(tuple(sorted(chosen)))
        # Backward deletion removes harmful or redundant slots.
        for _ in range(4):
            if not check(90): return sets, observations
            kept = [x for x in chosen if x not in BASE_DELETED]
            if not kept: break
            drop = min(kept, key=lambda x: proxy(chosen - {x}, None, signals, raw, target))
            chosen.remove(drop)
            sets.append(tuple(sorted(chosen)))
    return list(dict.fromkeys(sets)), observations


def compensate(deleted, signals, raw, target, observations):
    """Deterministic beam of constants, shared predicates, and weighted stumps."""
    removed = sum((signals[x] for x in deleted if x in signals), np.zeros(len(raw), dtype=np.int64))
    residual = target - (raw - removed)
    features = [('one', np.ones(len(raw), dtype=np.int64), 'one', 0)]
    features += [(name, values, expr, 1) for name, values, expr in observations]
    for i in range(len(observations)):
        for j in range(i + 1, len(observations)):
            na, va, ea = observations[i]
            nb, vb, eb = observations[j]
            for label, value, expr in [('and', va & vb, 'self._and(%s, %s)' % (ea, eb)),
                                       ('or', va | vb, 'self._or(%s, %s)' % (ea, eb)),
                                       ('xor', va ^ vb, 'self._xor(%s, %s)' % (ea, eb))]:
                features.append((na + label + nb, value, expr, 2))
    # Quantization-aware coordinate descent over repeated or nonconsecutive bits.
    choices = [(col, name, value * (1 << col), expr, fanin)
               for col in range(5, 11) for name, value, expr, fanin in features]
    selected = []
    baseline = proxy(deleted, None, signals, raw, target)
    best = baseline
    for step in range(6):
        if not check(90): break
        ranked = sorted(((proxy(deleted, sum((v for _, _, v, _, _ in selected), np.zeros(len(raw), dtype=np.int64)) + v,
                                signals, raw, target, sum(q[4] for q in selected) + fanin),
                          (col, name, v, expr, fanin))
                         for col, name, v, expr, fanin in choices), key=lambda x: x[0])
        if not ranked or ranked[0][0] >= best: break
        best, selected_choice = ranked[0]
        selected.append(selected_choice)
    return [(col, expr) for col, _, _, expr, _ in selected], best, baseline


def run():
    module = load_parent()
    samples = np.load(STIMULUS, allow_pickle=False).astype(np.int64)
    # The workload itself, never substitute a synthetic/random stimulus.
    screening = samples[::256]
    validation = samples[::32]
    signals, raw, target, columns, nodes = proxy_setup(screening, module)
    sets, observations = rank_search(signals, raw, target, nodes, columns, screening)
    manifest = {'seed': SEED, 'start': START, 'deadline': DEADLINE, 'parent':
                {'cost': 982.0, 'evm_db': -57.72968266051895, 'slots': 91},
                'original_slots': sum(map(len, columns)), 'trials': []}
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    population = [r['objectives'] for r in archive['records']]
    for path in (ROOT / 'generations/10').glob('candidate*.json'):
        data = json.loads(path.read_text())
        if 'objectives' in data: population.append(data['objectives'])
    for path in (ROOT / 'generations/11').glob('candidate*.json'):
        data = json.loads(path.read_text())
        if 'objectives' in data: population.append(data['objectives'])
    print('population', len(population), 'sets', len(sets), 'remaining', remaining(), flush=True)
    seen = set()
    best = None
    ranked = []
    for deleted in sets:
        if not check(90): break
        comp, score, no_comp = compensate(deleted, signals, raw, target, observations)
        ranked.append((score, deleted, comp, no_comp))
    # Favor low proxy but ensure multiple column patterns and wide deletions.
    ranked.sort(key=lambda x: x[0] - .00004 * len(x[1]))
    choices = ranked[:55] + sorted(ranked, key=lambda x: -len(x[1]))[:15]
    for score, deleted, comp, no_comp in choices:
        key = (deleted, tuple(comp))
        if key in seen: continue
        seen.add(key)
        if len(manifest['trials']) >= 80 or not check(100): break
        number = len(manifest['trials'])
        trial = TRIALS / ('trial_%03d' % number)
        trial.mkdir(exist_ok=True)
        source = trial / 'candidate.py'
        source.write_text(source_for(deleted, comp))
        entry = {'id': number, 'deleted': deleted, 'compensation': comp,
                 'observations': [o[0] for o in observations], 'proxy': score,
                 'uncompensated_proxy': no_comp, 'source': str(source)}
        try:
            spec = importlib.util.spec_from_file_location('trial_%d' % number, source)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            circuit = mod.build_circuit()
            circuit.validate()
            cost = circuit.gatecost().total
            entry['cost'] = cost
            entry['slots'] = circuit.partial_product_count
            if entry['slots'] > 94 or len(deleted) > 24: raise ValueError('slot constraint')
            # Deterministic broad screening and larger fixed workload subset.
            data = samples[::256]
            result = np.asarray(circuit.simulate_many(data.tolist()), dtype=np.int64)
            ref = data[:, 0] * data[:, 1] + data[:, 2] * data[:, 3]
            err = ref / 128 - np.floor(result / 128 + .5)
            entry['screen_mse'] = float(np.mean(err * err))
            if entry['screen_mse'] > .110 or cost > 990:
                entry['stage'] = 'screen'
            elif check(90):
                data = validation
                result = np.asarray(circuit.simulate_many(data.tolist()), dtype=np.int64)
                ref = data[:, 0] * data[:, 1] + data[:, 2] * data[:, 3]
                err = ref / 128 - np.floor(result / 128 + .5)
                entry['validation_mse'] = float(np.mean(err * err))
                if entry['validation_mse'] > .107 or (best and cost >= best['cost'] and entry['slots'] >= best['slots']):
                    entry['stage'] = 'validation'
                elif check(100):
                    env = dict(os.environ, OPEN_QUESTION_SOLVER_ROOT=str(ROOT.parent / 'open_question_solver'))
                    cost_cmd = subprocess.run([sys.executable, str(ROOT / 'gate_cost.py'), str(source)],
                                              capture_output=True, text=True, timeout=max(10, remaining()-65), env=env, check=True)
                    entry['gate_cost_tool'] = json.loads(cost_cmd.stdout)
                    ev = subprocess.run([sys.executable, str(ROOT / 'eval.py'), str(source),
                                         '--stimulus-file', str(STIMULUS)], capture_output=True,
                                        text=True, timeout=max(10, remaining()-50), env=env, check=True)
                    entry['evaluation'] = json.loads(ev.stdout)
                    entry['stage'] = 'full'
                    entry['objectives'] = [cost, entry['evaluation']['evm_db'], entry['slots']]
                    entry['nondominated'] = entry['evaluation']['evm_db'] < -57.6 and not any(
                        all(p[i] <= entry['objectives'][i] for i in range(3)) for p in population)
                    if entry['nondominated'] and (best is None or cost < best['cost']):
                        best = {'source': str(source), 'cost': cost, 'slots': entry['slots'],
                                'evm_db': entry['evaluation']['evm_db'], 'id': number}
                        manifest['best'] = best
                    print('FULL', number, entry['objectives'], entry['nondominated'], flush=True)
        except Exception as exc:
            entry['error'] = repr(exc)
            print('ERROR', number, repr(exc), flush=True)
        manifest['trials'].append(entry)
        (trial / 'metrics.json').write_text(json.dumps(entry, indent=2) + '\n')
        (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if number % 10 == 0: print('progress', number, 'remaining', remaining(), flush=True)
    manifest['remaining_at_stop'] = remaining()
    (HERE / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('done', len(manifest['trials']), best, 'remaining', remaining(), flush=True)


if __name__ == '__main__':
    if check(100): run()
    else: print(json.dumps({'deadline': DEADLINE, 'remaining': remaining()}))
