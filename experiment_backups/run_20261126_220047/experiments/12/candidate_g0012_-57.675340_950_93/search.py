"""Deterministic, deadline-persistent wide partial-product mutation driver.

The proxy uses actual parent semantic slot signals on the fixed stimulus, with
signed column weight, variance, rounded-output crossings, and cone sharing.
Every successful claim is checked on the constructed circuit, not the proxy.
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

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
if CLOCK.exists():
    timing = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    timing = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(timing, indent=2) + '\n')
start, deadline = timing['start'], timing['deadline']
SEED = 120002
STIM = WORKSPACE / 'stimulus.npy'
PARENT = ROOT / 'parent.py'
TARGET = WORKSPACE / 'generations/12/candidate_g0012_0002.py'
MANIFEST = ROOT / 'manifest.json'


def remaining():
    return deadline - time.monotonic()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def describe_source(slots, actions):
    code = PARENT.read_text()
    head, sep, tail = code.partition('    def _product_columns(self, a, b, c, d, zero, one):\n')
    assert sep and tail.endswith('def build_circuit():\n    return Candidate()._build_circuit()\n')
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original (column, position) slots in reverse order; compensate locally."""',
             '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
             '        del columns[4][1]', '        columns[4].append(one)']
    for col, pos in sorted(slots, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col, expr in actions:
        lines.append(f'        columns[{col}].append({expr})')
    lines += ['        return columns', '', '']
    return head + '\n'.join(lines) + 'def build_circuit():\n    return Candidate()._build_circuit()\n'


def metric(circuit, samples):
    inputs = samples.tolist()
    raw = np.asarray(circuit.simulate_many(inputs), dtype=np.int64)
    ref = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]).astype(float) / 128
    residual = ref - np.floor(raw / 128 + 0.5)
    return float(20 * np.log10(np.linalg.norm(residual) / np.linalg.norm(ref))), raw


def semantic_slots(parent, samples):
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    shadow = parent.Candidate()
    a, b, c, d, zero, one = shadow.setup()
    cols = shadow._product_columns_before_compensation(a, b, c, d, zero, one)
    del cols[4][1]
    cols[4].append(one)
    # Pack fixed-stimulus vectors in chunks, evaluating parent semantic signals.
    nodes = {node for col in range(4, 11) for node in cols[col]}
    signals = {node: np.zeros(len(samples), dtype=np.int8) for node in nodes}
    for offset in range(0, len(samples), 64):
        chunk = samples[offset:offset + 64].tolist()
        values = _simulate_packed_values(shadow, chunk, input_width=9)
        for node in nodes:
            signals[node][offset:offset + len(chunk)] = np.fromiter(
                ((values[node] >> j) & 1 for j in range(len(chunk))), dtype=np.int8, count=len(chunk))
    return cols, signals, shadow


def archive():
    records = json.loads((WORKSPACE / 'generations/pareto_archive/archive.json').read_text())['records']
    population = [tuple(r['objectives']) for r in records]
    for path in (WORKSPACE / 'generations/10').glob('candidate_g0010_*.json'):
        obj = json.loads(path.read_text()).get('objectives')
        if obj: population.append(tuple(obj))
    for path in (WORKSPACE / 'generations/11').glob('candidate_g0011_*.json'):
        obj = json.loads(path.read_text()).get('objectives')
        if obj: population.append(tuple(obj))
    return population


def nondominated(x, population):
    return not any(all(a <= b for a, b in zip(other, x)) and any(a < b for a, b in zip(other, x)) for other in population)


def main():
    rng = random.Random(SEED)
    samples = np.load(STIM, mmap_mode='r')
    screening = np.asarray(samples[::257][:4096])
    validation = np.asarray(samples[::43][:24576])
    parent = module(PARENT, 'wide_frozen_parent')
    original = parent.build_circuit()
    baseline_evm, baseline_raw = metric(original, screening)
    cols, signals, shadow = semantic_slots(parent, screening)
    slots = [(col, pos) for col in range(4, 11) for pos, node in enumerate(cols[col]) if node not in (shadow._zero, shadow._one)]
    base_ref = (screening[:, 0]*screening[:, 1]+screening[:, 2]*screening[:, 3]).astype(float)/128
    base_residual = base_ref - np.floor(baseline_raw/128+.5)
    contributions = {(col, pos): (1 << col) * signals[cols[col][pos]].astype(np.int32) for col, pos in slots}
    frequency = {node: sum(col.count(node) for col in cols) for node in signals}
    score_cache = {}

    def proxy(group):
        key = tuple(sorted(group))
        if key not in score_cache:
            subtraction = sum((contributions[s] for s in key), np.zeros(len(screening), dtype=np.int32))
            # A constant-bit action is chosen from a median-weighted signed correction.
            actions = []
            bias = float(np.mean(subtraction))
            choices = sorted(set(range(4, 11)) | {11})
            best = None
            for cc in [()] + [(j,) for j in choices] + [(i,j) for i in choices for j in choices if i <= j]:
                correction = sum((1 << c for c in cc))
                shifted = baseline_raw - subtraction + correction
                residual = base_ref - np.floor(shifted / 128 + .5)
                mse = float(np.mean(residual * residual))
                val = mse + .0003 * len(cc) + .000001 * abs(bias - correction)
                if best is None or val < best[0]:
                    best = (val, cc, mse)
            estimate = best[2]
            cone = sum(1 / frequency[cols[s[0]][s[1]]] for s in key)
            score_cache[key] = (estimate - .00008 * len(key) - .00002 * cone + .00004 * len(best[1]),
                                [(col, 'one') for col in best[1]], estimate)
        return score_cache[key]

    # Seeded greedy expansion, backward deletion, beam proposals and random-restart hill climbing.
    ranked = sorted(slots, key=lambda x: (np.mean(contributions[x] ** 2), x))
    seeds = [(), tuple(ranked[:2])]
    seeds += [tuple(s for s in slots if lo <= s[0] <= hi)[:8] for lo,hi in [(4,5),(5,7),(7,9),(9,10)]]
    by_node = {}
    for s in slots: by_node.setdefault(cols[s[0]][s[1]], []).append(s)
    seeds += [tuple(v) for v in by_node.values() if len(v) >= 2]
    seeds += [tuple(rng.sample(slots, k)) for k in (2,4,6,8,12,16,20,24) for _ in range(3)]
    candidate_groups = set()
    for seed in seeds:
        if remaining() < 100: break
        group = set(seed)
        if len(group) > 24: group = set(sorted(group)[:24])
        candidate_groups.add(tuple(sorted(group)))
        for _ in range(7):
            if remaining() < 100: break
            nearby = rng.sample(slots, min(len(slots), 22))
            options = [(proxy(group | {s})[0], s) for s in nearby if s not in group and len(group) < 24]
            if options:
                group.add(min(options)[1]); candidate_groups.add(tuple(sorted(group)))
            if len(group)>2 and rng.random()<.3:
                group.remove(max(group, key=lambda s: proxy(group-{s})[0])); candidate_groups.add(tuple(sorted(group)))
    # Beam exploration around both low-error and high-savings large patterns.
    beam = [()]
    for depth in range(1,25):
        if remaining() < 100: break
        ext = set()
        for group in beam:
            for s in ranked[:min(30,len(slots))] + rng.sample(slots,min(8,len(slots))):
                if s not in group: ext.add(tuple(sorted((*group,s))))
        beam = sorted(ext, key=lambda g: (proxy(g)[0], g))[:7]
        candidate_groups.update(beam)
    ordered = sorted(candidate_groups, key=lambda g:(proxy(g)[0], -len(g),g))
    # Force diversity in width and original column, not merely proxy sorting.
    selected = []
    for width in (1,2,3,4,6,8,12,16,20,24):
        band = sorted((g for g in candidate_groups if max(1,width-2) <= len(g) <= width), key=lambda g:proxy(g)[0])
        selected.extend(band[:3])
    selected += ordered[:65]
    selected = list(dict.fromkeys(g for g in selected if g and len(g) <= 24))[:80]
    population = archive()
    parent_metrics = {'gate_cost': original.gatecost().total,'evm_db':-57.67533952310306,'partial_product_count':original.partial_product_count}
    journal = {'seed':SEED, 'timing':timing, 'workload':str(STIM),'screening_stride':257,'validation_stride':43,
               'parent':parent_metrics,'parent_screen_evm':baseline_evm, 'columns': [len(c) for c in cols],
               'population_objectives':population,'trials':[], 'selected':None}
    MANIFEST.write_text(json.dumps(journal,indent=2)+'\n')
    best = None
    for group in selected:
        if remaining() < 90 or len(journal['trials']) >= 80: break
        score, actions, estimated = proxy(group)
        trial_id = len(journal['trials'])
        folder = ROOT / f'trial_{trial_id:03d}'
        folder.mkdir(exist_ok=True)
        source = folder / 'candidate.py'
        source.write_text(describe_source(group, actions))
        record = {'id':trial_id,'deletions':group,'compensation':actions,'observations':[], 'proxy':score,
                  'proxy_mse':estimated, 'source':str(source)}
        try:
            circuit = module(source, f'wide_trial_{trial_id}').build_circuit()
            circuit.validate()
            record['gate_cost'] = circuit.gatecost().total
            record['partial_product_count'] = circuit.partial_product_count
            record['screen_evm'], _ = metric(circuit, screening)
            if record['screen_evm'] < -57.47 and remaining() > 80:
                record['validation_evm'], _ = metric(circuit, validation)
            potential = record.get('validation_evm',0) < -57.55 and record['gate_cost'] < 1000 and remaining() > 70
            if potential and (best is None or record['gate_cost'] < best['gate_cost']+20 or len(group)>len(best['deletions'])):
                cmd = [sys.executable,str(WORKSPACE/'eval.py'),str(source),'--stimulus-file',str(STIM)]
                result = subprocess.run(cmd,capture_output=True,text=True,timeout=min(65,max(1,remaining()-10)),cwd=WORKSPACE)
                if result.returncode: raise RuntimeError(result.stderr)
                record['full_eval'] = json.loads(result.stdout)
                x=(record['gate_cost'],record['full_eval']['evm_db'],record['partial_product_count'])
                if x[1] < -57.6 and nondominated(x,population) and (best is None or
                   (x[0] < best['gate_cost'] and x[2] <= best['partial_product_count']) or
                   (x[2] < best['partial_product_count'] and x[0] <= best['gate_cost'])):
                    best=record
                    journal['selected']=trial_id
                    population.append(x)
        except Exception as exc:
            record['failure']=repr(exc)
        journal['trials'].append(record)
        MANIFEST.write_text(json.dumps(journal,indent=2)+'\n')
        print(json.dumps({'id':trial_id,'slots':len(group),'cost':record.get('gate_cost'),
                          'screen':record.get('screen_evm'),'validation':record.get('validation_evm'),
                          'full':record.get('full_eval',{}).get('evm_db'),'remaining':remaining()}),flush=True)
    journal['finished_search_remaining']=remaining()
    MANIFEST.write_text(json.dumps(journal,indent=2)+'\n')


if __name__ == '__main__':
    main()
