"""Deterministic bounded wide partial-product mutation on the configured workload.

Search-clock state is durable and NEVER reset on restart. This driver never
launches subprocesses or background tasks during screening. Full verification
is performed separately with the workspace's authoritative command-line tools.
"""
import importlib.util
import json
import math
import random
import time
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOLVER = ROOT.parent / 'open_question_solver'
sys.path.insert(0, str(SOLVER))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import OUT_TOTAL

CLOCK = HERE / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
    start, deadline = clock['start'], clock['deadline']
else:
    start = time.monotonic()
    deadline = start + 1800
    CLOCK.write_text(json.dumps({'start': start, 'deadline': deadline, 'seed': 15000}, indent=2) + '\n')
SEED = 15000
rng = random.Random(SEED)
SOURCE = (HERE / 'parent.py').read_text()
STIM = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
ARCHIVE = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
POPULATION = [r['objectives'] for r in ARCHIVE['records']]
MANIFEST = HERE / 'search_manifest.json'
records = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []


def left():
    return deadline - time.monotonic()


def check():
    if left() <= 0:
        raise TimeoutError('Original monotonic search deadline passed')


def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Candidate


Parent = load(HERE / 'parent.py')
probe = Parent()
a, b, c, d, zero, one = probe.setup()
columns = probe._product_columns(a, b, c, d, zero, one)
slots = [(col, pos, nid) for col, bucket in enumerate(columns) for pos, nid in enumerate(bucket)
         if 4 <= col <= 10 and nid not in (zero, one)]
(HERE / 'original_columns.json').write_text(json.dumps({str(k): [
    {'position': j, 'node': int(n), 'kind': probe.nodes[n].kind}
    for j, n in enumerate(v)] for k, v in enumerate(columns)}, indent=2) + '\n')
assert sum(map(len, columns)) == 92

# Static semantic value of each genuine, original pre-compression signal.
def signal_values(circ, sample):
    n = len(sample)
    vals = [None] * len(circ.nodes)
    bus = {key: sample[:, k].astype(np.int64, copy=False)
           for k, key in enumerate(('IN_A', 'IN_B', 'IN_C', 'IN_D'))}
    counters = dict.fromkeys(bus, 0)
    for i, node in enumerate(circ.nodes):
        kind = node.kind
        if kind == 'ZERO': v = np.zeros(n, dtype=np.bool_)
        elif kind == 'ONE': v = np.ones(n, dtype=np.bool_)
        elif kind in bus:
            bit = counters[kind]
            counters[kind] += 1
            v = ((bus[kind] >> bit) & 1).astype(np.bool_)
        else:
            t = [vals[j] for j in node.inputs]
            if kind == 'NOT': v = ~t[0]
            elif kind == 'AND': v = t[0] & t[1]
            elif kind == 'OR': v = t[0] | t[1]
            elif kind == 'XOR': v = t[0] ^ t[1]
            elif kind == 'MUX_XOR': v = t[4] ^ ((t[0] & t[1]) | (t[2] & t[3]))
            else: raise ValueError(kind)
        vals[i] = v
    return vals


# Stage-one proxy reuses original signal semantics; its residual model is an
# approximation, not a proof about the nonlinear parent compressor.
subset = np.asarray(STIM[::256]).copy()
large = np.asarray(STIM[::32]).copy()
values = signal_values(probe, subset)
baseline = Parent()._build_circuit()
base_raw = np.asarray(baseline.simulate_many(subset.tolist()), dtype=np.int64)
reference = (subset[:, 0]*subset[:, 1] + subset[:, 2]*subset[:, 3]).astype(np.float64) / 128
norm = float(np.mean(reference**2))
slot_index = {(col, pos): nid for col, pos, nid in slots}
slot_weights = {key: values[nid].astype(np.int64) * (1 << key[0]) for key, nid in slot_index.items()}
# Newly reachable logic has a meaningful gate cost, but never assume that
# saved slots have disjoint cones: actual cost is checked for each trial.
use = {}
for col, bucket in enumerate(columns):
    for nid in bucket: use[nid] = use.get(nid, 0) + 1


def trial_source(deleted, compensation):
    # The parent stages are left byte-for-byte unchanged; only replace its
    # construction-time partial-product tail. All indices refer to the frozen
    # ORIGINAL columns, and are removed in reverse position order.
    head = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
    code = ['    def _product_columns(self, a, b, c, d, zero, one):',
            '        """Remove original column slots and insert local Boolean compensation."""',
            '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
            '        for col, pos in sorted(' + repr(tuple(sorted(deleted))) + ', reverse=True):',
            '            del columns[col][pos]']
    for col, action in compensation:
        if action[0] == 'one': expr = 'one'
        elif action[0] == 'slot': expr = 'columns[%d][%d]' % (action[1], action[2])
        else:
            op, x, y = action
            expr = 'self._%s(columns[%d][%d], columns[%d][%d])' % (
                op.lower(), x[0], x[1], y[0], y[1])
        code.append('        columns[%d].append(%s)' % (col, expr))
    code += ['        return columns', '', 'def build_circuit():',
             '    return Candidate()._build_circuit()', '']
    return head + '\n'.join(code)


# Compensation predicates are expressed using immutable original column
# indices through capture-before-deletion, rather than post-removal positions.
def render(deleted, compensation):
    head = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
    code = ['    def _product_columns(self, a, b, c, d, zero, one):',
            '        """Delete frozen original slots and add at most eight local correction bits."""',
            '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    refs = sorted({p for _, act in compensation for p in
                   ([] if act[0] == 'one' else [act[1]] if act[0] == 'slot' else [act[1],act[2]])})
    for k, (col, pos) in enumerate(refs):
        code.append(f'        obs_{k} = columns[{col}][{pos}]')
    for col, pos in sorted(deleted, reverse=True):
        code.append(f'        del columns[{col}][{pos}]')
    def var(p): return 'obs_' + str(refs.index(p))
    for col, act in compensation:
        if act[0] == 'one': expr = 'one'
        elif act[0] == 'slot': expr = var(act[1])
        else: expr = 'self._%s(%s, %s)' % (act[0], var(act[1]), var(act[2]))
        code.append(f'        columns[{col}].append({expr})')
    code += ['        return columns', '', 'def build_circuit():',
             '    return Candidate()._build_circuit()', '']
    return head + '\n'.join(code)


def action_value(act):
    if act[0] == 'one': return np.ones(len(subset), np.int64)
    if act[0] == 'slot': return values[slot_index[act[1]]].astype(np.int64)
    x = values[slot_index[act[1]]]
    y = values[slot_index[act[2]]]
    return {'and': np.logical_and, 'or': np.logical_or, 'xor': np.logical_xor}[act[0]](x,y).astype(np.int64)


def proxy(deleted, compensation):
    delta = -sum((slot_weights[p] for p in deleted), np.zeros(len(subset), np.int64))
    for col, act in compensation: delta += action_value(act) * (1 << col)
    rounded = np.floor((base_raw + delta) / 128 + .5)
    mse = float(np.mean((reference-rounded)**2))
    score = 10 * math.log10(mse / norm)
    bias = float(delta.mean())
    variance = float(delta.var())
    # Prioritize observed rounded error, then compactness; full circuit metrics
    # determine acceptance, never this score.
    rank = score + .006 * len(compensation) - .001 * len(deleted)
    return rank, score, bias, variance


def options(deleted):
    ds = tuple(sorted(deleted))
    candidates = [((), proxy(ds, ()))]
    residual = sum((slot_weights[p] for p in ds), np.zeros(len(subset), np.int64))
    mean = float(residual.mean())
    for col in range(4, 11):
        if (1 << col) > 3 * max(mean, 1): continue
        candidates.append((((col, ('one',)),), proxy(ds, ((col, ('one',)),))))
    for p in ds:
        if p[0] > 8: continue
        candidates.append((((p[0], ('slot', p)),), proxy(ds, ((p[0], ('slot', p)),))))
    # Evaluate shared OR/AND/XOR observation predicates and nearest weighted
    # actions, including repeated/nonconsecutive correction columns.
    observed = sorted(set(ds) | set(sorted(slot_index, key=lambda p: p[0])[:15]))
    observed = observed[:18]
    for x in observed:
        for y in observed:
            if y <= x: continue
            for op in ('and', 'or', 'xor'):
                act = (op, x, y)
                for col in range(4, 9):
                    if col > max(p[0] for p in ds) + 1: continue
                    comp = ((col, act),)
                    candidates.append((comp, proxy(ds, comp)))
    candidates.sort(key=lambda v: v[1][0])
    beam = candidates[:5]
    for _ in range(2):
        check()
        expanded = list(beam)
        for comps, _ in beam[:3]:
            if len(comps) >= 3: continue
            for col in range(4, 9):
                for act in [('one',)] + [('slot', p) for p in observed[:12]]:
                    trial = comps + ((col, act),)
                    expanded.append((trial, proxy(ds, trial)))
        expanded.sort(key=lambda v: v[1][0])
        beam = expanded[:5]
    return beam


def dominates(pop, obj):
    return any(all(x <= y + 1e-8 for x, y in zip(p, obj)) and
               any(x < y - 1e-8 for x, y in zip(p, obj)) for p in pop)


def screen(ds, comp, rank):
    check()
    if len(records) >= 80 or len(ds) > 24 or len(comp) > 8: return
    t = len(records)
    trialdir = HERE / ('trial_%03d' % t)
    trialdir.mkdir(exist_ok=True)
    path = trialdir / 'candidate.py'
    path.write_text(render(ds, comp))
    rec = {'index':t, 'deletions':sorted(ds), 'compensation':comp,
           'observations':sorted({str(p) for _, act in comp for p in
                    ([] if act[0]=='one' else [act[1]] if act[0]=='slot' else [act[1],act[2]])}),
           'seed':SEED,'proxy':rank,'remaining_at_start':left()}
    try:
        circuit = load(path)()._build_circuit()
        circuit.validate()
        cost = circuit.gatecost().total
        count = circuit.partial_product_count
        rec.update(gate_cost=cost,partial_product_count=count)
        if cost >= 960 or count >= 92:
            rec['status'] = 'screened_cost'
        else:
            raw = np.asarray(circuit.simulate_many(subset.tolist()), np.int64)
            mse = float(np.mean((reference-np.floor(raw/128+.5))**2))
            evm = 10*math.log10(mse/norm)
            rec['screen_evm'] = evm
            if evm < -57.57 and left() > 120:
                full = large
                ref = ((full[:,0]*full[:,1]+full[:,2]*full[:,3])/128).astype(float)
                raw = np.asarray(circuit.simulate_many(full.tolist()), np.int64)
                evm_large = 10*math.log10(np.mean((ref-np.floor(raw/128+.5))**2)/np.mean(ref**2))
                rec['validation_evm'] = evm_large
                rec['status'] = 'shortlisted' if evm_large < -57.61 else 'rejected_validation'
            else: rec['status']='rejected_screen'
    except Exception as exc:
        rec.update(status='error',error=repr(exc))
    records.append(rec)
    (trialdir / 'metrics.json').write_text(json.dumps(rec,indent=2)+'\n')
    MANIFEST.write_text(json.dumps(records,indent=2)+'\n')
    print(t,rec['status'],cost if 'gate_cost' in rec else '?',
          rec.get('screen_evm'), rec.get('validation_evm'),len(ds),len(comp),flush=True)


def main():
    print('deadline remaining',left(),'slots',len(slots),'population',len(POPULATION),flush=True)
    # Weighted deletion ranking, sparse and contiguous variants. Greedy beam
    # and random-restart hill climbing use the same quantization-aware proxy.
    pool = [p for p in slot_index if p[0] <= 8]
    pool.sort(key=lambda p:(p[0], slot_weights[p].mean(),p[1]))
    sets = set()
    for p in pool: sets.add((p,))
    for n in (2,3,4,5,6,8,10,12,16,20,24):
        for i in range(0,len(pool),max(1,n//3)):
            s=tuple(sorted(pool[i:i+n]))
            if len(s)==n: sets.add(s)
        for seed in range(12):
            check()
            chosen=tuple(sorted(rng.sample(pool,min(n,len(pool)))))
            for _ in range(3):
                check()
                old=proxy(chosen,())[0]
                candidates=[]
                for j in range(12):
                    k=rng.choice(chosen)
                    q=rng.choice(pool)
                    nxt=tuple(sorted((set(chosen)-{k})|{q}))
                    if len(nxt)==n:
                        candidates.append((proxy(nxt,())[0],nxt))
                if candidates:
                    v,s=min(candidates)
                    if v<old: chosen=s
            sets.add(chosen)
    # Forward greedy beam and backward deletion from wide high-scoring starts.
    beam=[((),0)]
    for depth in range(1,25):
        check()
        nxt=[]
        for s,_ in beam[:6]:
            for p in pool:
                if p not in s:
                    v=tuple(sorted(s+(p,)))
                    nxt.append((v,proxy(v,())[0]))
        beam=sorted(nxt,key=lambda z:z[1])[:6]
        for s,_ in beam: sets.add(s)
    ordered = sorted(sets,key=lambda ds:(len(ds)//3, proxy(ds,())[0]))
    # Wider sizes get priority after each progressive tier, not exclusively
    # those for which the proxy predicts little uncorrected error.
    for ds in ordered:
        check()
        if len(records)>=80 or left()<110: break
        beam=options(ds)
        for comp, rank in beam[:2]:
            check()
            if len(records)>=80 or left()<110: break
            if rank[1] > -53 and len(ds)>3: continue
            screen(ds,comp,rank)
    print('completed trials',len(records),'remaining',left(),flush=True)

if __name__=='__main__':
    try: main()
    except TimeoutError as exc: print(str(exc),flush=True)
