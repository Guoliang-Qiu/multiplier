"""Deterministic wide-slot partial-product heuristic search; monotonic deadline persisted once."""
import json
import time
import sys
import random
import importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
PARENT = ROOT / 'parent.py'
SEED = 110007

def deadline_record():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    record = {'start': start, 'deadline': start + 30 * 60, 'wall_start': time.time(), 'budget_seconds': 1800, 'seed': SEED}
    CLOCK.write_text(json.dumps(record, indent=2) + '\n')
    return record

def load(path):
    spec = importlib.util.spec_from_file_location('search_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def source_for(deletions, compensation):
    """Preserve parent stages, and add only real slot deletion and local compensation."""
    return PARENT.read_text() + '''\n\n# Wide partial-product mutation: the parent compressor and output stages are unchanged.
_OriginalCandidate = Candidate
class Candidate(_OriginalCandidate):
    def _product_columns(self, a, b, c, d, zero, one):
        columns = super()._product_columns(a, b, c, d, zero, one)
        # Observe retained parent pre-compression semantic signals before deletion.
        observations = {(col, pos): columns[col][pos] for col, pos in %r}
        for col, pos in %r:
            del columns[col][pos]
        for col, op, observations_key in %r:
            if op == 'ONE':
                bit = one
            elif op == 'ID':
                bit = observations[observations_key[0]]
            elif op == 'NOT':
                bit = self._not(observations[observations_key[0]])
            else:
                x, y = (observations[k] for k in observations_key)
                bit = {'AND': self._and, 'OR': self._or, 'XOR': self._xor}[op](x, y)
            columns[col].append(bit)
        return columns

def build_circuit():
    return Candidate()._build_circuit()
''' % (sorted(set(k for _, _, keys in compensation for k in keys)),
           sorted(deletions, reverse=True), compensation)

def metrics(circuit, samples):
    raws = np.asarray(circuit.simulate_many(samples.tolist()), dtype=np.int64)
    ref = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]).astype(float) / 128
    err = ref - np.floor(raws / 128 + .5)
    evm = 20 * np.log10(np.linalg.norm(err) / np.linalg.norm(ref))
    return float(evm), float(np.mean(err * err))

def run():
    record = deadline_record()
    deadline = record['deadline']
    if time.monotonic() >= deadline:
        print('Expired persisted monotonic deadline; no new trials')
        return
    sys.path.insert(0, str(WORK.parent / 'open_question_solver'))
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    stimulus = np.load(WORK / 'stimulus.npy', allow_pickle=False).astype(np.int64)
    rng = random.Random(SEED)
    parent_mod = load(PARENT)
    class Snapshot(parent_mod.Candidate):
        def _compress_columns(self):
            self.original_columns = [col.copy() for col in self._columns]
            super()._compress_columns()
    parent = Snapshot()._build_circuit()
    columns = parent.original_columns
    print('parent slots', sum(map(len, columns)), 'layout', [len(c) for c in columns], flush=True)
    screen = stimulus[np.linspace(0, len(stimulus)-1, 2048, dtype=int)]
    validation = stimulus[np.linspace(0, len(stimulus)-1, 12288, dtype=int)]
    baseline_raw = np.array(parent.simulate_many(screen.tolist()), dtype=np.int64)
    reference = (screen[:, 0] * screen[:, 1] + screen[:, 2] * screen[:, 3]).astype(float) / 128
    table = {}
    ids = set(columns[c][p] for c in range(4, 11) for p in range(len(columns[c])))
    for i in range(0, len(screen), 64):
        packed = _simulate_packed_values(parent, screen[i:i+64].tolist(), input_width=9)
        for node in ids:
            table.setdefault(node, []).extend((packed[node] >> k) & 1 for k in range(min(64, len(screen)-i)))
    table = {n: np.asarray(v, dtype=np.int16) for n, v in table.items()}
    slots = [(c, p) for c in range(4, 11) for p in range(len(columns[c])) if parent.nodes[columns[c][p]].kind not in ('ONE','ZERO')]
    scored = []
    base_err = reference - np.floor(baseline_raw / 128 + .5)
    for s in slots:
        c, p = s
        contrib = (1 << c) * table[columns[c][p]]
        err = reference - np.floor((baseline_raw - contrib) / 128 + .5)
        delta = float(np.mean(err * err) - np.mean(base_err * base_err))
        scored.append((delta, s))
    scored.sort()
    order = [s for _, s in scored]
    manifest = {'seed': SEED, 'deadline': record, 'parent': {'gate_cost':parent.gatecost().total, 'evm_db':-57.61668813404249, 'partial_product_count':parent.partial_product_count}, 'layout':[len(c) for c in columns], 'slot_proxy':[(list(s),d) for d,s in scored], 'trials':[], 'best':None}
    (ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    patterns = []
    for n in (1,2,3,4,5,6,8,10,12,16,20,24):
        patterns.append(order[:n]); patterns.append(list(reversed(order[-n:])))
        for low in (4,5,6,7):
            patterns.append([s for s in order if low <= s[0] <= low+1][:n])
        patterns.append([s for s in order if s[0]%2 == n%2][:n])
    for _ in range(250):
        n = rng.choice((2,3,4,5,6,8,10,12,16,20,24))
        pool = order[:min(len(order), max(n+4, 30))]
        patterns.append(rng.sample(pool, min(n,len(pool))))
    unique = set()
    ranked = []
    for pattern in patterns:
        if time.monotonic() >= deadline: break
        ds = tuple(sorted(set(pattern)))
        if not ds or ds in unique or len(ds) > 24: continue
        unique.add(ds)
        removal = sum((1<<c)*table[columns[c][p]] for c,p in ds)
        retained = [s for s in slots if s not in ds]
        actions = [((), np.zeros(len(screen), dtype=np.int64))]
        for c in range(4, 11):
            actions.append((((c,'ONE',()),), np.full(len(screen),1<<c,dtype=np.int64)))
            for obs in retained:
                actions.append((((c,'ID',(obs,)),), (1<<c)*table[columns[obs[0]][obs[1]]]))
        best_action, best_score = (), float('inf')
        for action, correction in actions:
            if time.monotonic() >= deadline: break
            rounded = np.floor((baseline_raw-removal+correction)/128+.5)
            residual = reference - rounded
            score = np.mean(residual*residual) + .000005*len(action) + .0000002*sum(abs(c-6) for c,_,_ in action)
            if score < best_score: best_score,best_action = score,action
        ranked.append((best_score,ds,best_action))
    ranked.sort(key=lambda x:x[0])
    tested = 0
    best = None
    for proxy,ds,action in ranked:
        if tested >= 80 or time.monotonic() >= deadline - 85: break
        if len(ds)>6 and tested < 10: continue
        trial_dir = ROOT / ('trial_%03d' % tested)
        trial_dir.mkdir(exist_ok=True)
        path = trial_dir / 'candidate.py'
        path.write_text(source_for(ds,action))
        try:
            circuit = load(path).build_circuit()
            circuit.validate()
            small, _ = metrics(circuit, screen)
            cost = circuit.gatecost().total
            count = circuit.partial_product_count
            larger = None
            if small < -57.32 and (best is None or count < best['partial_product_count'] or cost < best['gate_cost']):
                larger,_ = metrics(circuit,validation)
            trial = {'deletions': ds, 'compensation':action, 'proxy':proxy,'screen_evm_db':small,'validation_evm_db':larger,'gate_cost':cost,'partial_product_count':count, 'source':str(path)}
            if larger is not None and larger < -57.58 and cost < 959.2 and count < 90:
                best = trial if best is None or (count,cost,larger) < (best['partial_product_count'],best['gate_cost'],best['validation_evm_db']) else best
                manifest['best'] = best
            manifest['trials'].append(trial)
            print('trial', tested, len(ds), 'cost',cost,'slots',count,'evm',small,larger,'best',best is not None,flush=True)
        except Exception as exc:
            manifest['trials'].append({'deletions':ds,'compensation':action,'error':repr(exc)})
            print('trial error',tested,repr(exc),flush=True)
        tested += 1
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('completed',tested,'best',best,'remaining',deadline-time.monotonic(),flush=True)

if __name__ == '__main__':
    run()
