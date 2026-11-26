"""Deterministic, deadline-limited wide partial-product deletion search.

Run from workspace root. All trial sources and results remain in this directory.
"""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/5/candidate_g0005_0005'
PARENT = (EXP / 'parent.py').read_text()
SOLVER = Path('/home/guoliang/open_question_solver')
sys.path.insert(0, str(SOLVER))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import OUT_TOTAL

start = time.monotonic()
deadline = start + 30 * 60
seed = 509005
rng = random.Random(seed)
np_rng = np.random.default_rng(seed)
manifest = {'seed': seed, 'budget_seconds': 1800, 'start_monotonic': start,
            'parent': {'gate_cost': 963.2, 'evm_db': -57.83461265306508,
                       'partial_product_count': 93}, 'trials': [], 'finalists': []}

def time_left():
    return deadline - time.monotonic()

def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

parent = load(EXP / 'parent.py')
class Observe(parent.Candidate):
    def _compress_columns(self):
        self.original = [list(x) for x in self._columns]
        super()._compress_columns()

base = Observe()._build_circuit()
slots = [(c, p, node) for c, bucket in enumerate(base.original)
         for p, node in enumerate(bucket) if 4 <= c <= 10 and node not in (base._zero, base._one)]
manifest['original_columns'] = [{'column': c, 'nodes': [int(n) for n in b],
                                 'kinds': [base.nodes[n].kind for n in b]}
                                for c, b in enumerate(base.original)]
manifest['original_slot_count'] = sum(map(len, base.original))
# Only the external, configured stimulus is used, including for all proxies.
stim = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
i_small = np.sort(np_rng.choice(len(stim), 8192, replace=False))
i_large = np.sort(np_rng.choice(len(stim), 65536, replace=False))
small, large = np.asarray(stim[i_small]), np.asarray(stim[i_large])

def evaluate_vector(circ, data, requested=()):
    """Direct vectorized evaluation of the existing DAG, not DAG rewriting."""
    v = [None] * len(circ.nodes)
    for j, node in enumerate(circ.nodes):
        kind = node.kind
        if kind == 'ZERO': v[j] = np.zeros(len(data), dtype=np.uint8)
        elif kind == 'ONE': v[j] = np.ones(len(data), dtype=np.uint8)
        elif kind.startswith('IN_'):
            bus = 'ABCD'.index(kind[-1]); bit = circ.input_ids.index(j) % 9
            v[j] = ((data[:,bus] >> bit) & 1).astype(np.uint8)
        else:
            args = [v[n] for n in node.inputs]
            if kind == 'NOT': v[j] = 1 ^ args[0]
            elif kind == 'AND': v[j] = args[0] & args[1]
            elif kind == 'OR': v[j] = args[0] | args[1]
            elif kind == 'XOR': v[j] = args[0] ^ args[1]
            elif kind == 'MUX_XOR': v[j] = args[4] ^ ((args[0] & args[1]) | (args[2] & args[3]))
            else: raise ValueError(kind)
    raw = np.zeros(len(data), dtype=np.int64)
    for bit, n in enumerate(circ.output_ids): raw += v[n].astype(np.int64) << bit
    raw = np.where(raw & (1 << 18), raw - (1 << 19), raw)
    return raw, {n: v[n] for n in requested}

reference_small = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64) / 128
reference_large = (large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64) / 128
base_raw, flags = evaluate_vector(base, small, [s[2] for s in slots])
base_error = np.floor(base_raw / 128 + .5) - reference_small
slot_vals = { (c,p): flags[n].astype(np.int64) << c for c,p,n in slots }
slot_lookup = {(c,p): n for c,p,n in slots}
# Cheap observations: already retained column nodes (never treat absence in samples as a don't-care).
observations = [(c,p,n) for c, bucket in enumerate(base.original)
                for p,n in enumerate(bucket) if 4 <= c <= 10 and n not in (base._zero,base._one)]

# Proxy combines residual rounded error, bias, variance, boundary crossings,
# weighted reachability opportunity and number of removed slots.
def proxy(selected, comp=()):
    correction = -sum((slot_vals[k] for k in selected), np.zeros(len(small), dtype=np.int64))
    for col, node in comp:
        correction = correction + (flags[node].astype(np.int64) << col) if node in flags else correction + (1 << col)
    residual = base_raw + correction
    err = np.floor(residual / 128 + .5) - reference_small
    crossings = np.count_nonzero(np.floor(residual/128+.5) != np.floor(base_raw/128+.5))
    bias = float(np.mean(err)); variance = float(np.mean((err-bias)**2))
    return float(np.mean(err**2) + .018*abs(bias) + .00015*crossings/len(small)
                 - .00004*len(selected) + .000035*len(comp))

# Deterministic seeded greedy, backward deletion, beam and random-restart stages.
ranked = sorted(slot_lookup, key=lambda k: (proxy((k,)), -k[0], k[1]))
patterns = []
for width in (1,2,3,4,6,8,10,12,16,20,24):
    if time_left() <= 0: break
    patterns.extend([tuple(ranked[:width]), tuple(sorted(slot_lookup, key=lambda k: (k[0],k[1]))[:width]),
                     tuple(sorted(slot_lookup, key=lambda k: (-k[0],k[1]))[:width])])
for restart in range(16):
    if time_left() <= 0: break
    current = tuple(rng.sample(list(slot_lookup), rng.choice((4,7,11,15,20,24))))
    for step in range(9):
        if time_left() <= 0: break
        candidates = [current]
        for _ in range(14):
            subset = set(current)
            if subset and rng.random() < .55: subset.remove(rng.choice(tuple(sorted(subset))))
            if len(subset)<24: subset.add(rng.choice(list(slot_lookup)))
            candidates.append(tuple(sorted(subset)))
        current = min(candidates, key=proxy)
    patterns.append(current)
# Explicit reverse-order deletion while maintaining the parent compressor/output.
anchor = '        cols[4][4] = zero\n        return cols'
assert PARENT.count(anchor)==1

def source_for(selected, compensation):
    lines = ['        # Original pre-compression slots: delete in reverse position order.']
    for c,p in sorted(selected, reverse=True):
        lines.append(f'        cols[{c}].pop({p})')
    for col, obs in compensation:
        if obs is None: lines.append(f'        cols[{col}].append(one)')
        else:
            oc,op = obs
            lines.append(f'        cols[{col}].append(original_observations[{(oc,op)!r}])')
    # Capture observation IDs prior to deletions so indices are ORIGINAL column positions.
    if any(obs is not None for _,obs in compensation):
        capture = '        original_observations = {' + ', '.join(
            f'{obs!r}: cols[{obs[0]}][{obs[1]}]' for obs in sorted({obs for _,obs in compensation if obs is not None})) + '}\n'
    else: capture = ''
    code = capture + '\n'.join(lines) + '\n'
    return PARENT.replace(anchor, '        cols[4][4] = zero\n' + code + '        return cols')

def metrics(raw, ref):
    err = np.floor(raw / 128 + .5) - ref
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))

def save_manifest():
    (EXP/'manifest.json').write_text(json.dumps(manifest, indent=2, default=float)+'\n')

best = None
seen = set(); count = 0
# The proxy favors sparse weighted and varied wide groups, but complete circuits decide.
patterns = sorted({tuple(sorted(set(p))) for p in patterns if p and len(set(p))<=24},
                  key=lambda p: proxy(p))
for selected in patterns:
    if time_left() < 95 or count >= 80: break
    # Coordinate choices: zero, constant, and shared semantic observation bits.
    compensation = []
    baseline = proxy(selected)
    candidate_actions = [(col,None) for col in range(4,11)]
    candidate_actions += [(col,(oc,op)) for col in range(4,11)
                          for oc,op,n in observations if (oc,op) not in selected
                          and oc <= col and n in flags and oc >= 5][:420]
    for bit in range(3):
        if time_left() < 95: break
        # Restrict feature fanin and penalize extra slots; allow repeated/nonconsecutive columns.
        ranked_actions = sorted(candidate_actions,
            key=lambda action: proxy(selected, tuple(compensation+[action])) +
                              (0.00004 if action[1] is not None else 0))
        action = ranked_actions[0]
        if proxy(selected, tuple(compensation+[action])) + .000035 < baseline:
            compensation.append(action); baseline = proxy(selected, tuple(compensation))
        else: break
    config = (selected, tuple(compensation))
    if config in seen: continue
    seen.add(config)
    trial_dir = EXP/'trials'/f'{count:03d}'
    trial_dir.mkdir(parents=True, exist_ok=True)
    src = trial_dir/'candidate.py'
    src.write_text(source_for(selected, compensation))
    entry = {'trial':count, 'deletions':[list(x) for x in selected],
             'compensation':[{'column':col,'observation':obs} for col,obs in compensation],
             'proxy':baseline, 'source':str(src.relative_to(ROOT))}
    count += 1
    try:
        circ=load(src).build_circuit(); circ.validate()
        entry['gate_cost']=circ.gatecost().total
        entry['partial_product_count']=circ.partial_product_count
        raw,_=evaluate_vector(circ,small)
        entry['screen_evm_db']=metrics(raw,reference_small)
        if entry['screen_evm_db'] < -57.40 and (entry['gate_cost'] < 975 or entry['partial_product_count'] < 90):
            raw,_=evaluate_vector(circ,large)
            entry['validation_evm_db']=metrics(raw,reference_large)
            if entry['validation_evm_db'] < -57.52 and time_left() > 90:
                # Exactly the required full evaluator, not extrapolated subset EVM.
                env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=str(SOLVER))
                gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(src)],capture_output=True,text=True,timeout=min(40,max(10,time_left()-55)),env=env,check=True)
                ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(src),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(75,max(10,time_left()-5)),env=env,check=True)
                entry['full_gate_cost']=json.loads(gc.stdout)
                entry['full_eval']=json.loads(ev.stdout)
                manifest['finalists'].append(count-1)
                triple=(entry['full_gate_cost']['gate_cost'],entry['full_eval']['evm_db'],entry['partial_product_count'])
                # Complete current archive: eligibility is checked again in finalization.
                archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
                records=archive if isinstance(archive,list) else archive.get('records',archive.get('entries',[]))
                frontier=[]
                for record in records:
                    obj=record.get('objectives',record.get('metrics',{}))
                    if isinstance(obj,dict): obj=[obj.get('gate_cost'),obj.get('evm_db'),obj.get('partial_product_count')]
                    if isinstance(obj,(list,tuple)) and len(obj)==3 and all(isinstance(x,(float,int)) for x in obj): frontier.append(tuple(obj))
                dominated=any(all(a<=b for a,b in zip(f,triple)) for f in frontier)
                entry['archive_dominated']=dominated
                if triple[1]<-57.6 and not dominated and (best is None or triple < best[0]): best=(triple,str(src))
    except Exception as exc:
        entry['exception']=repr(exc)
    manifest['trials'].append(entry)
    save_manifest()
    print(json.dumps({k:v for k,v in entry.items() if k not in ('deletions','compensation')}),flush=True)

manifest['elapsed_seconds']=time.monotonic()-start
manifest['trial_count']=count
manifest['best']=best
save_manifest()
print('BEST',best,flush=True)
