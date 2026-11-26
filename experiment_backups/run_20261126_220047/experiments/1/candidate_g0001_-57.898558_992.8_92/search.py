"""Deterministic, time-limited pre-compression deletion and compensation search.

Only the configured stimulus is sampled; final evaluation uses the workspace CLIs.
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

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
DIR = ROOT / 'experiments/1/candidate_g0001_0003'
PARENT = DIR / 'parent.py'
SOLVER = Path('/home/guoliang/open_question_solver')
sys.path.insert(0, str(SOLVER))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Parent = module.Candidate
source = PARENT.read_text()
start_marker = '    def _product_columns(self, a, b, c, d, zero, one):\n'
end_marker = '\ndef build_circuit():'
original = source.split(start_marker, 1)[1].split(end_marker, 1)[0]
assert '        return columns\n' in original
samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
idx_small = np.arange(0, len(samples), 257, dtype=np.int64)
idx_large = np.arange(0, len(samples), 31, dtype=np.int64)
small = samples[idx_small].tolist()
large = samples[idx_large].tolist()
ref_small = ((samples[idx_small, 0] * samples[idx_small, 1] + samples[idx_small, 2] * samples[idx_small, 3]).astype(float) / 128)
ref_large = ((samples[idx_large, 0] * samples[idx_large, 1] + samples[idx_large, 2] * samples[idx_large, 3]).astype(float) / 128)
rng = random.Random(20251126)

class Observe(Parent):
    def _product_columns(self, a, b, c, d, zero, one):
        cols = super()._product_columns(a, b, c, d, zero, one)
        self.original_slots = [x[:] for x in cols]
        return cols

observer = Observe()._build_circuit()
slots = [(k, p) for k in range(3, 11) for p in range(len(observer.original_slots[k]))]

def vector(node):
    out = np.empty(len(small), dtype=np.int8)
    for i in range(0, len(small), 64):
        vals = _simulate_packed_values(observer, small[i:i+64], input_width=9)
        word = vals[node]
        for j in range(min(64, len(small)-i)):
            out[i+j] = (word >> j) & 1
    return out

# Compute all observation vectors in one packed pass; repeated original nodes share vectors.
ids = {observer.original_slots[k][p] for k,p in slots}
for col in observer.original_slots:
    ids.update(col)
vec = {node: np.empty(len(small), dtype=np.int8) for node in ids}
for i in range(0, len(small), 64):
    vals = _simulate_packed_values(observer, small[i:i+64], input_width=9)
    for node in ids:
        word = vals[node]
        vec[node][i:i+64] = [(word >> j) & 1 for j in range(min(64, len(small)-i))]
base_raw = np.asarray(observer.simulate_many(small), dtype=np.int64)
base_residual = base_raw - (samples[idx_small,0]*samples[idx_small,1]+samples[idx_small,2]*samples[idx_small,3])
# Slot linear contributions are only search proxies: compression/output have nonlinear behavior.
contrib = {(k,p): (1 << k)*vec[observer.original_slots[k][p]].astype(np.int32) for k,p in slots}
rank = sorted(slots, key=lambda s: (float(np.std(contrib[s])), abs(float(contrib[s].mean())), s[0]))
manifest = {'seed': 20251126, 'start_monotonic':start, 'deadline_monotonic':deadline,
            'parent': {'gate_cost':994.8,'evm_db':-57.898557989441954,'partial_product_count':92},
            'original_columns': [[int(x) for x in col] for col in observer.original_slots],
            'trials': [], 'shortlist': []}

def write_manifest():
    (DIR / 'manifest_v2.json').write_text(json.dumps(manifest, indent=2))

def score(raw, ref):
    err = ref - np.floor(np.asarray(raw, dtype=float)/128 + .5)
    return float(np.mean(err*err))

base_score = score(base_raw, ref_small)
# Proxy: weighted bias, variance and fraction crossing a Q4.7 rounding boundary.
def proxy(deletions, compensation):
    lost = sum((contrib[s] for s in deletions), np.zeros(len(small),dtype=np.int32))
    gained = sum(((1<<k)*vec[observer.original_slots[c][p]].astype(np.int32) if c >= 0 else np.full(len(small),1<<k,dtype=np.int32)
                  for k,c,p in compensation), np.zeros(len(small),dtype=np.int32))
    raw = base_raw - lost + gained
    crossing = np.mean(np.floor(raw / 128 + .5) != np.floor(base_raw / 128 + .5))
    residual = base_residual - lost + gained
    # Cheap boundary-focused proxy, reward deletion and penalize inserted slots.
    return (score(raw, ref_small) + .00001*float(np.var(residual)) +
            .0003*float(crossing) + .00004*len(compensation) - .000018*len(deletions))

def compensate(ds):
    # Coordinate-descent over nonconsecutive weighted constants and reusable
    # retained semantic observations. No sample-missing pattern is a don't-care.
    lost = sum((contrib[s] for s in ds), np.zeros(len(small),dtype=np.int32))
    # Shortlist high-correlation shared observations, including repeated uses.
    candidates = [(k,-1,-1) for k in range(3,11)]
    target = lost - base_residual
    options=[]
    for k in range(3,11):
        for c in range(3, min(12,k+2)):
            for p,node in enumerate(observer.original_slots[c]):
                if (c,p) in ds: continue
                v = vec[node]
                if not (0.09 < v.mean() < 0.91): continue
                corr = abs(float(np.dot(target.astype(np.float64),v.astype(np.float64))))
                options.append((corr/(1<<abs(k-c)), (k,c,p)))
    candidates += [o for _,o in sorted(options,reverse=True)[:36]]
    chosen=[]
    current = proxy(ds,chosen)
    for _ in range(min(4,len(ds))):
        if time.monotonic() >= deadline: break
        trial = sorted(((proxy(ds, chosen+[o]),o) for o in candidates if o not in chosen),key=lambda x:x[0])
        if not trial or trial[0][0] >= current: break
        current, option = trial[0]
        chosen.append(option)
    return chosen,current

# Alternate contiguous low columns, weighted sparse, repeated-node and random
# greedy/beam expansions, with backward deletion on selected seeds.
patterns=[]
for k in range(3,11):
    positions=[s for s in slots if s[0]==k]
    patterns += [positions[:n] for n in (1,2,3,4,min(len(positions),6)) if n<=len(positions)]
for n in (2,4,6,8,12,16,20,24):
    patterns.append(rank[:n]); patterns.append(sorted(slots,key=lambda s:(s[0],s[1]))[:n])
    for _ in range(4):
        patterns.append(rng.sample(slots,min(n,len(slots))))
by_node={}
for s in slots: by_node.setdefault(observer.original_slots[s[0]][s[1]],[]).append(s)
for group in by_node.values():
    if len(group)>1: patterns.append(group[:24])

seen=set(); best=None; trial_no=0
# Seeded greedy expansion and random-restart hill climbing use the proxy only to
# propose deletion sets; full circuit evaluation validates every shortlisted set.
queue=[]
for ds in patterns:
    key=tuple(sorted(set(ds)))
    if key not in seen and 0<len(key)<=24:
        seen.add(key); queue.append(key)
for restart in range(12):
    if time.monotonic()>=deadline:break
    ds=tuple(sorted(rng.sample(rank[:min(len(rank),40)], rng.randrange(1,8))))
    for step in range(12):
        if time.monotonic()>=deadline:break
        neighborhood=[]
        for extra in rng.sample(slots,min(12,len(slots))):
            candidate=tuple(sorted(set(ds)|{extra}))
            if len(candidate)<=24: neighborhood.append(candidate)
        if len(ds)>1:
            neighborhood.extend(tuple(x for x in ds if x!=remove) for remove in rng.sample(list(ds),min(4,len(ds))))
        if not neighborhood:break
        ds=min(neighborhood,key=lambda d:proxy(d,[]))
        if ds not in seen: seen.add(ds);queue.append(ds)

# Interleave widths so the 80-trial ceiling cannot hide wide candidates.
queue.sort(key=lambda ds:(len(ds)//4, proxy(ds,[])))
buckets = {}
for ds in queue:
    buckets.setdefault(min(len(ds)//4, 6), []).append(ds)
queue = []
while any(buckets.values()):
    for width in (0, 1, 2, 3, 4, 5, 6):
        if buckets.get(width): queue.append(buckets[width].pop(0))
for ds in queue:
    if trial_no>=80 or time.monotonic()+90>=deadline:break
    compensation, ps = compensate(ds)
    if time.monotonic()+90>=deadline:break
    trial_no+=1
    sub=DIR/'trials_v2'/f'{trial_no:03d}'
    sub.mkdir(parents=True,exist_ok=True)
    deletes=''.join(f'        del columns[{k}][{p}]\n' for k,p in sorted(ds,key=lambda s:(s[0],s[1]),reverse=True))
    additions=''
    for k,c,p in compensation:
        if c<0: additions+=f'        columns[{k}].append(one)\n'
        else:
            # capture retained original slots before deletions, not shifted indices
            additions+=f'        columns[{k}].append(observations[{(c,p)!r}])\n'
    obs=''
    if any(c>=0 for _,c,_ in compensation):
        obs='        observations = {'+ ', '.join(f'{(c,p)!r}: columns[{c}][{p}]' for _,c,p in compensation if c>=0)+'}\n'
    body=original.replace('        return columns\n',obs+deletes+additions+'        return columns\n')
    text=source.replace(start_marker+original,start_marker+body)
    file=sub/'candidate.py';file.write_text(text)
    record={'trial':trial_no,'deletions':[list(s) for s in ds],
            'compensation':[list(o) for o in compensation], 'proxy':ps,
            'source':str(file),'elapsed_seconds':time.monotonic()-start}
    try:
        candidate_spec=importlib.util.spec_from_file_location(f'trial_{trial_no}',file)
        mod=importlib.util.module_from_spec(candidate_spec);candidate_spec.loader.exec_module(mod)
        circuit=mod.build_circuit();circuit.validate()
        gc=circuit.gatecost().total
        record.update(gate_cost=gc,partial_product_count=circuit.partial_product_count)
        raw=circuit.simulate_many(small)
        record['small_mse']=score(raw,ref_small)
        if record['small_mse'] < base_score+.009 and time.monotonic()+75 < deadline:
            record['large_mse']=score(circuit.simulate_many(large),ref_large)
            if record['large_mse']<base_score+.007 and gc<994.8 and time.monotonic()+65<deadline:
                env=os.environ.copy();env['PYTHONPATH']=str(SOLVER)
                cp=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(file),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(70,max(1,deadline-time.monotonic()-2)),env=env)
                if cp.returncode: record['full_error']=cp.stderr[-1500:]
                else:
                    record['full_metrics']=json.loads(cp.stdout)
                    record['evm_db']=record['full_metrics']['evm_db']
                    if record['evm_db'] < -57.6:
                        manifest['shortlist'].append(record['trial'])
                        if best is None or (gc < best['gate_cost'] and record['evm_db'] <= best['evm_db']+.1 and circuit.partial_product_count <= best['partial_product_count']):best=record
    except Exception as exc:
        record['error']=repr(exc)
    manifest['trials'].append(record);write_manifest()
    print(json.dumps({k:v for k,v in record.items() if k not in ('full_metrics',)}),flush=True)
manifest['elapsed_seconds']=time.monotonic()-start
manifest['best_trial']=best['trial'] if best else None
write_manifest()
print('FINISHED',trial_no,'best',manifest['best_trial'], 'elapsed',manifest['elapsed_seconds'],flush=True)
