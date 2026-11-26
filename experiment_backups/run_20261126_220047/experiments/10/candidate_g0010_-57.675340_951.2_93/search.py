"""Bounded deterministic weighted-slot deletion / local compensation search.

Run synchronously. Every candidate uses only the immutable parent construction and
retains its original compressor and output assembly. Proxy error is only ranking.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    deadline = start + 30 * 60
    CLOCK.write_text(json.dumps({'start': start, 'deadline': deadline, 'seed': 10010}, indent=2) + '\n')
else:
    saved = json.loads(CLOCK.read_text())
    start, deadline = saved['start'], saved['deadline']
SEED = 10010
PARENT = (HERE / 'parent.py').read_text()
ORIGINAL = '''        del columns[4][1]
        columns[4].append(one)
        return columns'''
assert PARENT.count(ORIGINAL) == 1
MARK = HERE / 'manifest.json'


def load(path):
    spec = importlib.util.spec_from_file_location('trial_wide', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def source(deletions, actions):
    groups = {}
    for col, pos in deletions:
        groups.setdefault(col, []).append(pos)
    lines = ['        # Original slots, indexed before any deletion; reverse positions.']
    if actions:
        lines.append('        observations = tuple(node for bucket in columns for node in bucket)')
    for col, positions in sorted(groups.items()):
        for pos in sorted(positions, reverse=True):
            lines.append(f'        del columns[{col}][{pos}]')
    lines.append('        columns[4].append(one)  # Preserve original local bias correction.')
    for col, kind, args in actions:
        def ref(x):
            if x == -1:
                return 'one'
            if x == -2:
                return 'zero'
            return f'observations[{x}]'
        if kind == 'ID':
            expr = ref(args[0])
        elif kind == 'NOT':
            expr = f'self._not({ref(args[0])})'
        else:
            expr = f'self._{kind.lower()}({ref(args[0])}, {ref(args[1])})'
        lines.append(f'        columns[{col}].append({expr})  # Local weighted compensation.')
    lines.append('        return columns')
    return PARENT.replace(ORIGINAL, '\n'.join(lines))


def metric(raw, samples):
    a,b,c,d = samples.T.astype(np.int64)
    truth = (a*b+c*d).astype(np.float64) / 128
    quant = np.floor(np.asarray(raw, dtype=np.float64)/128 + .5)
    return float(20*np.log10(np.linalg.norm(truth-quant)/np.linalg.norm(truth)))


def main():
    if MARK.exists() and len(json.loads(MARK.read_text()).get('trials', [])) >= 80:
        print('80 configurations already screened; refusing new trials', flush=True)
        return
    if time.monotonic() >= deadline:
        print('Search deadline expired; no new trials', flush=True)
        return
    sys.path.insert(0,str(ROOT))
    import gate_cost
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    parent = load(HERE / 'parent.py')
    obj = parent.Candidate()
    a,b,c,d,z,o = obj.setup()
    columns = obj._product_columns_before_compensation(a,b,c,d,z,o)
    original_slots = sum(map(len, columns))
    assert original_slots == 93
    samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
    rng = random.Random(SEED)
    subset = np.asarray(samples[np.arange(0,len(samples), max(1,len(samples)//768))[:768]], dtype=np.int64)
    validation = np.asarray(samples[np.arange(0,len(samples), max(1,len(samples)//8192))[:8192]], dtype=np.int64)
    parent_circuit = parent.build_circuit()
    baseline = np.asarray(parent_circuit.simulate_many(subset.tolist()), dtype=np.int64)
    vectors = {}
    active = [(col,pos,n) for col in range(4,11) for pos,n in enumerate(columns[col]) if n not in (z,o) and (col,pos) != (4,1)]
    ids = set(n for _,_,n in active)
    ids.update(n for bucket in columns for n in bucket)
    for start_index in range(0,len(subset),64):
        chunk = subset[start_index:start_index+64].tolist()
        packed = _simulate_packed_values(obj, chunk, input_width=9)
        for node in ids:
            vectors.setdefault(node, []).extend((packed[node] >> bit) & 1 for bit in range(len(chunk)))
    vec = {n:np.asarray(v, dtype=np.int16) for n,v in vectors.items()}
    original_obs = [n for bucket in columns for n in bucket]
    base = [(4,1)]
    initial = vec[columns[4][1]].astype(np.int64)*16
    true = ((subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]).astype(np.float64)/128)
    norm = np.linalg.norm(true)
    slot = {(col,pos): n for col,pos,n in active}
    # Screening predicts the *rounded* output error, not unquantized raw error.
    def proxy(ds, corr=0, complexity=0):
        delta = -initial.copy()
        for col,pos in ds:
            if (col,pos) != (4,1):
                delta -= (1 << col)*vec[slot[col,pos]]
        delta += corr
        predicted = np.floor((baseline+delta)/128+.5)
        err = np.linalg.norm(true-predicted)/norm
        return float(20*np.log10(err) + .004*complexity - .0006*len(ds))
    # Seeded greedy, backward pruning, beam branching, sparse restarts and
    # same-node groups, with progressive deletion cardinality.
    ranking = sorted(slot, key=lambda s:(abs(float(np.mean(vec[slot[s]]))*(1<<s[0])), s))
    low = [x for x in ranking if x[0] <= 7]
    patterns = [tuple(base)]
    for seq in (low, ranking, list(reversed(ranking))):
        ds = list(base)
        for s in seq:
            if len(ds) >= 24 or time.monotonic() >= deadline:
                break
            ds.append(s)
            if len(ds) in (2,3,4,5,6,8,10,12,16,20,24):
                patterns.append(tuple(ds))
    beam = [(proxy(base), tuple(base))]
    for depth in range(2,13):
        if time.monotonic() >= deadline:
            break
        expansions = []
        for _, ds in beam:
            for s in ranking[:min(48,10+depth*3)]:
                if s not in ds:
                    trial = tuple(sorted((*ds,s)))
                    expansions.append((proxy(trial),trial))
        beam = sorted(set(expansions))[:8]
        patterns.extend(ds for _,ds in beam[:3])
    for restart in range(25):
        if time.monotonic() >= deadline:
            break
        ds = tuple(sorted(base + rng.sample(ranking[:min(65,len(ranking))],rng.randrange(1, min(24,len(ranking))+0))))
        for iteration in range(24):
            if time.monotonic() >= deadline:
                break
            edits = []
            for _ in range(12):
                s = rng.choice(ranking)
                new = tuple(sorted(set(ds) ^ {s}))
                if 1 <= len(new) <= 24:
                    edits.append((proxy(new),new))
            if edits:
                score, candidate = min(edits)
                if score < proxy(ds):
                    ds = candidate
                else:
                    break
        patterns.append(ds)
        if len(ds)>2:
            for s in ds[1:]:
                patterns.append(tuple(x for x in ds if x != s))
    groups = {}
    for s,n in slot.items():
        groups.setdefault(n,[]).append(s)
    for matches in groups.values():
        if len(matches)>1:
            patterns.append(tuple(sorted((*base,*matches[:23]))))
    # Observation candidates are retained *pre-compression* semantic nodes.
    # Each action uses direct retained nodes, complement, or two-input shared predicates.
    distinct = list(dict.fromkeys(original_obs))
    actions_cache = {}
    def corrections(ds):
        retained = [n for col,bucket in enumerate(columns) for pos,n in enumerate(bucket)
                    if (col,pos) not in ds and n not in (z,o)]
        eligible = [n for n in dict.fromkeys(retained) if n in vec]
        # Prefer signal reuse, shallow observation cones and useful 4..10 columns.
        eligible = sorted(eligible, key=lambda n:(obj.nodes[n].kind == 'MUX_XOR', n))[:90]
        obs_ids = {n:i for i,n in enumerate(original_obs)}
        candidates = [(0,[],np.zeros(len(subset),dtype=np.int64))]
        for col in range(4,11):
            for n in eligible:
                idx = obs_ids[n]
                for kind, signal in (('ID',vec[n]),('NOT',1-vec[n])):
                    action=(col,kind,(idx,))
                    candidates.append((1,[action],signal.astype(np.int64)*(1<<col)))
            candidates.append((1,[(col,'ID',(-1,))],np.full(len(subset),1<<col,dtype=np.int64)))
        ranked=sorted(((proxy(ds,v,k),k,a,v) for k,a,v in candidates),key=lambda x:x[0])[:7]
        # Coordinate/beam multi-bit correction, repeated or nonconsecutive columns.
        for depth in range(2,5):
            if time.monotonic() >= deadline:
                break
            next_beam=[]
            for _,k,old,old_vec in ranked[:3]:
                for col in range(4,11):
                    for n in eligible[:30]:
                        idx=obs_ids[n]
                        for kind, signal in (('ID',vec[n]),('NOT',1-vec[n])):
                            action=(col,kind,(idx,))
                            if action not in old:
                                corr=old_vec+signal.astype(np.int64)*(1<<col)
                                next_beam.append((proxy(ds,corr,k+1),k+1,old+[action],corr))
            ranked=sorted(ranked+next_beam,key=lambda x:x[0])[:7]
        return [(score,acts) for score,_,acts,_ in ranked]
    manifest={'seed':SEED,'start':start,'deadline':deadline,'stimulus':str(ROOT/'stimulus.npy'),
              'parent':{'gate_cost':951.2,'evm_db':-57.67533952310306,'partial_product_count':93},
              'original_column_lengths':[len(x) for x in columns], 'trials':[], 'finalists':[]}
    unique=sorted(set(tuple(sorted(x)) for x in patterns if len(x)<=24),key=lambda ds:(len(ds),proxy(ds)))
    # Diverse sizes, then proxy-ranked candidates; no more than 80 complete configurations.
    seeds=[]
    for size in (1,2,3,4,5,6,8,10,12,16,20,24):
        seeds.extend(sorted((x for x in unique if len(x)==size), key=proxy)[:3])
    seeds.extend(sorted(unique,key=proxy)[:65])
    selected=list(dict.fromkeys(seeds))[:80]
    best=None
    for ds in selected:
        if time.monotonic()+15 >= deadline or len(manifest['trials'])>=80:
            break
        ranked=corrections(ds)
        # Check diverse nearest rounding compensation and best proxy candidates.
        for rank, acts in ranked[:2]:
            if time.monotonic()+12 >= deadline or len(manifest['trials'])>=80:
                break
            number=len(manifest['trials'])
            directory=HERE/'trials'/f'{number:03d}'
            directory.mkdir(parents=True,exist_ok=True)
            path=directory/'candidate.py'
            path.write_text(source(ds,acts))
            circuit=load(path).build_circuit()
            cost=circuit.gatecost().total
            count=circuit.partial_product_count
            subset_evm=metric(circuit.simulate_many(subset.tolist()),subset)
            record={'directory':str(directory),'deletions':ds,'observations':[
                {'column':col,'kind':kind,'args':args,'nodes':tuple(original_obs[i] if i>=0 else i for i in args)}
                for col,kind,args in acts], 'proxy':rank,'screen_evm_db':subset_evm,
                'gate_cost':cost,'partial_product_count':count}
            # Conservative screening tolerance for uneven boundary-conditioned subsets.
            if subset_evm < -57.30 and cost < 951.2 and count < 93:
                record['validation_evm_db']=metric(circuit.simulate_many(validation.tolist()),validation)
            if record.get('validation_evm_db',0) < -57.57:
                # Full verification only of genuine promising survivors.
                if time.monotonic()+45 < deadline:
                    cmd=[sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')]
                    result=subprocess.run(cmd,capture_output=True,text=True,timeout=min(65,max(1,deadline-time.monotonic()-2)))
                    if result.returncode==0:
                        record['full_metrics']=json.loads(result.stdout)
                        evm=record['full_metrics']['evm_db']
                        if evm < -57.6 and (best is None or (cost<best['gate_cost'] and evm < best['full_metrics']['evm_db'])):
                            best=record
                            manifest['finalists'].append(number)
                    else:
                        record['eval_failure']=result.stderr
            manifest['trials'].append(record)
            MARK.write_text(json.dumps(manifest,indent=2)+'\n')
            print(number,len(ds),len(acts),cost,count,round(subset_evm,4),record.get('validation_evm_db'),record.get('full_metrics',{}).get('evm_db'),flush=True)
    manifest['elapsed_seconds']=time.monotonic()-start
    manifest['search_finished']=True
    MARK.write_text(json.dumps(manifest,indent=2)+'\n')
    print('finished',len(manifest['trials']),'remaining',deadline-time.monotonic(),flush=True)

if __name__=='__main__':
    main()
