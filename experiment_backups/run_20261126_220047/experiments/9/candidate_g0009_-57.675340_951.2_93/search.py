"""Deterministic bounded wide-slot search; uses only the configured workload."""
import importlib.util
import json
import os
import pathlib
import random
import subprocess
import sys
import time
import numpy as np

ROOT = pathlib.Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/9/candidate_g0009_0006'
sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
D = json.loads((HERE/'deadline.json').read_text())
start, deadline = D['start'], D['deadline']  # Never restart the monotonic clock.
PARENT = (HERE/'parent.py').read_text()
OLD = PARENT[PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):'):PARENT.index('\ndef build_circuit():')]
SAMPLES = np.load(ROOT/'stimulus.npy', allow_pickle=False)
RNG = random.Random(913006)
MANIFEST = HERE/'manifest.json'
records = []
archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
population = [tuple(r['objectives']) for r in archive]

def available(reserve=70):
    return time.monotonic() + reserve < deadline

def load(path):
    spec = importlib.util.spec_from_file_location('searched_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Candidate()

def make_source(deletions, compensation):
    grouped = {}
    for col, pos in deletions:
        grouped.setdefault(col, []).append(pos)
    body = ['    def _product_columns(self, a, b, c, d, zero, one):',
            '        """Remove original weighted slots; inject explicit local compensation before compression."""',
            '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for col in sorted(grouped):
        for pos in sorted(grouped[col], reverse=True):
            body.append(f'        del columns[{col}][{pos}]')
    for col, expression in compensation:
        body.append(f'        columns[{col}].append({expression})')
    body += ['        return columns', '']
    return PARENT.replace(OLD, '\n'.join(body))

def values_at(circuit, samples, ids):
    arrays = {i: np.empty(len(samples), dtype=np.uint8) for i in ids}
    # Packed simulation uses the exact library truth tables, including MUX_XOR.
    for start_i in range(0, len(samples), 64):
        chunk = samples[start_i:start_i+64].tolist()
        values = _simulate_packed_values(circuit, chunk, input_width=9)
        n = len(chunk)
        for i in ids:
            arrays[i][start_i:start_i+n] = np.fromiter(((values[i] >> j)&1 for j in range(n)), dtype=np.uint8, count=n)
    return arrays

def measure(circuit, subset):
    raw = np.asarray(circuit.simulate_many(subset.tolist()), dtype=np.float64)
    a,b,c,d = subset.T.astype(np.float64)
    ref = (a*b+c*d)/128
    err = ref - np.floor(raw/128+0.5)
    evm = 20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref))
    return float(evm), float(err.mean()), float(np.mean(err*err))

def dominated(objectives):
    return any(all(x<=y for x,y in zip(p, objectives)) for p in population)

def run():
    if not available(90):
        return
    baseline = load(HERE/'parent.py')
    a,b,c,d,z,o = baseline.setup()
    columns = baseline._product_columns_before_compensation(a,b,c,d,z,o)
    slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(columns[col]) if node not in (z,o)]
    print('original_columns', [(i,len(x)) for i,x in enumerate(columns)], 'candidate_slots',len(slots),flush=True)
    subset = SAMPLES[np.linspace(0,len(SAMPLES)-1,4096,dtype=np.int64)]
    large = SAMPLES[np.linspace(0,len(SAMPLES)-1,32768,dtype=np.int64)]
    observations = values_at(baseline, subset, set(node for _,_,node in slots) | set(baseline.input_ids))
    true = (subset[:,0].astype(np.float64)*subset[:,1]+subset[:,2].astype(np.float64)*subset[:,3])/128
    weights = { (col,pos): (1<<col)*observations[node].astype(np.float64) for col,pos,node in slots }
    # The column-four carry-only compressor creates nonlinear coupling, so rank using
    # a proxy only and always measure the constructed whole circuit.
    ranked = sorted(weights, key=lambda k: (np.mean(weights[k]**2)**.5 / (1+abs(np.mean(weights[k]))),k[0],k[1]))
    pool = ranked[:min(44,len(ranked))]
    baseline_c = load(HERE/'parent.py')._build_circuit()
    base_e,base_bias,_ = measure(baseline_c, subset)
    rawbase = np.asarray(baseline_c.simulate_many(subset.tolist()),dtype=np.float64)
    print('baseline',base_e,base_bias,'remaining',deadline-time.monotonic(),flush=True)
    # Selected local observations are retained input bits and inexpensive shared selector predicates.
    predicates = [('one', 'one',np.ones(len(subset))), ('a0','a[0]',observations[a[0]]),
                  ('b0','b[0]',observations[b[0]]),('c0','c[0]',observations[c[0]]),
                  ('d0','d[0]',observations[d[0]]),('b1','b[1]',observations[b[1]]),
                  ('d1','d[1]',observations[d[1]])]
    def proxy(keys, comps):
        approximate = rawbase.copy()
        for key in keys: approximate -= weights[key]
        for col,_,signal in comps: approximate += (1<<col)*signal.astype(np.float64)
        error = true-np.floor(approximate/128+0.5)
        # Final rounded error, residual bias/variance, cone/feature penalties.
        return float(np.mean(error*error) + .08*abs(np.mean(error)) + .000015*len(comps)+.000002*sum(k[0] for k in keys))
    sets=[]
    def add(keys):
        keys=tuple(sorted(set(keys)))
        if keys and len(keys)<=24 and keys not in seen:
            seen.add(keys);sets.append(keys)
    seen=set()
    for size in (1,2,3,4,6,8,12,16,20,24):
        for offset in (0,2,6,12): add(pool[offset:offset+size])
        for col in range(4,11): add([key for key in ranked if key[0]==col][:size])
        for offset in (0,5):
            add(sorted(pool,key=lambda x: (x[0],x[1]))[offset:offset+size])
        if not available():break
    # Seeded greedy expansion, backward deletion, beam search, and restart hill-climbing.
    beam=[((),proxy((),[]))]
    for depth in range(1,25):
        if not available(): break
        candidates=[]
        for keys,_ in beam:
            candidates += [(tuple(sorted(keys+(key,))),None) for key in pool if key not in keys]
        candidates = list(dict.fromkeys(k for k,_ in candidates))
        scored=sorted(((k,proxy(k,[])) for k in candidates),key=lambda item:item[1])[:8]
        for k,_ in scored: add(k)
        beam=scored
    for restart in range(18):
        if not available():break
        chosen=set(RNG.sample(pool,RNG.randrange(1,min(24,len(pool))+1)))
        for iteration in range(40):
            if not available(): break
            neighbors=[]
            for _ in range(12):
                alt=chosen.copy();key=RNG.choice(pool)
                if key in alt:alt.remove(key)
                elif len(alt)<24:alt.add(key)
                if alt:neighbors.append(alt)
            if neighbors:
                choice=min(neighbors,key=lambda n:proxy(n,[]))
                if proxy(choice,[])<proxy(chosen,[]):chosen=choice
        add(chosen)
        # Backward deletion removes the least useful slot one at a time.
        while len(chosen)>1 and available():
            chosen=min((chosen-{k} for k in chosen),key=lambda n:proxy(n,[]))
            add(chosen)
    # Rank by proxy, with diverse widths and column patterns preserved.
    sets.sort(key=lambda k:proxy(k,[]))
    selected=[]
    for width in (1,2,3,4,6,8,12,16,20,24):
        selected.extend([s for s in sets if len(s)==width][:5])
    selected.extend(sets[:40]);selected=list(dict.fromkeys(selected))[:80]
    for keys in selected:
        if len(records)>=80 or not available(90):break
        # Coordinate descent over up to eight real compensation slots. Actions
        # may be repeated or nonconsecutive; predicate reuse is explicitly rewarded.
        comps=[]
        for iteration in range(8):
            if not available(90):break
            options=[]
            for col in range(4,11):
                for name,expr,sig in predicates:
                    trial=comps+[(col,expr,sig)]
                    p=proxy(keys,trial)+.00002*(name!='one')+.00001*len(trial)
                    options.append((p,col,expr,sig))
            best=min(options,key=lambda x:x[0])
            if best[0]>=proxy(keys,comps)-.00001:break
            comps.append((best[1],best[2],best[3]))
        chosen_comp=[(col,expr) for col,expr,_ in comps]
        trial_id=len(records)
        trial_dir=HERE/f'trial_{trial_id:03d}'
        trial_dir.mkdir(exist_ok=True)
        path=trial_dir/'candidate.py';path.write_text(make_source(keys,chosen_comp))
        try:
            circuit=load(path)._build_circuit()
            small=measure(circuit,subset)
            cost=float(circuit.gatecost().total)
            entry=dict(id=trial_id,path=str(path),deletions=[list(k) for k in keys],observations=[expr for _,expr in chosen_comp],compensation=[list(x) for x in chosen_comp],proxy=proxy(keys,comps),subset_evm=small[0],gate_cost=cost,partial_product_count=circuit.partial_product_count,seed=913006,budget_seconds=1800)
            if small[0]<-57.57 and (cost<958.2 or circuit.partial_product_count<93) and available(90):
                entry['validation_evm']=measure(circuit,large)[0]
            records.append(entry)
            (trial_dir/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
            print(trial_id,len(keys),len(comps),round(cost,1),round(small[0],5),entry.get('validation_evm'),flush=True)
            MANIFEST.write_text(json.dumps(dict(start=start,deadline=deadline,original_columns=[len(x) for x in columns],parent=dict(gate_cost=958.2,evm_db=-57.77611271366918,partial_product_count=93),trials=records),indent=2)+'\n')
        except Exception as exc:
            print('failed',trial_id,repr(exc),flush=True)
            records.append(dict(id=trial_id,error=repr(exc)))
    print('search_complete',len(records),deadline-time.monotonic(),flush=True)

if __name__=='__main__':run()
