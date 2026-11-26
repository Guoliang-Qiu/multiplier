"""Deterministic wide partial-product deletion search, with a persistent monotonic deadline.

Only local, pre-compression column edits are generated. Evaluation subsets are
slices of the fixed externally supplied evaluator workload, never replacements.
"""
from __future__ import annotations
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'deadline.json'
SEED = 140002
PARENT = (HERE / 'parent.py').read_text()
STIMULUS = ROOT / 'stimulus.npy'
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, str(ROOT))


def deadline():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    state = {'start': start, 'deadline': start + 30 * 60, 'seed': SEED, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(state, indent=2) + '\n')
    return state


def load(path):
    spec = importlib.util.spec_from_file_location('local_trial_' + str(time.monotonic_ns()), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_for(deleted, compensation):
    # Positions are relative to the parent layout, after its two pre-existing
    # column-three deletions. Always pop original slots in reverse order.
    extra = '\n        # Wide local deletion and explicit weighted compensation before compression.\n'
    extra += f'        for col, pos in {repr(tuple(sorted(deleted, reverse=True)))}:\n            all_columns[col].pop(pos)\n'
    for col, feature in compensation:
        if feature[0] == 'const':
            expression = 'one'
        elif feature[0] == 'slot':
            expression = f'original[{feature[1]}][{feature[2]}]'
        elif feature[0] == 'not':
            expression = f'self._not(original[{feature[1]}][{feature[2]}])'
        elif feature[0] == 'and':
            expression = f'self._and(original[{feature[1]}][{feature[2]}], original[{feature[3]}][{feature[4]}])'
        elif feature[0] == 'or':
            expression = f'self._or(original[{feature[1]}][{feature[2]}], original[{feature[3]}][{feature[4]}])'
        else:
            raise ValueError(feature)
        extra += f'        all_columns[{col}].append({expression})\n'
    return PARENT.replace('        return all_columns\n\n    def _compress_columns(self):',
                          '        original = [list(bucket) for bucket in all_columns]\n' + extra +
                          '        return all_columns\n\n    def _compress_columns(self):')


def vectors(circuit, samples):
    """Vectorized evaluation of existing nodes solely for heuristic screening."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus*9:(bus+1)*9]):
            values[node] = ((samples[:,bus] >> bit) & 1).astype(np.int8)
    for i, node in enumerate(circuit.nodes):
        if values[i] is not None:
            continue
        kind = node.kind
        x = [values[j] for j in node.inputs]
        if kind == 'ZERO': values[i] = np.zeros(n,dtype=np.int8)
        elif kind == 'ONE': values[i] = np.ones(n,dtype=np.int8)
        elif kind == 'NOT': values[i] = 1-x[0]
        elif kind == 'AND': values[i] = x[0]&x[1]
        elif kind == 'OR': values[i] = x[0]|x[1]
        elif kind == 'XOR': values[i] = x[0]^x[1]
        elif kind == 'MUX_XOR': values[i] = x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else: raise ValueError(kind)
    raw = np.zeros(n,dtype=np.int64)
    for bit,node in enumerate(circuit.output_ids):
        raw += values[node].astype(np.int64) * (1<<bit if bit<18 else -(1<<18))
    return values, raw


def main():
    clock = deadline()
    due = clock['deadline']
    rng = random.Random(SEED)
    manifest = {'clock':clock,'parent': {'gate_cost':1020,'evm_db':-58.286088839628775,'partial_product_count':98}, 'trials':[], 'finalists':[]}
    data = np.load(STIMULUS, mmap_mode='r')
    # Probe only: retain a copy of the true columns immediately before compression.
    mod = load(HERE/'parent.py')
    class Probe(mod.Candidate):
        def _compress_columns(self):
            self.original_columns = [list(bucket) for bucket in self._columns]
            super()._compress_columns()
    probe = Probe()._build_circuit()
    cols = probe.original_columns
    manifest['original_columns'] = [{'column':c, 'nodes':v, 'kinds':[probe.nodes[x].kind for x in v]} for c,v in enumerate(cols)]
    small = np.asarray(data[::257][:4096],dtype=np.int64)
    large = np.asarray(data[::43][:16384],dtype=np.int64)
    vals, baseline = vectors(probe,small)
    _, baseline_large = vectors(probe,large)
    reference = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128
    reference_large = (large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64)/128
    norm = np.mean(reference**2)
    norm_large = np.mean(reference_large**2)
    slots = [(col,pos) for col in range(2,11) for pos,node in enumerate(cols[col]) if node not in (probe._zero,probe._one)]
    contrib = {(col,pos):vals[node].astype(np.int64)*(1<<col) for col,pos in slots for node in [cols[col][pos]]}
    biases = {str(k):float(np.mean(v)) for k,v in contrib.items()}
    manifest['slot_mean_weighted_contributions'] = biases
    # Select low-column retained observations with mild bias, including shared
    # repeated signal uses. Only already-constructed semantic nodes are tapped.
    observation = slots[:]
    def feature_values(feature):
        if feature[0]=='const':return np.ones(len(small),dtype=np.int64)
        a = vals[cols[feature[1]][feature[2]]].astype(np.int64)
        if feature[0]=='slot':return a
        if feature[0]=='not':return 1-a
        b = vals[cols[feature[3]][feature[4]]].astype(np.int64)
        return a&b if feature[0]=='and' else a|b
    features = [('const',)] + [('slot',*s) for s in observation] + [('not',*s) for s in observation if s[0]>=5]
    # Shared simple AND/OR predicates, restricted to inexpensive low inputs.
    for i,s in enumerate(observation[:18]):
        for t in observation[i+1:18]:
            if s[0]+t[0]>13:continue
            features.extend([('and',*s,*t),('or',*s,*t)])
    fv = [feature_values(f) for f in features]
    feature_cost = [0 if f[0] in ('const','slot','not') else 1 for f in features]
    rounded = lambda raw: np.floor(raw/128+.5)
    def proxy(deleted, compensation=()):
        residual = baseline.copy()
        for s in deleted: residual -= contrib[s]
        for col,index in compensation: residual += fv[index]*(1<<col)
        delta = reference - rounded(residual)
        mse = np.mean(delta*delta)
        evm = 10*np.log10(mse/norm)
        crossing = np.count_nonzero(rounded(residual)!=rounded(baseline))/len(small)
        bias = float(np.mean(delta)); variance=float(np.var(delta))
        complexity = sum(feature_cost[idx] for _,idx in compensation)
        # Optimistic reachable-cone saving from distinct deleted signal roots.
        unique = len({cols[c][p] for c,p in deleted})
        priority = len(deleted)*.055 + unique*.012 - max(0,evm+58.0)*1.2 - len(compensation)*.065 - complexity*.027 - abs(bias)*.12
        return priority, {'proxy_evm_db':float(evm),'proxy_bias':bias,'proxy_variance':variance,'boundary_crossing_fraction':float(crossing),'distinct_deleted_nodes':unique,'estimated_compensation_gate_cost':complexity}
    def optimize(delset, steps=2):
        residual = baseline.copy()
        for s in delset:residual -= contrib[s]
        actions = []
        # Coordinate descent over weighted columns and observation predicates.
        best = np.mean((reference-rounded(residual))**2)
        for _ in range(steps):
            if time.monotonic() >= due:break
            winner = None
            for col in range(3,12):
                if time.monotonic()>=due: break
                for idx,vector in enumerate(fv):
                    if len(actions)>=8:break
                    if len(vector)!=len(residual):continue
                    trial = residual + vector*(1<<col)
                    mse = np.mean((reference-rounded(trial))**2)
                    gain = best-mse - norm*(.00000006 if feature_cost[idx] else .00000001)
                    if winner is None or gain>winner[0]:winner=(gain,col,idx,mse)
            if winner is None or winner[0]<=0:break
            _,col,idx,best=winner
            actions.append((col,idx));residual += fv[idx]*(1<<col)
        return actions
    # Seeded greedy expansion and diverse contiguous/sparse/repeated-node sets.
    ranking = sorted(slots,key=lambda s:(abs(float(np.mean(contrib[s]))),s))
    seeds = [tuple()] + [tuple([s]) for s in ranking[:9]]
    for lo,hi in [(2,4),(3,6),(4,8),(6,10),(2,10)]:
        seeds.append(tuple(s for s in slots if lo<=s[0]<=hi)[:24])
    for node in {cols[c][p] for c,p in slots}:
        repeated = tuple(s for s in slots if cols[s[0]][s[1]]==node)
        if len(repeated)>1:seeds.append(repeated[:24])
    seeds += [tuple(rng.sample(slots,k)) for k in (4,7,10,14,18,22,24) for _ in range(3)]
    pool = set(tuple(sorted(seed)) for seed in seeds if seed)
    beam = [tuple()]
    for depth in range(1,25):
        if time.monotonic()>=due:break
        expanded = set()
        for seed in beam:
            picks = ranking[:20] + rng.sample(slots,min(16,len(slots)))
            for s in picks:
                if s not in seed:expanded.add(tuple(sorted(seed+(s,))))
        ranked = sorted(expanded,key=lambda x:proxy(x)[0],reverse=True)
        beam = ranked[:7]
        pool.update(beam)
        # Backward deletion and random-restart hill-climbing.
        if depth in (8,14,20,24):
            for seed in beam[:3]:
                pool.update(tuple(s for s in seed if s!=drop) for drop in seed)
    ordered = sorted(pool,key=lambda x:proxy(x)[0],reverse=True)
    # Balance progressively wider trials and globally high-score trials.
    prioritized = []
    for size in (1,2,3,4,5,6,8,10,12,15,18,21,24):
        prioritized += [x for x in ordered if len(x)==size][:4]
    prioritized += ordered[:65]
    prioritized = list(dict.fromkeys(prioritized))
    archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
    population = [tuple(r['objectives']) for r in archive]
    # Include the complete current generation and all historical named candidate
    # records with their evaluator-produced objective triples if available.
    manifest['archive_objectives'] = population
    best_candidate = None
    done = set()
    for deleted in prioritized:
        if time.monotonic()+90>=due or len(manifest['trials'])>=80:break
        if deleted in done or len(deleted)>24:continue
        done.add(deleted)
        action = optimize(deleted,steps=min(6,max(2,len(deleted)//3)))
        # Also explicitly retain an uncompensated case when correction harms size.
        choices = [action] if action else [[]]
        if action and len(deleted)>=7: choices.append([])
        for actions in choices:
            if time.monotonic()+90>=due or len(manifest['trials'])>=80:break
            index = len(manifest['trials'])
            name = f'trial_{index:03d}'
            trial_dir = HERE/name
            trial_dir.mkdir(exist_ok=True)
            compensation = [(c,features[i]) for c,i in actions]
            path = trial_dir/'candidate.py'
            path.write_text(source_for(deleted,compensation))
            score, info = proxy(deleted,actions)
            record = {'id':name,'deleted_original_parent_slots':deleted,'compensation':[{'column':c,'observation':features[i]} for c,i in actions], 'proxy_score':score, **info,'seed':SEED}
            try:
                candidate = load(path).build_circuit()
                candidate.validate()
                record['gate_cost']=candidate.gatecost().total
                record['partial_product_count']=candidate.partial_product_count
                # Broad screening then a larger fixed-workload validation subset.
                small_raw = np.asarray(candidate.simulate_many(small.tolist()),dtype=np.int64)
                e = reference-rounded(small_raw)
                record['screen_evm_db']=float(10*np.log10(np.mean(e*e)/norm))
                if record['screen_evm_db'] < -57.48:
                    large_raw = np.asarray(candidate.simulate_many(large.tolist()),dtype=np.int64)
                    el = reference_large-rounded(large_raw)
                    record['validation_evm_db']=float(10*np.log10(np.mean(el*el)/norm_large))
                if record.get('validation_evm_db',0)<-57.62 and record['gate_cost']<1020:
                    # Full evaluation only for short-listed candidates; reserve
                    # >90 seconds before initiating the ~35-second synchronous job.
                    if time.monotonic()+90<due:
                        env = dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
                        cp = subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,env=env,timeout=20,check=True)
                        record['gate_cost_cli'] = json.loads(cp.stdout)
                        cp = subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(STIMULUS)],capture_output=True,text=True,env=env,timeout=65,check=True)
                        record['complete_metrics'] = json.loads(cp.stdout)
                        objectives = (record['gate_cost_cli']['gate_cost'],record['complete_metrics']['evm_db'],record['gate_cost_cli']['partial_product_count'])
                        record['objectives'] = objectives
                        record['pareto_nondominated'] = not any(all(a<=b for a,b in zip(old,objectives)) for old in population)
                        if objectives[1]<-57.6 and record['pareto_nondominated']:
                            manifest['finalists'].append(name)
                            if best_candidate is None or objectives[0]<best_candidate[0][0]:
                                best_candidate = (objectives,str(path))
                record['status']='completed'
            except Exception as exc:
                record['status']='failed';record['exception']=repr(exc)
            manifest['trials'].append(record)
            (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print(name,record['gate_cost'] if 'gate_cost' in record else 'fail',record.get('validation_evm_db'),record.get('objectives'),flush=True)
    manifest['search_stop_monotonic']=time.monotonic()
    manifest['chosen_trial_source']=best_candidate[1] if best_candidate else str(HERE/'parent.py')
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('CHOSEN',manifest['chosen_trial_source'], 'TRIALS',len(manifest['trials']))

if __name__ == '__main__':main()
