"""Deterministic wide deletion search on the sole configured external stimulus.

Parent stages remain intact. All deletions refer to original pre-compression positions;
compensation is appended as actual Boolean weighted column slots.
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
WORK = ROOT.parents[2]
PARENT = ROOT / 'parent.py'
STATE = ROOT / 'search_state.json'
SEED = 170006
BUDGET_SECONDS = 30 * 60
sys.path.insert(0, str(WORK.parent / 'open_question_solver'))


def state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    start = time.monotonic()
    data = {'start': start, 'deadline': start + BUDGET_SECONDS,
            'seed': SEED, 'budget_seconds': BUDGET_SECONDS, 'trials': []}
    STATE.write_text(json.dumps(data, indent=2) + '\n')
    return data


def remaining():
    return state()['deadline'] - time.monotonic()


def save(s):
    STATE.write_text(json.dumps(s, indent=2) + '\n')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def metrics(circuit, samples):
    raw = np.asarray(circuit.simulate_many(samples.tolist()), dtype=np.int64)
    exact = samples[:, 0]*samples[:, 1]+samples[:, 2]*samples[:, 3]
    error = exact - (np.floor(raw / 128 + .5).astype(np.int64) * 128)
    return float(np.mean(error.astype(float)**2)), raw


def columns_and_parent():
    mod = load(PARENT, 'frozen_parent')
    class Inspect(mod.Candidate):
        def _compress_columns(self):
            self.original_columns = [list(col) for col in self._columns]
            return super()._compress_columns()
    circuit = Inspect()._build_circuit()
    return circuit, circuit.original_columns


def source(deletions, compensation):
    base = PARENT.read_text()
    assert base.count('        return cols\n\n    def _compress_columns') == 1
    lines = ['        # Wide local mutation: remove ORIGINAL column slots in reverse position order.']
    for col in sorted({c for c, p in deletions}):
        positions = sorted((p for c, p in deletions if c == col), reverse=True)
        lines.append(f'        for position in {positions!r}:')
        lines.append(f'            del cols[{col}][position]')
    for col, kind, args in compensation:
        if kind == 'ONE':
            lines.append(f'        cols[{col}].append(one)')
        elif kind == 'COPY':
            lines.append(f'        cols[{col}].append(cols[{args[0]}][{args[1]}])')
        elif kind in ('AND', 'OR', 'XOR'):
            x, y = args
            lines.append(f'        cols[{col}].append(self._{kind.lower()}(cols[{x[0]}][{x[1]}], cols[{y[0]}][{y[1]}]))')
    lines.append('        return cols\n\n    def _compress_columns')
    return base.replace('        return cols\n\n    def _compress_columns', '\n'.join(lines))


def main():
    s = state()
    rng = random.Random(SEED)
    workload = np.load(WORK / 'stimulus.npy', allow_pickle=False).astype(np.int64)
    parent, columns = columns_and_parent()
    s['parent'] = {'cost': parent.gatecost().total, 'slots': sum(map(len, columns)),
                   'column_nodes': [[int(x) for x in col] for col in columns],
                   'column_lengths': list(map(len, columns)), 'evm_db': -57.852453944355204}
    save(s)
    # Deterministic broad/validation subsets drawn exclusively from the fixed workload.
    broad = workload[np.linspace(0, len(workload)-1, 4096, dtype=int)]
    validation = workload[np.linspace(0, len(workload)-1, 32768, dtype=int)]
    base_mse, base_raw = metrics(parent, broad)
    _, validation_raw = metrics(parent, validation)
    # Packed semantic node observations: no replacement inputs, and no sampled don't-cares.
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    observations = {}
    candidates = [(col, pos) for col in range(4, 11) for pos, node in enumerate(columns[col])
                  if node not in (parent._zero, parent._one)]
    for col, pos in candidates:
        node = columns[col][pos]
        if node not in observations:
            bits = np.empty(len(broad), dtype=np.int8)
            for begin in range(0, len(broad), 64):
                vals = _simulate_packed_values(parent, broad[begin:begin+64].tolist(), input_width=9)
                word = vals[node]
                for j in range(min(64, len(broad)-begin)):
                    bits[begin+j] = (word >> j) & 1
            observations[node] = bits
    exact = broad[:,0]*broad[:,1]+broad[:,2]*broad[:,3]
    weighted = {(c,p): (observations[columns[c][p]].astype(np.int64) << c) for c,p in candidates}
    # Count unique original ancestors to approximate reachable-cone savings.
    uses = {}
    for node in parent.nodes:
        for i in node.inputs:
            uses[i] = uses.get(i, 0) + 1
    ranked = sorted(candidates, key=lambda pair: (pair[0], -np.mean(weighted[pair]),
                          uses.get(columns[pair[0]][pair[1]], 0), pair[1]))
    s['slot_ranking'] = [{'slot': list(pair), 'mean_weighted': float(weighted[pair].mean()),
                           'reuse': uses.get(columns[pair[0]][pair[1]], 0)} for pair in ranked]
    save(s)
    def proxy(group, additions=()):
        predicted = base_raw.copy()
        for pair in group:
            predicted -= weighted[pair]
        for col, bit in additions:
            predicted += np.asarray(bit, dtype=np.int64) << col
        err = exact - np.floor(predicted/128+.5)*128
        bias = abs(float(err.mean()))
        crossings = float(np.count_nonzero(np.floor(predicted/128+.5) != np.floor(base_raw/128+.5)))/len(predicted)
        savings = sum(1/(1+uses.get(columns[c][p],0)) for c,p in group)
        return float(np.mean(err*err) - .035*savings - .006*len(group) +
                     .01*len(additions) + .00001*bias + .00001*crossings)
    # Seeded greedy expansions, backward deletion, beams, and random-restart hill climbing.
    groups = {tuple(sorted([pair])) for pair in ranked}
    beams = [((), base_mse)]
    pool = ranked[:min(42,len(ranked))]
    for size in range(1,25):
        if remaining() < 90: break
        next_beam = {}
        for group,_ in beams:
            for pair in pool:
                if pair in group: continue
                trial = tuple(sorted(group+(pair,)))
                next_beam[trial] = proxy(trial)
        beams = sorted(next_beam.items(), key=lambda x:x[1])[:10]
        groups.update(k for k,v in beams[:4])
        if size in (4,8,12,16,20,24):
            for restart in range(6):
                if remaining() < 90: break
                group = tuple(sorted(rng.sample(pool, min(size,len(pool)))))
                for step in range(30):
                    if remaining() < 90: break
                    trial = tuple(sorted(set(group)-{rng.choice(group)} | {rng.choice(pool)}))
                    if len(trial)==len(group) and proxy(trial)<proxy(group): group=trial
                groups.add(group)
                # Backward deletion removes low-value slots from large patterns.
                groups.add(min((tuple(x for x in group if x != pair) for pair in group),key=proxy))
            groups.add(tuple(sorted(pool[:size])))
            groups.add(tuple(sorted(ranked[-size:])))
    # Favor candidates with genuinely different widths, while proxy remains advisory.
    ordered = sorted(groups,key=lambda g:(proxy(g),-len(g)))
    picks = []
    for width in (1,2,3,4,6,8,10,12,16,20,24):
        pick = [g for g in ordered if len(g)==width][:5]
        picks.extend(pick)
    picks = list(dict.fromkeys(picks))[:70]
    archive = json.loads((WORK/'generations/pareto_archive/archive.json').read_text())
    population = [r['objectives'] for r in archive['records']]
    best = None
    for index, group in enumerate(picks):
        if remaining() < 90 or len(s['trials']) >= 80: break
        # Conditional mean/median action: include at most two local compensation
        # slots. Constants and shared retained observations are scored with the
        # rounded-output proxy, never inferred to be don\'t-cares.
        actions = [([], [])]
        retained = [(c,p) for c,p in ranked if (c,p) not in group and c>=6]
        for col in range(6,11):
            actions.append(([(col,'ONE',())], [(col,np.ones(len(broad),dtype=np.int8))]))
            for c,p in retained[:12]:
                if (c,p) in group: continue
                # Original index may have shifted after removal; map to retained slot.
                shifted = p-sum(gc==c and gp<p for gc,gp in group)
                actions.append(([(col,'COPY',(c,shifted))],[(col,observations[columns[c][p]])]))
        actions.sort(key=lambda a:proxy(group,a[1])+.003*len(a[0]))
        compensation, proxy_bits = actions[0]
        if remaining() < 75: break
        trial_dir = ROOT / f'trial_{index:03d}'
        trial_dir.mkdir(exist_ok=True)
        path = trial_dir / 'candidate.py'
        path.write_text(source(group,compensation))
        try:
            mod = load(path, f'wide_trial_{index}')
            circuit = mod.build_circuit()
            cost = circuit.gatecost().total
            mse, _ = metrics(circuit, broad)
            validation_mse = None
            if mse < base_mse*1.45 and remaining()>75:
                validation_mse,_ = metrics(circuit, validation)
            entry = {'trial':index, 'deletions':[list(p) for p in group],
                     'compensation':compensation,'observations': [columns[c][p] for c,p in retained[:12]],
                     'seed':SEED,'proxy':proxy(group,proxy_bits),'broad_mse':mse,
                     'validation_mse':validation_mse,'gate_cost':cost,
                     'partial_product_count': circuit.partial_product_count,
                     'source':str(path),'remaining':remaining()}
            # Finalists get complete external eval only when still safely within budget.
            if validation_mse is not None and validation_mse < base_mse*1.20 and remaining()>65:
                proc = subprocess.run([sys.executable,str(WORK/'eval.py'),'--stimulus-file',str(WORK/'stimulus.npy'),str(path)],capture_output=True,text=True,timeout=min(65,max(10,remaining()-5)))
                if proc.returncode == 0:
                    entry['full_eval'] = json.loads(proc.stdout)
                    objective = [cost,entry['full_eval']['evm_db'],circuit.partial_product_count]
                    entry['objectives'] = objective
                    entry['eligible'] = objective[1] < -57.6 and not any(all(x<=y for x,y in zip(other,objective)) for other in population)
                    if entry['eligible'] and (best is None or (objective[0],objective[2],objective[1]) <
                                                   (best['objectives'][0],best['objectives'][2],best['objectives'][1])):
                        best = entry
                else: entry['eval_error'] = proc.stderr
            (trial_dir/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
            s['trials'].append(entry)
            s['best'] = best
            save(s)
            print(index, len(group),cost, round(mse,2),
                  None if validation_mse is None else round(validation_mse,2),
                  entry.get('objectives'), 'remaining',int(remaining()),flush=True)
        except Exception as exc:
            entry = {'trial': index, 'deletions':[list(p) for p in group], 'error':repr(exc)}
            s['trials'].append(entry); save(s)
            print(entry,flush=True)
    s['search_stopped'] = time.monotonic()
    save(s)
    print('BEST',json.dumps(best),flush=True)

def search_more():
    """Second deterministic beam: multi-bit observations, constants, and rounded scoring."""
    s = state()
    if remaining() < 90 or len(s['trials']) >= 80:
        return
    rng = random.Random(SEED + 1)
    workload = np.load(WORK/'stimulus.npy',allow_pickle=False).astype(np.int64)
    subset = workload[np.linspace(0,len(workload)-1,8192,dtype=int)]
    validation = workload[np.linspace(0,len(workload)-1,32768,dtype=int)]
    circuit, columns = columns_and_parent()
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    raw = np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.int64)
    exact = subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]
    base_mse = float(np.mean((exact-np.floor(raw/128+.5)*128)**2))
    slots = [(c,p) for c in range(4,11) for p,n in enumerate(columns[c])
             if n not in (circuit._zero,circuit._one)]
    words = {}
    for offset in range(0,len(subset),64):
        v = _simulate_packed_values(circuit,subset[offset:offset+64].tolist(),input_width=9)
        for node in set(columns[c][p] for c,p in slots):
            if node not in words: words[node]=np.empty(len(subset),dtype=np.int8)
            words[node][offset:offset+64] = [(v[node]>>j)&1 for j in range(64)]
    def score(pred,actions):
        err=exact-np.floor(pred/128+.5)*128
        return float(np.mean(err.astype(float)**2)) + len(actions)*2
    shortlist = [t for t in s['trials'] if 'deletions' in t and len(t['deletions']) in (1,2,3,4,6,8,10,12,16,20,24)]
    # Bias-balanced diverse deletion patterns, distinct widths, and locally shared nodes.
    shortlist.sort(key=lambda t:(t.get('broad_mse',float('inf')) + .2*t.get('gate_cost',1000),-len(t['deletions'])))
    bases = []
    for size in (1,2,3,4,6,8,10,12,16,20,24):
        bases.extend([tuple(map(tuple,t['deletions'])) for t in shortlist if len(t['deletions'])==size][:2])
    bases = list(dict.fromkeys(bases))
    while len(bases)<29:
        size = rng.choice((5,7,9,11,14,18,22,24))
        bases.append(tuple(sorted(rng.sample(slots,size))))
    for group in bases:
        if len(s['trials'])>=80 or remaining()<105: break
        index=len(s['trials'])
        removed=sum(words[columns[c][p]].astype(np.int64)*(1<<c) for c,p in group)
        initial=raw-removed
        chosen=[]
        used=set()
        # Greedy rounded-output coordinate descent on original weighted semantics.
        for iteration in range(8):
            if remaining()<100: break
            current=initial.copy()
            for col,kind,args,node in chosen: current += words[node].astype(np.int64)*(1<<col) if kind=='COPY' else 1<<col
            previous=score(current,chosen)
            winner=None
            for col in range(4,11):
                options=[('ONE',(),None)]
                # Limit observations to retained semantic signals and track shifted indices.
                options.extend(('COPY',(c,p-sum(gc==c and gp<p for gc,gp in group)),columns[c][p])
                               for c,p in slots if (c,p) not in group and c<=8)
                for kind,args,node in options:
                    key=(col,kind,args)
                    if key in used: continue
                    bit=1 if node is None else words[node].astype(np.int64)
                    proposed=score(current+bit*(1<<col),chosen+[1])
                    if proposed < previous and (winner is None or proposed<winner[0]):
                        winner=(proposed,(col,kind,args,node))
            if winner is None: break
            chosen.append(winner[1]); used.add(winner[1][:3])
        compensation=[(col,kind,args) for col,kind,args,node in chosen]
        folder=ROOT/f'trial_{index:03d}'
        folder.mkdir(exist_ok=True)
        path=folder/'candidate.py'
        path.write_text(source(group,compensation))
        entry={'trial':index,'deletions':[list(z) for z in group],
               'compensation':compensation,'observations':[z[3] for z in chosen if z[3] is not None],
               'seed':SEED+1,'budget_seconds':BUDGET_SECONDS,'proxy':score(initial+sum((1<<col)*(1 if node is None else words[node].astype(np.int64)) for col,kind,args,node in chosen),chosen),
               'source':str(path)}
        try:
            mod=load(path,f'wide_second_{index}')
            candidate=mod.build_circuit()
            candidate.validate()
            entry['gate_cost']=candidate.gatecost().total
            entry['partial_product_count']=candidate.partial_product_count
            entry['broad_mse'],_=metrics(candidate,subset)
            if entry['broad_mse'] < base_mse*1.32 and remaining()>90:
                entry['validation_mse'],_=metrics(candidate,validation)
                if entry['validation_mse'] < base_mse*1.25 and remaining()>75:
                    proc=subprocess.run([sys.executable,str(WORK/'eval.py'),'--stimulus-file',str(WORK/'stimulus.npy'),str(path)],capture_output=True,text=True,timeout=min(70,remaining()-6))
                    if proc.returncode==0:
                        entry['full_eval']=json.loads(proc.stdout)
                        obj=[entry['gate_cost'],entry['full_eval']['evm_db'],entry['partial_product_count']]
                        entry['objectives']=obj
                        archive=json.loads((WORK/'generations/pareto_archive/archive.json').read_text())
                        entry['eligible']=obj[1]<-57.6 and not any(all(x<=y for x,y in zip(r['objectives'],obj)) for r in archive['records'])
                        if entry['eligible'] and (s.get('best') is None or obj[0]<s['best']['objectives'][0]): s['best']=entry
                    else: entry['eval_error']=proc.stderr
        except Exception as exc: entry['error']=repr(exc)
        (folder/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
        s['trials'].append(entry); save(s)
        print(index,'size',len(group),'bits',len(chosen),'mse',entry.get('broad_mse'),
              'full',entry.get('objectives'),'remaining',int(remaining()),flush=True)
    s['search_stopped']=time.monotonic()
    save(s)


if __name__ == '__main__' and len(sys.argv)>1 and sys.argv[1]=='more':
    search_more()
