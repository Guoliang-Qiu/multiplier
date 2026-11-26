"""Deterministic bounded partial-product mutation search; fixed external stimulus.

Only candidate copies in trial directories are generated. Proxy uses arithmetic signed
slot contributions, quantization crossings, and observation-cone complexity; all
selected circuits are checked using the workspace circuit evaluator.
"""
import time
import json
import os
import sys
import math
import importlib.util
import subprocess
from pathlib import Path
import numpy as np
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/13/candidate_g0013_0000'
CLOCK = EXP / 'search_clock.json'
def clock():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    record = {'start': start, 'deadline': start + 1800, 'seconds': 1800, 'seed': 130013}
    CLOCK.write_text(json.dumps(record, indent=2) + '\n')
    return record
TIME = clock()
def remaining():
    return TIME['deadline'] - time.monotonic()

sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
PARENT = (EXP / 'parent.py').read_text()
spec = importlib.util.spec_from_file_location('frozen_parent', EXP / 'parent.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class Observed(module.Candidate):
    def _compress_columns(self):
        self.original_columns = [v[:] for v in self._columns]
        return super()._compress_columns()

samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
rng = np.random.default_rng(TIME['seed'])
small_idx = np.sort(rng.choice(len(samples), 3072, replace=False))
large_idx = np.sort(rng.choice(len(samples), 16384, replace=False))
small = samples[small_idx]
large = samples[large_idx]
base = Observed()._build_circuit()
original = base.original_columns
slots = [(col, pos) for col in range(4, 11) for pos in range(len(original[col]))]
base_cost = base.gatecost().total
base_slots = base.partial_product_count

def values_on(rows, ids):
    collected = {i: np.empty(len(rows), dtype=np.int64) for i in ids}
    for start in range(0, len(rows), 64):
        chunk = rows[start:start+64].tolist()
        packed = _simulate_packed_values(base, chunk, input_width=9)
        for i in ids:
            x = packed[i]
            for j in range(len(chunk)):
                collected[i][start+j] = (x >> j) & 1
    return collected

nodes = {original[c][p] for c,p in slots}
# Existing signals used as inexpensive semantic observations; no guesses about don't cares.
observation_ids = sorted(nodes | {94, 230, 414, 415, 416, 689, 722})
observed = values_on(small, observation_ids)
contributions = np.asarray([observed[original[c][p]] * (1 << c) for c,p in slots], dtype=np.int64)
ref = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128
base_raw = np.asarray(base.simulate_many(small.tolist()), dtype=np.int64)
def mse(raw):
    return float(np.mean((np.floor(raw / 128 + .5) - ref)**2))

# Rank compensation by nearest weighted action, conditional stump and shared OR/AND/XOR.
features = [('ONE', (), np.ones(len(small), dtype=np.int64), 0.0)]
for n in observation_ids:
    features.append(('ID', (n,), observed[n], .2))
for i in range(len(observation_ids)):
    for j in range(i+1, len(observation_ids)):
        x,y = observation_ids[i],observation_ids[j]
        if abs(x-y)>650: continue
        for kind, f in [('AND', np.bitwise_and), ('OR', np.bitwise_or), ('XOR', np.bitwise_xor)]:
            features.append((kind,(x,y),f(observed[x],observed[y]),1.0 if kind!='XOR' else 3.0))

features = features[:45]
POOL = [(col,kind,nodes_, f * (1 << col),cost) for col in range(4, 9) for kind,nodes_,f,cost in features if (kind!='ONE' or col<=6) and f.any()]
CACHE = {}

def optimize(deletion):
    deletion=tuple(sorted(deletion))
    if deletion in CACHE:return CACHE[deletion]
    ix = [slots.index(x) for x in deletion]
    raw = base_raw - np.sum(contributions[ix], axis=0) if ix else base_raw.copy()
    acts=[]
    for step in range(2):
        if remaining()<95: break
        current=mse(raw)
        best=None
        residual=(small[:,0]*small[:,1]+small[:,2]*small[:,3])-raw
        ranked=sorted(POOL,key=lambda t: -float(np.mean(t[3]*residual))/(1+t[4]))[:12]
        for col,kind,nodes_,potential,cost in ranked:
            if any(a[:3]==(col,kind,nodes_) for a in acts): continue
            err=mse(raw+potential)
            score=err+0.000025*(cost+len(acts)*3)
            if best is None or score<best[0]: best=(score,err,col,kind,nodes_,potential,cost)
        if best is None or best[1]>=current-0.00001: break
        _,err,col,kind,nodes_,potential,cost=best
        acts.append((col,kind,nodes_));raw=raw+potential
    result=(mse(raw),acts)
    CACHE[deletion]=result
    return result

manifest={'seed':TIME['seed'],'clock':TIME,'parent':{'gate_cost':base_cost,'partial_product_count':base_slots,'evm_db':-57.61668813404249},'trials':[], 'slots':[list(s) for s in slots], 'observations':observation_ids}
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
population=[r['objectives'] for r in archive]

def source_for(deletion,actions):
    lines=['        # Wide mutation: original pre-compression (column, position) slots.',
           '        # Reverse positions within each original column before local compensation.']
    for c in sorted({c for c,p in deletion}):
        for _,p in sorted((x for x in deletion if x[0]==c),reverse=True):
            lines.append(f'        del columns[{c}][{p}]')
    for col,kind,ids in actions:
        if kind=='ONE': expr='one'
        elif kind=='ID': expr=str(ids[0])
        else: expr=f'self._{kind.lower()}({ids[0]}, {ids[1]})'
        lines.append(f'        columns[{col}].append({expr})')
    needle='        return columns\n\ndef build_circuit():'
    assert PARENT.count(needle)==1
    return PARENT.replace(needle,'\n'.join(lines)+'\n'+needle)

def evaluate_rows(circuit, rows):
    raw=np.asarray(circuit.simulate_many(rows.tolist()),dtype=np.int64)
    ref=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3]).astype(np.float64)/128
    err=ref-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))

def dominates(a,b):
    return all(x<=y+1e-9 for x,y in zip(a,b)) and any(x<y-1e-9 for x,y in zip(a,b))

best=None
seen=set()
trial_limit=80
# Greedy, backward-deletion, beam alternatives and seeded random-restart expansion.
ranked=[]
for s in slots:
    score,act=optimize((s,))
    ranked.append((score,s,act))
ranked.sort(key=lambda t:t[0])
seeds=[x[1] for x in ranked[:22]]
ordered=sorted(slots,key=lambda s:(s[0], ranked.index(next(t for t in ranked if t[1]==s))))
sets=[]
for k in (1,2,3,4,6,8,12,16,20,24):
    sets.append(tuple(seeds[:k]))
    for c in range(4,9):
        group=[s for s in slots if s[0]>=c and s[0]<=min(c+2,10)]
        sets.append(tuple(group[:k]))
    sets.append(tuple(slots[i] for i in range(0,min(len(slots),k*3),3))[:k])
for _ in range(100):
    k=int(rng.choice([2,3,4,6,8,12,16,20,24]))
    weights=np.asarray([1/(1+max(0,c-5)) for c,p in slots],float)
    weights/=weights.sum()
    sets.append(tuple(slots[i] for i in rng.choice(len(slots),size=min(k,len(slots)),replace=False,p=weights)))
# Beam expansion evaluated on proxy only; no circuit until shortlist.
beam=[tuple()]
for depth in range(1,17):
    if remaining()<100: break
    pool=[]
    for b in beam:
        for s in seeds[:min(12+depth,22)]:
            if s not in b: pool.append(tuple(sorted(b+(s,))))
    pool=list(dict.fromkeys(pool))
    pool.sort(key=lambda x: optimize(x)[0] - .000035*len(x))
    beam=pool[:5]
    sets.extend(beam[:2])
# Prioritize low boundary error, deletion count and estimated cone savings.
ranked_sets=[]
for deletion in sets:
    if remaining()<100: break
    deletion=tuple(sorted(set(deletion)))
    if not deletion or len(deletion)>24 or deletion in seen:continue
    seen.add(deletion)
    error,actions=optimize(deletion)
    rank=error-.00008*len(deletion)+.00003*len(actions)
    ranked_sets.append((rank,error,deletion,actions))
ranked_sets.sort(key=lambda t:t[0])
manifest['proxy_shortlist']=[{'proxy_mse':v,'deletions':d,'actions':a} for _,v,d,a in ranked_sets[:100]]
( EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('proxy candidates',len(ranked_sets),'remaining',remaining(),flush=True)
# Trial directories contain standalone runnable sources and metrics.
for _,proxy,deletion,actions in ranked_sets[:trial_limit]:
    if remaining()<110:break
    index=len(manifest['trials'])
    directory=EXP/f'trial_{index:03d}'
    directory.mkdir(exist_ok=True)
    path=directory/'candidate.py'
    path.write_text(source_for(deletion,actions))
    spec=importlib.util.spec_from_file_location(f'trial_{index}',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    try:
        circuit=m.build_circuit();circuit.validate()
        gate=circuit.gatecost().total
        evm_small=evaluate_rows(circuit,small)
        obj_approx=[gate,evm_small,circuit.partial_product_count]
        record={'trial':index,'deletions':deletion,'actions':actions,'proxy_mse':proxy,'gate_cost':gate,'partial_product_count':circuit.partial_product_count,'screen_evm_db':evm_small}
        # Additional subset gives a robust estimate before costly complete check.
        if evm_small < -57.45 and gate<base_cost+30 and remaining()>95:
            evm_large=evaluate_rows(circuit,large)
            record['validation_evm_db']=evm_large
            if evm_large< -57.55 and remaining()>95:
                env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
                gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,timeout=25,env=env,check=True)
                full=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(75,max(45,int(remaining()-20))),env=env,check=True)
                record['gate_cost_tool']=json.loads(gc.stdout)
                record['complete_metrics']=json.loads(full.stdout)
                full_obj=[gate,record['complete_metrics']['evm_db'],circuit.partial_product_count]
                record['objectives']=full_obj
                record['eligible']=full_obj[1]<-57.6 and not any(dominates(other,full_obj) for other in population)
                if record['eligible'] and (best is None or dominates(full_obj,best['objectives']) or (not dominates(best['objectives'],full_obj) and full_obj[0]<best['objectives'][0])):
                    best={'source':str(path),'objectives':full_obj,'trial':index}
                    manifest['best']=best
    except Exception as e:
        record={'trial':index,'deletions':deletion,'actions':actions,'error':repr(e)}
    manifest['trials'].append(record)
    (directory/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(index,'remaining',round(remaining()),'gate',record.get('gate_cost'),'small',record.get('screen_evm_db'),'full',record.get('complete_metrics',{}).get('evm_db'),'eligible',record.get('eligible'),flush=True)
print('SEARCH_DONE',best,'trials',len(manifest['trials']),'remaining',remaining(),flush=True)
