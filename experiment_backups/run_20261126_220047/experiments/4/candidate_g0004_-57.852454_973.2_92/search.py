"""Deterministic wide pre-compression slot search on the configured stimulus.

Only the final standalone source is delivered; this driver and trials remain experiments.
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
seed = 40917
rng = random.Random(seed)
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/4/candidate_g0004_0000'
PARENT = EXP / 'parent.py'
TARGET = ROOT / 'generations/4/candidate_g0004_0000.py'
STIM = ROOT / 'stimulus.npy'
sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

def load(path):
    spec = importlib.util.spec_from_file_location('search_trial', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

parent_source = PARENT.read_text()
Parent = load(PARENT).Candidate
class Inventory(Parent):
    def _product_columns(self, a, b, c, d, zero, one):
        cols = super()._product_columns(a, b, c, d, zero, one)
        self.inventory = [x.copy() for x in cols]
        return cols

pc = Inventory()._build_circuit()
slots = [(col, pos, node) for col, bucket in enumerate(pc.inventory) for pos, node in enumerate(bucket) if 4 <= col <= 10 and node not in (pc._zero, pc._one)]
print('START', start, 'DEADLINE', deadline, 'PARENT', pc.gatecost().total, pc.partial_product_count, flush=True)
print('COLUMNS', [(i, [(p, n, pc.nodes[n].kind) for p, n in enumerate(x)]) for i, x in enumerate(pc.inventory)], flush=True)
samples = np.load(STIM, mmap_mode='r')
small = np.asarray(samples[::257][:4096]); medium = np.asarray(samples[::47][:16384]); profiling = small[:2048]
# Evaluate original semantic slot values on the fixed external stimulus; no replacement stimuli.
unique = sorted({n for _, _, n in slots})
values = {n: np.empty(len(profiling), dtype=np.uint8) for n in unique}
for offset in range(0, len(profiling), 64):
    block = profiling[offset:offset+64].tolist()
    v = _simulate_packed_values(pc, block, input_width=9)
    for n in unique:
        values[n][offset:offset+len(block)] = np.fromiter(((v[n] >> j) & 1 for j in range(len(block))), dtype=np.uint8, count=len(block))
base = np.array(pc.simulate_many(profiling.tolist()), dtype=np.int64)
truth = (profiling[:, 0]*profiling[:, 1]+profiling[:, 2]*profiling[:, 3]).astype(np.float64)/128
base_error = truth-np.floor(base/128+0.5)
slot_data = {}
for col, pos, n in slots:
    val = values[n].astype(np.float64)*(1<<col)/128
    # Marginal covariance with the parent error estimates weighted direction.
    slot_data[(col, pos)] = dict(col=col, pos=pos, node=n, mean=float(val.mean()), var=float(val.var()), cov=float(np.mean(val*base_error)), weight=float(1<<col))
slot_keys = list(slot_data)
ordered = sorted(slot_keys, key=lambda s: (slot_data[s]['col'], abs(slot_data[s]['cov']), s))
by_col = {c:[s for s in ordered if s[0] == c] for c in range(4,11)}
# Output bit 0..5 are forced zero, so low columns may have negligible observable effect.
ranked = sorted(slot_keys, key=lambda s:(abs(slot_data[s]['cov']) + slot_data[s]['var']*.25 + slot_data[s]['mean']**2*.1, s))
node_occurrences = {}
for s in slot_keys: node_occurrences.setdefault(slot_data[s]['node'], []).append(s)
repeated = [x for x in node_occurrences.values() if len(x)>1]

def proxy(group):
    if not group:return 0.
    weights = np.zeros(len(profiling), dtype=np.float64)
    for s in group:
        d=slot_data[s]; weights += values[d['node']] * d['weight']/128
    # Bias, variance, rounding-boundary proximity, and number of removed slots.
    boundary = np.mean((np.abs((base % 128)-64)<12) & (weights>.03))
    return float(3*len(group)-10*abs(weights.mean())-6*np.sqrt(weights.var())-8*boundary)

def normalize(group):return tuple(sorted(set(group)))
sets=[]; seen=set()
def add(group):
    group=normalize(group)
    if group and len(group)<=24 and group not in seen:
        seen.add(group);sets.append(group)
# Seeded greedy expansion, contiguous low columns, sparse and bias-ranked sets.
for size in (1,2,3,4,6,8,10,12,16,20,24):
    for order in (ordered, ranked, list(reversed(ranked))):add(order[:size])
    for j in range(4,8):add([s for c in range(j,min(j+3,11)) for s in by_col[c]][:size])
    add([s for k,s in enumerate(ranked) if k%3==0][:size])
    add([s for k,s in enumerate(ranked) if k%4==1][:size])
for group in repeated:add(group)
# Greedy proxy expansion and backward deletion, plus deterministic random-restart hill climb.
for restart in range(12):
    if time.monotonic() >= deadline:break
    pool = ranked[:min(len(ranked), 22+restart*3)]
    current = [] if restart<4 else rng.sample(pool,min(3,len(pool)))
    for it in range(18):
        if time.monotonic() >= deadline:break
        proposals=[]
        for s in rng.sample(pool,min(24,len(pool))):
            trial=normalize(([x for x in current if x!=s] if s in current else current+[s]))
            if 0<len(trial)<=24:proposals.append((proxy(trial)+rng.random()*.04, trial))
        if proposals: current=list(max(proposals)[1]);add(current)
    for s in current: add([x for x in current if x!=s])
# Beam over diverse proxy-ranked deletion groups; screen at most 80 physical configurations.
sets.sort(key=lambda group:(-proxy(group), -len(group), group))
all_groups=[]
for group in sets[:40]:all_groups.append(group)
for size in (1,2,4,8,12,16,20,24):
    for order in (ordered,ranked):
        g=normalize(order[:size]);
        if g not in all_groups:all_groups.append(g)
for group in sets:
    if len(all_groups)>=65:break
    if group not in all_groups:all_groups.append(group)

archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
population=[tuple(record['objectives']) for record in archive['records']]
for filename in sorted((ROOT/'generations').glob('*/candidate_g*.json')):
    try:
        data=json.loads(filename.read_text());obj=data.get('objectives')
        if obj and len(obj)==3: population.append(tuple(obj))
    except (ValueError,TypeError):pass

def dominated(cost,evm,count):
    return any(a<=cost and b<=evm and c<=count and (a<cost or b<evm or c<count) for a,b,c in population)

def source(group, compensation):
    # Deletion indices refer to original layout, processed backward per column.
    groups={}
    for col,pos in group:groups.setdefault(col,[]).append(pos)
    statements=['        # Delete original (column, position) slots in reverse position order.']
    for col in sorted(groups):
        for pos in sorted(groups[col],reverse=True):statements.append(f'        del cols[{col}][{pos}]')
    if compensation:
        statements.append('        # Explicit local weighted Boolean compensation before compression.')
        for col,expr in compensation: statements.append(f'        cols[{col}].append({expr})')
    replacement='\n'.join(statements)+'\n        return cols'
    return parent_source.replace('        return cols\n\n    def _compress_columns',replacement+'\n\n    def _compress_columns',1)

def check_time(expected=0):return time.monotonic()+expected < deadline

def score(circuit, subset):
    x=subset.tolist();raw=np.asarray(circuit.simulate_many(x),dtype=np.float64)
    exact=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]).astype(float)/128
    error=exact-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(exact))), float(np.mean(error**2)), float(np.mean(error))

manifest=dict(seed=seed,start_monotonic=start,deadline_monotonic=deadline,stimulus=str(STIM),parent=dict(cost=973.2,evm_db=-57.852453944355204,partial_product_count=92),slot_inventory=[dict(column=c,position=p,node=n,kind=pc.nodes[n].kind,**{k:v for k,v in slot_data[(c,p)].items() if k not in ('col','pos','node')}) for c,p,n in slots],population_objectives=population,trials=[])
trials=0; finalists=[]
# Use trial-specific directories and gate_cost on every shortlist survivor.
for group in all_groups:
    if trials>=76 or not check_time(12):break
    # Simple conditional-mean/median weighted actions: shared existing input and
    # retained partial-product signals. Avoid enormous compensation cones.
    options=[[]]
    if len(group)>=3:
        cols=sorted({s[0] for s in group});
        candidates=[(cols[0], 'one'),(cols[0], 'b[0]'),(cols[0], 'd[0]')]
        if cols[0]<=6:candidates += [(6,'b[0]'),(6,'d[0]')]
        for col,expr in candidates[:3]:options.append([(col,expr)])
    for compensation in options:
        if trials>=80 or not check_time(10):break
        trials+=1
        directory=EXP/f'trial_{trials:03d}'
        directory.mkdir(exist_ok=True)
        path=directory/'candidate.py'
        path.write_text(source(group,compensation))
        entry=dict(id=trials,source=str(path),deleted_original_slots=[list(s) for s in group],compensation=[list(x) for x in compensation],proxy=proxy(group),observations=[x[1] for x in compensation if x[1]!='one'])
        try:
            circuit=load(path).build_circuit();circuit.validate()
            entry['cost']=circuit.gatecost().total;entry['partial_product_count']=circuit.partial_product_count
            entry['small_evm_db'],entry['small_mse'],entry['small_bias']=score(circuit,small)
            if entry['small_evm_db'] < -57.49 and entry['cost']<973.2 and check_time(3):
                entry['medium_evm_db'],entry['medium_mse'],entry['medium_bias']=score(circuit,medium)
                if entry['medium_evm_db'] < -57.52 and not dominated(entry['cost'],entry['medium_evm_db'],entry['partial_product_count']):
                    finalists.append(entry)
            entry['status']='screened'
        except Exception as exc:entry['status']='error';entry['exception']=repr(exc)
        manifest['trials'].append(entry)
        if trials%8==0:
            (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2));print('TRIAL',trials,'elapsed',round(time.monotonic()-start,1),'shortlist',len(finalists),flush=True)

# Finalization after stopping search: verify shortlisted circuits with both mandatory scripts.
manifest['search_end_monotonic']=time.monotonic();manifest['trial_count']=trials
finalists.sort(key=lambda x:(x['cost'],x['medium_evm_db'],x['partial_product_count']))
verified=[]
for entry in finalists[:5]:
    path=entry['source'];
    for name,cmd in (('complete_cost',['python',str(ROOT/'gate_cost.py'),path]),('complete_eval',['python',str(ROOT/'eval.py'),path,'--stimulus-file',str(STIM)])):
        result=subprocess.run(cmd,capture_output=True,text=True,env={**os.environ,'PYTHONPATH':'/home/guoliang/open_question_solver'},cwd=ROOT)
        if result.returncode:entry['verification_error']={name:result.stderr,'returncode':result.returncode};break
        entry[name]=json.loads(result.stdout)
    if 'complete_eval' in entry:
        cost=entry['complete_cost']['gate_cost'];evm=entry['complete_eval']['evm_db'];count=entry['complete_cost']['partial_product_count']
        entry['eligible']=(evm < -57.6 and not dominated(cost,evm,count) and cost<973.2 and count<=92)
        if entry['eligible']:verified.append(entry)
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
verified.sort(key=lambda x:(x['complete_cost']['gate_cost'],x['complete_eval']['evm_db'],x['complete_cost']['partial_product_count']))
chosen=verified[0] if verified else None
# Parent is already independently verified with both full scripts before this driver.
selected=Path(chosen['source']) if chosen else PARENT
TARGET.write_text(selected.read_text())
manifest['selected_source']=str(selected)
manifest['selected_metrics']=({k:chosen[k] for k in ('complete_cost','complete_eval')} if chosen else manifest['parent'])
manifest['finish_monotonic']=time.monotonic()
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
(EXP/'partial_product.complete').write_text('complete\n')
print('SELECTED',selected,manifest['selected_metrics'],'TRIALS',trials,flush=True)
