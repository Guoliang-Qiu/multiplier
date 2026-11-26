"""Deterministic wide partial-product mutation on the fixed external stimulus.

Proxy arithmetic only prioritizes; complete circuits are independently simulated.
The parent compressor/output are inherited untouched. The original monotonic
clock is persisted and reused without extension on rerun.
"""
import importlib.util
import json
import math
import random
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'search_clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start_monotonic': start, 'deadline_monotonic': start+1800, 'budget_seconds': 1800})+'\n')
else:
    start = json.loads(CLOCK.read_text())['start_monotonic']
deadline = start + 1800
SEED = 120012
rng = random.Random(SEED)
np.random.seed(SEED)

def remaining():
    return deadline - time.monotonic()

def check():
    return remaining() > 65

spec = importlib.util.spec_from_file_location('frozen_parent', HERE/'parent.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Parent = module.Candidate
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

class Capture(Parent):
    def _compress_columns(self):
        self.original = [x[:] for x in self._columns]
        super()._compress_columns()

parent = Capture()._build_circuit()
columns = parent.original
slots = [(col,pos) for col in range(2,11) for pos in range(len(columns[col]))]
(HERE/'columns.json').write_text(json.dumps([{'column':i,'node_ids':col,'kinds':[parent.nodes[n].kind for n in col]} for i,col in enumerate(columns)],indent=2)+'\n')
workload = np.load(ROOT/'stimulus.npy', mmap_mode='r')
n = len(workload)
indices = {'screen':np.linspace(0,n-1,8192,dtype=np.int64), 'validation':np.linspace(0,n-1,65536,dtype=np.int64)}

def signals(circuit, samples, interesting):
    """Evaluate named semantic nodes and output using actual component truths."""
    interesting = set(interesting) | set(circuit.output_ids)
    out = {i: np.empty(len(samples),dtype=np.uint8) for i in interesting}
    for begin in range(0,len(samples),64):
        batch = samples[begin:begin+64].tolist()
        values = _simulate_packed_values(circuit,batch,input_width=9)
        size = len(batch)
        for i in interesting:
            bits = values[i]
            out[i][begin:begin+size] = np.fromiter(((bits>>j)&1 for j in range(size)), dtype=np.uint8,count=size)
    raw = sum(out[i].astype(np.int64)<<bit for bit,i in enumerate(circuit.output_ids))
    raw = np.where(raw >= 1<<18,raw-(1<<19),raw)
    return out, raw

# Semantic observations are retained column terms, complemented terms, and
# already-shared input leaves; never infer missing combinations as don't-cares.
observe = sorted(set(nid for col in columns[:12] for nid in col) | set(parent.input_ids))
obs_screen, baseline_raw = signals(parent, workload[indices['screen']],observe)
truth = (workload[indices['screen'],0].astype(np.int64)*workload[indices['screen'],1] + workload[indices['screen'],2]*workload[indices['screen'],3])/128.
denominator = np.mean(truth*truth)
slot_array = {(c,p):obs_screen[columns[c][p]].astype(np.int64)*(1<<c) for c,p in slots}
base_error = truth - np.floor(baseline_raw/128+.5)

def proxy(deletions, actions):
    change = -sum((slot_array[s] for s in deletions),np.zeros(len(truth),dtype=np.int64))
    for c,nid,neg in actions:
        change += ((1-obs_screen[nid]) if neg else obs_screen[nid]).astype(np.int64)*(1<<c)
    rounded = np.floor((baseline_raw+change)/128+.5)
    err = truth-rounded
    return float(np.mean(err*err)),float(np.mean(err)),float(np.mean(change)),change

# Rank slots by weighted residual and bias while recognizing output boundary.
ranking = []
for s in slots:
    mse,bias,_,_ = proxy([s],[])
    marginal = (np.mean(base_error*base_error)-mse)
    ranking.append((marginal, s, float(np.mean(slot_array[s]))))
ranking.sort(reverse=True)
(HERE/'slot_rank.json').write_text(json.dumps([{'slot':s,'weighted_mean':w,'mse_improvement':m} for m,s,w in ranking],indent=2)+'\n')

# Candidate observations are real parent pre-compression signals. Reuse nodes
# and avoid expensive newly reachable feature cones where possible.
features=[]
for nid in observe:
    kind=parent.nodes[nid].kind
    if nid not in {node for col in columns for node in col}: continue
    if kind in ('ZERO','ONE'): continue
    x=obs_screen[nid]
    if x.mean() < .015 or x.mean() > .985: continue
    features.append((nid,0))
    if kind != 'NOT': features.append((nid,1))

# Fit positive conditional action bits with seeded greedy coordinate descent.
# Sparse stumps and simple shared AND/OR predicates can be explored as source
# expressions; here focus on retained direct semantic stumps first.
def compensate(ds,max_bits=3):
    best=(proxy(ds,[])[0],[])
    candidate_cols=range(3,12)
    for _ in range(min(max_bits,8)):
        if not check(): break
        variants=[]
        for c in candidate_cols:
            weight=1<<c
            for nid,neg in features:
                x=1-obs_screen[nid] if neg else obs_screen[nid]
                if x.mean()*(weight)>max(512,2*sum(np.mean(slot_array[s]) for s in ds)): continue
                variants.append((c,nid,neg))
        # Approximate vectorized nearest-weight error order before exact-rounding
        current=proxy(ds,best[1])[3]
        target=-current
        rank=sorted(variants,key=lambda action: float(np.mean((target-(1<<action[0])*(1-obs_screen[action[1]].astype(np.int64) if action[2] else obs_screen[action[1]].astype(np.int64)))**2)))[:45]
        improved=[]
        for action in rank:
            if action in best[1]: continue
            mse,_,_,_=proxy(ds,best[1]+[action])
            improved.append((mse+.000008*(len(best[1])+1),action))
        if not improved: break
        score,action=min(improved)
        if score >= best[0]-.000003: break
        best=(proxy(ds,best[1]+[action])[0],best[1]+[action])
    return best

# Progressive seeded beams, contiguous patterns, bias-ranked and sparse
# weighted sets, repeated-node groups and randomized restart / backward moves.
seeds=[]
ranked=[s for _,s,_ in ranking]
for width in (1,2,3,4,6,8,12,16,20,24):
    seeds += [ranked[:width],ranked[2:2+width]]
    for lo in (2,3,4,5,6,7,8,9):
        group=[s for s in slots if lo<=s[0]<=min(10,lo+2)]
        seeds.append(group[:width])
    seeds.append(sorted(slots,key=lambda s:(s[0],s[1]))[:width])
    seeds.append(sorted(slots,key=lambda s:(-s[0],s[1]))[:width])
    seeds.append(rng.sample(slots,min(width,len(slots))))
by_node={}
for s in slots: by_node.setdefault(columns[s[0]][s[1]],[]).append(s)
for group in by_node.values():
    if len(group)>1: seeds.append(group[:24])
beam=[([],0.)]
for width in (1,2,3,4,6,8,12,16,20,24):
    if not check(): break
    successors=[]
    for ds,_ in beam:
        for s in ranked[:min(35,len(ranked))]:
            if s not in ds:
                new=tuple(sorted((ds+[s])[:width]))
                successors.append((proxy(new,[])[0]-.000006*len(new),new))
    beam=[(list(ds),v) for v,ds in sorted(successors)[:8]]
    seeds.extend(ds for ds,_ in beam)
for restart in range(40):
    if not check(): break
    ds=set(rng.sample(slots,rng.randint(2,min(24,len(slots)))))
    for step in range(25):
        if not check(): break
        old=proxy(ds,[])[0]-.000025*len(ds)
        s=rng.choice(slots)
        new=set(ds);new.symmetric_difference_update([s])
        if len(new)>24:continue
        val=proxy(new,[])[0]-.000025*len(new)
        if val<old: ds=new
    seeds.append(list(ds))

unique={tuple(sorted(set(ds))) for ds in seeds if ds and len(set(ds))<=24}
ranked_sets=[]
for ds in unique:
    if not check(): break
    mse,bias,change,_=proxy(ds,[])
    # cost reward, residual bias, boundary-sensitive MSE, slot count
    score=mse-.000020*len(ds)+.0000003*abs(bias)
    ranked_sets.append((score,ds))
ranked_sets.sort()
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':1038,'evm_db':-58.34955620145295,'partial_product_count':100},'total_sets_ranked':len(ranked_sets),'trials':[],'chosen':None}
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
population=[r['objectives'] for r in archive['records']]

def nondominated(cost,evm,pp):
    return not any(all(x<=y+1e-9 for x,y in zip(p,(cost,evm,pp))) for p in population)

# Generate readable source by adding explicit deletions and compensation right
# before original _product_columns returns. All other stages remain byte-identical.
original=(HERE/'parent.py').read_text()
assert original.count('        return all_columns')==1

def source(ds,actions):
    snippet='        # Original pre-compression (column, position) slots; delete backwards.\n'
    snippet+='        deletions = '+repr(tuple(sorted(ds,reverse=True)))+'\n'
    snippet+='        for column, position in deletions:\n            del all_columns[column][position]\n'
    snippet+='        # Explicit local compensation; reused retained pre-compression nodes.\n'
    # Node identifiers are not stable once deleted nodes become unreachable? IDs
    # remain stable because parent constructs all slots prior to mutation.
    for c,nid,neg in actions:
        snippet+=f'        all_columns[{c}].append('+('self._not(' if neg else '')+f'{"all_columns"}[{c}][0]'+(')' if neg else '')+')\n' if False else f'        all_columns[{c}].append('+('self._not(' if neg else '')+f'{"observation_nodes"}[{nid}]'+(')' if neg else '')+')\n'
    # A semantic observation can be identified by original column/position
    # only when it remains retained. Instead, parent node ID can be used via
    # original column snapshot; never index self.nodes as a surrogate signal.
    snippet=snippet.replace('observation_nodes', 'original_nodes')
    snippet=snippet.replace('        # Original pre-compression', '        original_nodes = {node: node for bucket in all_columns for node in bucket}\n        # Original pre-compression')
    return original.replace('        return all_columns',snippet+'        return all_columns')

# Direct observations must remain live after deletion; source stores original
# node integers from the contemporaneous construction, not gate replay.
seen=set()
for score,ds in ranked_sets:
    if not check() or len(manifest['trials'])>=80:break
    if ds in seen:continue
    seen.add(ds)
    _,actions=compensate(ds, min(3,max(1,len(ds)//3)))
    # Prevent compensation observations that come solely from deleted slots.
    remaining_nodes={columns[c][p] for c in range(len(columns)) for p in range(len(columns[c])) if (c,p) not in ds}
    actions=[a for a in actions if a[1] in remaining_nodes or a[1] in parent.input_ids]
    trial_id=len(manifest['trials'])
    tdir=HERE/f'trial_{trial_id:03d}'
    tdir.mkdir(exist_ok=True)
    path=tdir/'candidate.py'
    path.write_text(source(ds,actions))
    try:
        sp=importlib.util.spec_from_file_location(f'trial_{trial_id}',path)
        mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
        circ=mod.build_circuit();circ.validate()
        cost=float(circ.gatecost().total);pp=circ.partial_product_count
        raw=signals(circ,workload[indices['screen']],[])[1]
        err=truth-np.floor(raw/128+.5)
        mse=float(np.mean(err*err))
        evm=10*math.log10(mse/denominator)
        entry={'id':trial_id,'deletions':ds,'observations':[(a[1],a[2]) for a in actions],'compensation':actions,'proxy_score':score,'screen_evm_db':evm,'gate_cost':cost,'partial_product_count':pp}
        if evm < -57.53 and nondominated(cost,evm,pp) and check():
            large=workload[indices['validation']]
            ref=(large[:,0].astype(np.int64)*large[:,1]+large[:,2].astype(np.int64)*large[:,3])/128.
            r=signals(circ,large,[])[1]
            entry['validation_evm_db']=float(10*math.log10(np.mean((ref-np.floor(r/128+.5))**2)/np.mean(ref**2)))
        manifest['trials'].append(entry)
        (tdir/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
    except Exception as exc:
        manifest['trials'].append({'id':trial_id,'deletions':ds,'exception':repr(exc)})
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('trial',trial_id,'removed',len(ds),'comp',len(actions),'result',manifest['trials'][-1].get('screen_evm_db'), 'remaining',round(remaining()),flush=True)
print('SEARCH_DONE',len(manifest['trials']), 'remaining',remaining(),flush=True)
