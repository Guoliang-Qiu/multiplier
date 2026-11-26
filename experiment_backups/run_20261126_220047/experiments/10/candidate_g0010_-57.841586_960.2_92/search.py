"""Deterministic wide partial-product deletion search; fixed external workload only.

The persisted monotonic deadline is never restarted. All candidate constructions leave
parent compression and output methods byte-for-byte unchanged. Proxy is advisory only.
"""
import importlib.util
import json
import pathlib
import random
import subprocess
import sys
import time
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARENT = HERE / 'parent.py'
DEADLINE = json.loads((HERE / 'deadline.json').read_text())['deadline']
STIMULUS = ROOT / 'stimulus.npy'
SEED = 1005
rng = random.Random(SEED)
source = PARENT.read_text()
start_method = source.index('    def _product_columns(self, a, b, c, d, zero, one):')
end_method = source.index('\ndef build_circuit():', start_method)

spec = importlib.util.spec_from_file_location('parent_search', PARENT)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
class Capture(module.Candidate):
    def _compress_columns(self):
        self.original_columns = [list(col) for col in self._columns]
        super()._compress_columns()

parent = Capture()._build_circuit()
cols = parent.original_columns
samples = np.load(STIMULUS, allow_pickle=False)
small = samples[np.linspace(0, len(samples)-1, 2048, dtype=int)]
large = samples[np.linspace(0, len(samples)-1, 16384, dtype=int)]

# Evaluate exactly the semantic nodes in the original uncompressed column layout.
def semantic_values(data):
    vals = [None] * len(parent.nodes)
    vals[parent._zero] = np.zeros(len(data), dtype=np.uint8)
    vals[parent._one] = np.ones(len(data), dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):
            vals[parent.input_ids[bus*9+bit]] = ((data[:, bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(parent.nodes):
        if vals[i] is not None:
            continue
        ins = [vals[x] for x in node.inputs]
        if node.kind == 'AND': vals[i] = ins[0] & ins[1]
        elif node.kind == 'OR': vals[i] = ins[0] | ins[1]
        elif node.kind == 'XOR': vals[i] = ins[0] ^ ins[1]
        elif node.kind == 'NOT': vals[i] = 1 ^ ins[0]
        elif node.kind == 'MUX_XOR': vals[i] = ins[4] ^ ((ins[0] & ins[1]) | (ins[2] & ins[3]))
        else: raise ValueError(node.kind)
    return vals

slots = [(k, j) for k in range(4, 11) for j in range(len(cols[k]))
         if cols[k][j] not in (parent._zero, parent._one)]
values = semantic_values(small)
weighted = {(k,j): values[cols[k][j]].astype(np.int32) * (1 << k)
            for k,j in slots}
ref = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(float)/128
raw = np.asarray(parent.simulate_many(small.tolist()), dtype=np.int64)
base_err = (np.floor(raw/128+0.5)-ref)
# Reachability cones estimate structural opportunity; shared cones reduce benefit.
def cone(n):
    todo = [n]; seen = set()
    while todo:
        x = todo.pop()
        if x in seen: continue
        seen.add(x)
        todo.extend(parent.nodes[x].inputs)
    return {x for x in seen if parent.nodes[x].kind in ('AND','OR','XOR','MUX_XOR')}
cones = {slot: cone(cols[slot[0]][slot[1]]) for slot in slots}

# Compact retained observations: original slot nodes only, sharing existing cones.
observations = sorted(slots, key=lambda s: (s[0], s[1]))

def action(delset):
    """Search constant and one retained observation, including its complement.

    Directly minimize predicted rounded error and penalize extra slots/fanin.
    Two additional weighted compensation bits may be repeated or nonconsecutive.
    """
    residual = sum((weighted[s] for s in delset), np.zeros(len(small),dtype=np.int32))
    best = (float('inf'), ())
    actions = [((), np.zeros(len(small), dtype=np.int32), 0)]
    for k in range(4, 11):
        actions.append((((k, 'one', None),), np.full(len(small),1<<k,dtype=np.int32), 0))
        for obs in observations:
            if obs in delset or obs[0] > 9: continue
            v = values[cols[obs[0]][obs[1]]].astype(np.int32)
            actions.append((((k, 'slot', obs),), v*(1<<k), 1))
            actions.append((((k, 'not', obs),), (1-v)*(1<<k), 2))
    def measure(bits, correction, complexity):
        approx = raw - residual + correction
        errs = np.floor(approx/128+0.5)-ref
        # Bias, variance and boundary crossings appear in rounded MSE.
        return float(np.mean(errs*errs)) + 0.000045*len(bits)+0.000035*complexity
    for bits, correction, complexity in actions:
        score = measure(bits, correction, complexity)
        if score < best[0]: best = (score,bits)
    # Coordinate-descent second constant or shared node action where warranted.
    for k in range(4, 11):
        candidate = best[1] + ((k,'one',None),)
        correction = np.zeros(len(small),dtype=np.int32)
        for col, typ, obs in candidate:
            correction += (1 << col) * (1 if typ=='one' else
                           values[cols[obs[0]][obs[1]]].astype(np.int32) if typ=='slot' else
                           1-values[cols[obs[0]][obs[1]]].astype(np.int32))
        score = measure(candidate, correction, 1)
        if score < best[0]: best = (score,candidate)
    return best

cache = {}
def score_set(ss):
    ss = tuple(sorted(ss))
    if ss not in cache:
        a,b = action(ss)
        shared = set().union(*(cones[s] for s in ss))
        # Penalize expensive residuals, reward unique cone savings and slots.
        proxy = a - 0.000032 * len(shared) - 0.000065 * len(ss)
        cache[ss] = (proxy, a, b)
    return cache[ss]

# Progressive greedy, beam diversification, seeded random-restart hill climbing.
ranked = []
seen = set()
def register(ss):
    ss = tuple(sorted(set(ss)))
    if not ss or len(ss)>24 or ss in seen: return
    seen.add(ss)
    ranked.append((score_set(ss)[0],ss))
for s in slots: register([s])
for k in range(4, 11):
    group = [s for s in slots if s[0]==k]
    for n in (2,3,4,6,8): register(group[:n]); register(group[-n:])
for n in (2,4,8,12,16,20,24):
    register(sorted(slots, key=lambda s: (s[0],s[1]))[:n])
    register(sorted(slots, key=lambda s: (s[0],s[1]))[-n:])
    register(rng.sample(slots,min(n,len(slots))))
for node in set(cols[k][j] for k,j in slots):
    group = [s for s in slots if cols[s[0]][s[1]]==node]
    if len(group)>1: register(group)
beam = [s for _,s in sorted(ranked)[:7]]
for depth in range(2,25):
    if time.monotonic() >= DEADLINE: break
    nxt=[]
    for ss in beam:
        for s in rng.sample(slots,min(12,len(slots))):
            if s not in ss:
                candidate=tuple(sorted(ss+(s,)))
                register(candidate)
                nxt.append((score_set(candidate)[0],candidate))
        if len(ss)>2: register(ss[:-1]) # backward deletion
    beam=[s for _,s in sorted(set(nxt))[:7]]
    if not beam: break
for restart in range(15):
    if time.monotonic() >= DEADLINE: break
    ss = tuple(sorted(rng.sample(slots,rng.randrange(2,min(18,len(slots))))))
    for iteration in range(12):
        if time.monotonic() >= DEADLINE: break
        register(ss)
        swaps=[]
        for _ in range(5):
            trial=set(ss)
            if trial and rng.random()<0.6: trial.remove(rng.choice(list(sorted(trial))))
            if len(trial)<24: trial.add(rng.choice(slots))
            register(trial)
            swaps.append((score_set(trial)[0],tuple(sorted(trial))))
        if swaps: ss=min(swaps)[1]

# Experiment-only serialization; never copied into standalone candidate.
def render(ss, comp):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted slots and compensate locally before compression."""',
           '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    # Capture retained observation nodes before deleting, by original positions.
    for index, obs in enumerate(sorted({x[2] for x in comp if x[2] is not None})):
        lines.append(f'        obs_{index} = columns[{obs[0]}][{obs[1]}]')
    obsmap={obs:i for i,obs in enumerate(sorted({x[2] for x in comp if x[2] is not None}))}
    for k,j in sorted(ss,reverse=True): lines.append(f'        del columns[{k}][{j}]')
    for k,typ,obs in comp:
        expr='one' if typ=='one' else f'obs_{obsmap[obs]}' if typ=='slot' else f'self._not(obs_{obsmap[obs]})'
        lines.append(f'        columns[{k}].append({expr})')
    lines.append('        return columns')
    return source[:start_method]+'\n'.join(lines)+'\n'+source[end_method:]

archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
population = [r['objectives'] for r in archive['records']]
# Include all current generation's previously evaluated population when available.
for path in sorted((ROOT/'generations').glob('[0-9]*/*.json')):
    if path.name in ('summary.json','prompts.json'): continue
    try:
        dat=json.loads(path.read_text())
        if 'objectives' in dat: population.append(dat['objectives'])
    except (ValueError,KeyError): pass

def nondominated(cost,evm,count):
    return not any(x[0]<=cost+1e-8 and x[1]<=evm+1e-8 and x[2]<=count
                   and (x[0]<cost-1e-8 or x[1]<evm-1e-8 or x[2]<count) for x in population)

manifest={'seed':SEED,'budget_start':json.loads((HERE/'deadline.json').read_text())['start'],
          'deadline':DEADLINE,'parent':{'gate_cost':960.2,'evm_db':-57.84158629896105,'partial_product_count':92},
          'original_columns':[[{'position':j,'node':int(node),'kind':parent.nodes[node].kind}
                              for j,node in enumerate(column)] for column in cols],
          'stimulus':str(STIMULUS),'population_objectives':population,'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
# Prioritize diverse widths, not only one locally best proxy.
by_width={}
for proxy,ss in sorted(ranked):
    width=min(24, len(ss))
    by_width.setdefault(width,[]).append((proxy,ss))
order=[]
for width in (1,2,3,4,5,6,8,10,12,16,20,24):
    order.extend(by_width.get(width,[])[:3])
order += sorted(ranked)[:35]
order=list(dict((ss,(p,ss)) for p,ss in order).values())
order.sort(key=lambda item:(len(item[1]),item[0]))

best=None
for proxy,ss in order:
    if len(manifest['trials'])>=80 or time.monotonic()+45>=DEADLINE: break
    _,approx,comp=score_set(ss)
    idx=len(manifest['trials'])
    trial=HERE/f'trial_{idx:03d}'
    trial.mkdir(exist_ok=True)
    path=trial/'candidate.py'
    path.write_text(render(ss,comp))
    rec={'index':idx,'deletions':ss,'compensation':comp,'observations':sorted({x[2] for x in comp if x[2] is not None}),
         'proxy_score':proxy,'predicted_rounding_mse':approx,'source':str(path)}
    try:
        circuit_spec=importlib.util.spec_from_file_location(f'trial_{idx}',path)
        m=importlib.util.module_from_spec(circuit_spec)
        sys.modules[circuit_spec.name]=m
        circuit_spec.loader.exec_module(m)
        circuit=m.build_circuit(); circuit.validate()
        cost=circuit.gatecost().total
        count=circuit.partial_product_count
        rec.update(gate_cost=cost,partial_product_count=count)
        if cost>=960.2 and count>=92:
            rec['stage']='cost_skip'
        else:
            for name,data in (('screen',small),('validate',large)):
                if time.monotonic()+30>=DEADLINE: break
                v=data[:,0]*data[:,1]+data[:,2]*data[:,3]
                rr=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
                errors=np.floor(rr/128+0.5)-v/128
                evm=float(20*np.log10(np.linalg.norm(errors)/np.linalg.norm(v/128)))
                rec[name+'_evm_db']=evm
                if evm>=-57.58: break
            rec['stage']='validated' if 'validate_evm_db' in rec else 'screened'
            if rec.get('validate_evm_db',0)<-57.60 and nondominated(cost,rec['validate_evm_db'],count):
                if best is None or (cost, count, rec['validate_evm_db']) < (best['gate_cost'],best['partial_product_count'],best['validate_evm_db']):
                    best=rec.copy()
    except Exception as exc:
        rec.update(stage='error',error=repr(exc))
    manifest['trials'].append(rec)
    manifest['best_screened']=best
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"trial {idx}: {len(ss)} removed, {cost if 'gate_cost' in rec else '?'} cost, {rec.get('validate_evm_db',rec.get('screen_evm_db','-'))} dB, {rec['stage']}",flush=True)
manifest['search_finished_monotonic']=time.monotonic()
manifest['best_screened']=best
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('BEST',json.dumps(best),flush=True)
