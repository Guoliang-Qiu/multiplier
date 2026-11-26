"""Deterministic, deadline-persisted wide partial-product search.

Only configured stimulus.npy is used. Slot pairs refer to the frozen parent's
pre-compression layout; deletions run in reverse position order per column.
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
WORK = HERE.parents[2]
sys.path.insert(0, str(WORK.parent / 'open_question_solver'))
sys.path.insert(0, str(WORK))
DEADLINE_FILE = HERE / 'deadline.json'
if DEADLINE_FILE.exists():
    BUDGET = json.loads(DEADLINE_FILE.read_text())
else:
    start = time.monotonic()
    BUDGET = {'start': start, 'deadline': start + 30 * 60,
              'wall_start': time.time(), 'seed': 120003}
    DEADLINE_FILE.write_text(json.dumps(BUDGET, indent=2) + '\n')

def time_left():
    return BUDGET['deadline'] - time.monotonic()

PARENT = (HERE / 'parent.py').read_text()
assert PARENT.count('        return cols\n\n    def _compress_columns') == 1
SPEC = importlib.util.spec_from_file_location('parent_candidate', HERE / 'parent.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

class Capture(module.Candidate):
    def _compress_columns(self):
        self.original_columns = [list(c) for c in self._columns]
        super()._compress_columns()

parent = Capture()._build_circuit()
slots = [(col, pos, node) for col, bucket in enumerate(parent.original_columns)
         if col <= 10 for pos, node in enumerate(bucket) if node not in (parent._zero, parent._one)]
assert sum(map(len, parent.original_columns)) == parent.partial_product_count
rng = random.Random(BUDGET['seed'])
samples = np.load(WORK / 'stimulus.npy', allow_pickle=False)
small = samples[::257][:4096]
medium = samples[::43][:24576]

# Vectorized semantic simulation is only a deterministic heuristic and validation
# screen. Full final scores always come from standalone gate_cost.py/eval.py.
def simulate_nodes(circuit, data, needed=None):
    width = len(data)
    vals = [None] * len(circuit.nodes)
    vals[circuit._zero] = np.zeros(width, dtype=np.uint8)
    vals[circuit._one] = np.ones(width, dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):
            vals[circuit.input_ids[bus*9+bit]] = ((data[:,bus] >> bit) & 1).astype(np.uint8)
    for i, node in enumerate(circuit.nodes):
        if vals[i] is not None:
            continue
        k = node.kind
        v = [vals[x] for x in node.inputs]
        if k == 'AND': vals[i] = v[0] & v[1]
        elif k == 'OR': vals[i] = v[0] | v[1]
        elif k == 'XOR': vals[i] = v[0] ^ v[1]
        elif k == 'NOT': vals[i] = 1 ^ v[0]
        elif k == 'MUX_XOR': vals[i] = v[4] ^ ((v[0]&v[1])|(v[2]&v[3]))
        else: raise ValueError((i,k))
    raw = np.zeros(width, dtype=np.int64)
    for bit, i in enumerate(circuit.output_ids):
        raw += vals[i].astype(np.int64) << bit
    raw -= ((raw >> 18) & 1) << 19
    return raw, vals

reference = ((small[:,0].astype(np.int64)*small[:,1] +
             small[:,2].astype(np.int64)*small[:,3]).astype(np.float64)/128)
raw_parent, values = simulate_nodes(parent, small)
parent_round = np.floor(raw_parent / 128 + .5)
parent_mse = np.mean((reference - parent_round)**2)
slot_values = { (col,pos): values[node].astype(np.float64) for col,pos,node in slots }
slot_keys = list(slot_values)
slot_means = {key: float(slot_values[key].mean()) for key in slot_keys}
# Evaluation of predicted *rounded* output captures boundary crossings; nonlinear
# carry behavior is always checked on the actually constructed candidate later.
base_raw = raw_parent.astype(np.float64)
for col,pos,node in slots:
    print('slot',col,pos,'node',node,'mean',round(slot_means[(col,pos)],4),
          'shared',sum(node == x for _,_,x in slots), flush=True)

# Candidate observation vocabulary: retained original column nodes (not inputs
# copied from outputs), constants, and a compact set of upstream selector bits.
observation_keys = sorted(slot_keys, key=lambda key:
                          (abs(slot_means[key]-.5), -key[0], key[1]))[:30]

def predicted(deletions, actions):
    x = base_raw.copy()
    for key in deletions:
        x -= (1 << key[0]) * slot_values[key]
    for col, feature, negate in actions:
        x += (1 << col) * (1-slot_values[feature] if negate else slot_values[feature]) if feature else (1 << col)
    return x

def error(x):
    return float(np.mean((reference - np.floor(x/128+.5))**2))

def compensation(deletions):
    """Greedy coordinate decision-stump/constant action search, <=8 bits."""
    raw = predicted(deletions, ())
    best = error(raw)
    actions = []
    retained = [key for key in observation_keys if key not in deletions]
    choices = [(col,None,False) for col in range(4,11)]
    choices += [(col,key,neg) for col in range(4,11) for key in retained for neg in (False,True)]
    for _ in range(8):
        if time_left() < 100: break
        scored = []
        for col,key,neg in choices:
            if (col,key,neg) in actions: continue
            v = (1-slot_values[key] if neg else slot_values[key]) if key else 1
            mse = error(raw+(1<<col)*v)
            # Treat observation complexity and unnecessary compensation as cost.
            penalty = .00000035*(len(actions)+1) + (.0000003 if key else 0)
            scored.append((mse+penalty,col,key,neg,mse))
        if not scored: break
        score,col,key,neg,mse = min(scored, key=lambda z: (z[0],z[1],str(z[2]),z[3]))
        if mse >= best-0.0000002: break
        actions.append((col,key,neg))
        raw += (1<<col)*((1-slot_values[key] if neg else slot_values[key]) if key else 1)
        best = mse
    return actions, best

def render(deletions, actions):
    instructions = '        # Explicit deletions of frozen pre-compression original slots.\n'
    for col in sorted(set(k[0] for k in deletions)):
        for _,pos in sorted((k for k in deletions if k[0] == col),key=lambda k:-k[1]):
            instructions += f'        del cols[{col}][{pos}]\n'
    for col, feature, neg in actions:
        if feature is None: expression = 'one'
        elif neg: expression = f'self._not(observations[{feature!r}])'
        else: expression = f'observations[{feature!r}]'
        instructions += f'        cols[{col}].append({expression})\n'
    obs = {key for _,key,_ in actions if key is not None}
    if obs:
        instructions = '        observations = {' + ', '.join(f'{key!r}: cols[{key[0]}][{key[1]}]' for key in sorted(obs)) + '}\n' + instructions
    return PARENT.replace('        return cols\n\n    def _compress_columns', instructions + '        return cols\n\n    def _compress_columns')

def trial(deletions, index, label):
    if time_left() < 125: return None
    actions, proxy_mse = compensation(deletions)
    path = HERE / f'trial_{index:03d}'
    path.mkdir(exist_ok=True)
    src = path / 'candidate.py'
    src.write_text(render(deletions, actions))
    try:
        spec = importlib.util.spec_from_file_location(f'trial_{index}',src)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        circuit = mod.build_circuit()
        circuit.validate()
        cost = circuit.gatecost().total
        raw, _ = simulate_nodes(circuit, small)
        mse = error(raw)
        valid_ref = (medium[:,0].astype(np.int64)*medium[:,1]+medium[:,2].astype(np.int64)*medium[:,3])/128
        if mse < parent_mse * 1.12 or len(deletions) >= 8:
            med_raw,_ = simulate_nodes(circuit,medium)
            med_mse = float(np.mean((valid_ref - np.floor(med_raw/128+.5))**2))
        else: med_mse = None
        entry = {'trial':index,'pattern':label,'deletions':sorted(deletions),'actions':actions,
                 'proxy_mse':proxy_mse,'screen_mse':mse,'validation_mse':med_mse,
                 'cost':cost,'partial_product_count':circuit.partial_product_count,
                 'source':str(src),'seed':BUDGET['seed'],'remaining':time_left()}
    except Exception as exc:
        entry = {'trial':index,'pattern':label,'deletions':sorted(deletions),'actions':actions,
                 'error':repr(exc),'source':str(src)}
    (path/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
    with (HERE/'manifest.jsonl').open('a') as f: f.write(json.dumps(entry)+'\n')
    print('TRIAL',json.dumps(entry),flush=True)
    return entry

def main():
    print('budget',BUDGET,'remaining',time_left(),'slots',len(slots),
          'parent_mse',parent_mse,flush=True)
    (HERE/'original_columns.json').write_text(json.dumps([
        [{'position':p,'node':node,'kind':parent.nodes[node].kind} for p,node in enumerate(bucket)]
        for bucket in parent.original_columns],indent=2)+'\n')
    # proxy integrates weighted bias/variance and exact quantization-boundary
    # crossings; shared-node occurrence improves estimated cone-removal savings.
    ranked = []
    for key in slot_keys:
        x = predicted([key],())
        loss = error(x)-parent_mse
        col,pos = key
        node = parent.original_columns[col][pos]
        shared = sum(n==node for _,_,n in slots)
        ranked.append((loss - .0000001 * shared, key))
    ranked.sort()
    seeds = []
    for scale in (1,2,3,4,6,8,10,12,16,20,24):
        seeds.append((f'proxy_{scale}',tuple(key for _,key in ranked[:scale])))
        seeds.append((f'low_{scale}',tuple(slot_keys[:scale])))
        seeds.append((f'sparse_{scale}',tuple(key for _,key in ranked[::max(1,len(ranked)//scale)][:scale])))
        bias = sorted(slot_keys,key=lambda k: (abs(slot_means[k]-.5), k[0]))
        seeds.append((f'bias_{scale}',tuple(bias[:scale])))
    for col in range(4,11):
        keys = [key for key in slot_keys if key[0] == col]
        seeds.append((f'column_{col}',tuple(keys[:min(len(keys),8)])))
    for i in range(15):
        amount=(3,5,8,12,16,20,24)[i%7]
        keys=rng.sample(slot_keys,min(amount,len(slot_keys)))
        seeds.append((f'restart_{i}',tuple(keys)))
    seen = set(); results=[]
    for label, keys in seeds:
        if time_left()<125 or len(results)>=80: break
        keys=tuple(sorted(set(keys)))
        if not keys or keys in seen or len(keys)>24: continue
        seen.add(keys)
        entry=trial(keys,len(results),label)
        if entry is None: break
        results.append(entry)
    (HERE/'search_summary.json').write_text(json.dumps({'budget':BUDGET,
        'remaining':time_left(),'trials':len(results),'parent_mse':parent_mse,
        'shortlist':sorted((r for r in results if 'validation_mse' in r and r['validation_mse'] is not None),
          key=lambda r:(r['validation_mse'],r['cost']))[:12]},indent=2)+'\n')

if __name__ == '__main__': main()
