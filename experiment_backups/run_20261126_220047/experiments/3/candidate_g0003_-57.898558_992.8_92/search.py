"""Seeded, deadline-bound partial-product deletion/compensation experiment."""
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

sys.path.insert(0, '/home/guoliang/open_question_solver')

start = time.monotonic()
deadline = start + 30 * 60
root = Path('/home/guoliang/multiplier')
exp = root / 'experiments/3/candidate_g0003_0003'
parent_file = exp / 'parent.py'
source = parent_file.read_text()
head, rest = source.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
body, foot = rest.split('\ndef build_circuit():', 1)
spec = importlib.util.spec_from_file_location('frozen_parent', parent_file)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parent = module.Candidate()
a, b, c, d, zero, one = parent.setup()
columns = parent._product_columns(a, b, c, d, zero, one)
assert sum(map(len, columns)) == 92
stim = np.load(root / 'stimulus.npy', mmap_mode='r')
small = np.asarray(stim[::128]); large = np.asarray(stim[::16])


def simulate(circuit, batch, requested=()):
    n = len(batch)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[bus*9+bit]] = ((batch[:,bus] >> bit)&1).astype(np.uint8)
    z = np.zeros(n,dtype=np.uint8); o = np.ones(n,dtype=np.uint8)
    for i,node in enumerate(circuit.nodes):
        if values[i] is not None: continue
        k = node.kind
        if k == 'ZERO': values[i] = z
        elif k == 'ONE': values[i] = o
        elif k == 'NOT': values[i] = 1-values[node.inputs[0]]
        else:
            v = [values[j] for j in node.inputs]
            if k == 'AND': values[i] = v[0]&v[1]
            elif k == 'OR': values[i] = v[0]|v[1]
            elif k == 'XOR': values[i] = v[0]^v[1]
            elif k == 'MUX_XOR': values[i] = v[4]^((v[0]&v[1])|(v[2]&v[3]))
            else: raise ValueError(k)
    raw = np.zeros(n,dtype=np.int64)
    for bit,node in enumerate(circuit.output_ids): raw += values[node].astype(np.int64) << bit
    raw -= ((raw & (1<<18)) != 0).astype(np.int64) << 19
    return raw, {s:values[columns[s[0]][s[1]]] for s in requested}

parent = module.build_circuit()
slots = [(col,i) for col in range(3,11) for i,node in enumerate(columns[col]) if node not in (zero,one)]
raw, signals = simulate(parent,small,slots)
reference = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128
reference_large = (large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64)/128
weights = {s: (1<<s[0])*signals[s].astype(np.int64) for s in slots}
ranked = sorted(slots,key=lambda s:(abs(weights[s].mean())+.4*weights[s].std(),s[0]))
rng = random.Random(20260303)
manifest = {'seed':20260303,'budget_seconds':1800,'start_monotonic':start,
            'parent':{'cost':992.8,'evm_db':-57.898557989441954,'slots':92},
            'original_columns':[[int(n) for n in bucket] for bucket in columns], 'trials':[]}


def loss(delta):
    e = reference-np.floor((raw+delta)/128+.5)
    return float(np.mean(e*e))


def compensation(deleted,delta):
    retained = [s for s in slots if s not in deleted]
    retained.sort(key=lambda s: (abs(s[0]-6), s[0],s[1]))
    pool = [(('one',),np.ones(len(small),dtype=np.int64))]
    pool += [(('slot',*s),signals[s].astype(np.int64)) for s in retained[:42]]
    inputs = [(('input',bus,bit),((small[:,bus]>>bit)&1).astype(np.int64)) for bus in range(4) for bit in range(4)]
    pool += inputs
    for i in range(10):
        for j in range(i+1,10):
            pool.append((('and',inputs[i][0],inputs[j][0]),inputs[i][1]&inputs[j][1]))
            pool.append((('xor',inputs[i][0],inputs[j][0]),inputs[i][1]^inputs[j][1]))
    actions=[]; current=delta.copy(); best=loss(current)
    for _ in range(min(8,max(2,len(deleted)//2))):
        if time.monotonic()>=deadline: break
        option=None
        for col in range(4,11):
            for expr,bits in pool:
                candidate=current+(1<<col)*bits
                value=loss(candidate)+.00002*(len(actions)+1)+(.00004 if expr[0] in ('and','xor') else 0)
                if option is None or value<option[0]: option=(value,col,expr,candidate)
        if option is None or option[0]>=best-.00001: break
        best,col,expr,current=option
        actions.append((col,expr))
    return best,actions


def expression(expr):
    if expr[0]=='one': return 'one'
    if expr[0]=='slot': return 'saved[%d][%d]'%(expr[1],expr[2])
    if expr[0]=='input': return '(a, b, c, d)[%d][%d]'%(expr[1],expr[2])
    return 'self._%s(%s, %s)'%(expr[0],expression(expr[1]),expression(expr[2]))


def emit(deleted,actions,path):
    lines=['        saved = [bucket[:] for bucket in columns]',
           '        # Original pre-compression positions; delete high positions first.']
    lines += [f'        del columns[{col}][{pos}]' for col,pos in sorted(deleted,reverse=True)]
    lines += [f'        columns[{col}].append({expression(expr)})' for col,expr in actions]
    lines += ['        return columns']
    method='    def _product_columns(self, a, b, c, d, zero, one):'+body
    assert method.count('        return columns')==1
    path.write_text(head+method.replace('        return columns','\n'.join(lines))+'\ndef build_circuit():'+foot)


def evm(result,ref):
    err=ref-np.floor(result/128+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))

seen=set(); finalists=[]

def trial(deleted):
    if time.monotonic()>=deadline or len(manifest['trials'])>=80: return False
    deleted=tuple(sorted(set(deleted)))
    if not deleted or len(deleted)>24 or deleted in seen: return False
    seen.add(deleted)
    delta=-sum((weights[s] for s in deleted),np.zeros(len(small),dtype=np.int64))
    initial=loss(delta)
    proxy,actions=compensation(deleted,delta)
    if time.monotonic()>=deadline: return False
    index=len(manifest['trials']); path=exp/'trials'/f'trial_{index:03}.py'
    emit(deleted,actions,path)
    spec=importlib.util.spec_from_file_location(f'trial_{index}',path)
    mod=importlib.util.module_from_spec(spec)
    record={'path':str(path),'deleted':deleted,'compensation':actions,'proxy_initial_mse':initial,'proxy_compensated_mse':proxy}
    try:
        spec.loader.exec_module(mod)
        circuit=mod.build_circuit()
        r,_=simulate(circuit,small)
        record.update(screen_evm_db=evm(r,reference),cost=float(circuit.gatecost().total),slots=circuit.partial_product_count)
        if time.monotonic()<deadline and record['screen_evm_db'] < -57.62 and record['cost']<992.8:
            r,_=simulate(circuit,large)
            record['validation_evm_db']=evm(r,reference_large)
            if record['validation_evm_db'] < -57.62: finalists.append(record)
    except Exception as error: record['error']=repr(error)
    manifest['trials'].append(record)
    print(index,deleted,record.get('cost'),record.get('screen_evm_db'),record.get('error'),flush=True)
    return True

# Progressive contiguous, alternating, bias-ranked, sparse, repeated-node and random-restart sets.
seeds=[ranked[:k] for k in (1,2,3,4,6,8,10,12,16,20,24)]
seeds += [slots[i:i+k] for i in (0,3,8,15,25) for k in (3,6,10,16,24)]
seeds += [sorted(slots,key=lambda s:(s[0],s[1]%2))[:k] for k in (8,16,24)]
seeds += [sorted(slots,key=lambda s:(s[0],-s[1]))[:k] for k in (8,16,24)]
for seed in seeds:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80: break
    trial(seed)
while time.monotonic()<deadline and len(manifest['trials'])<80:
    beam=sorted((r for r in manifest['trials'] if 'cost' in r),key=lambda r:
                r.get('validation_evm_db',r['screen_evm_db'])+.006*(r['cost']-992.8)+.012*(r['slots']-92))[:12]
    if not beam: break
    chosen=list(map(tuple,rng.choice(beam)['deleted']))
    if rng.random()<.4 and len(chosen)>1: chosen.pop(rng.randrange(len(chosen)))
    else:
        remaining=[s for s in slots if s not in chosen]
        if not remaining: break
        chosen.append(rng.choice(remaining if rng.random()<.5 else ranked[:32]))
    trial(chosen)
manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['shortlisted']=sorted(finalists,key=lambda r:(r['cost'],r['slots'],r['validation_evm_db']))[:8]
(exp/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'trials':len(manifest['trials']),'elapsed':manifest['search_elapsed_seconds'],'shortlisted':manifest['shortlisted']},default=str))
