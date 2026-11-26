"""Structure-selected deletions with cost-regularized conditional compensation.

Training is external to the circuit. Delivered sources contain static gates only.
No completed graph is rewritten. Limits: 80 constructions, 30 minutes.
"""
from pathlib import Path
import json
import sys
import time
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import gate_cost
OUT = Path(__file__).resolve().parent / 'heuristic_compensation'
OUT.mkdir(exist_ok=True)
START = time.monotonic()
samples = np.load(ROOT / 'stimulus.npy')
rng = np.random.default_rng(20261127)
indices = rng.permutation(len(samples))[:65536]
train, valid = samples[indices[:32768]], samples[indices[32768:]]

def values(circuit, data):
    result = []
    ports = {n: i for i, n in enumerate(circuit.input_ids)}
    for i, node in enumerate(circuit.nodes):
        k = node.kind
        if i in ports:
            p = ports[i]
            v = ((data[:, p // 9] >> (p % 9)) & 1).astype(bool)
        elif k in ('ZERO', 'ONE'):
            v = np.full(len(data), k == 'ONE', dtype=bool)
        else:
            a = [result[j] for j in node.inputs]
            if k == 'AND': v = a[0] & a[1]
            elif k == 'OR': v = a[0] | a[1]
            elif k == 'NOT': v = ~a[0]
            elif k == 'XOR': v = a[0] ^ a[1]
            elif k == 'MUX_XOR': v = a[4] ^ ((a[0] & a[1]) | (a[2] & a[3]))
            else: raise ValueError(k)
        result.append(v)
    return result

def evm(circuit, data):
    v = values(circuit, data)
    raw = sum(v[n].astype(np.int64) * (1 << b) for b, n in enumerate(circuit.output_ids))
    raw -= v[circuit.output_ids[-1]].astype(np.int64) * (1 << len(circuit.output_ids))
    ref = (data[:,0]*data[:,1]+data[:,2]*data[:,3])/128.
    error = ref - np.floor(raw/128. + .5)
    return float(10*np.log10(np.sum(error**2)/np.sum(ref**2)))

def fit(features, target, depth, penalty):
    # Squared error reduction must pay for a selector shared by compensation bits.
    def rec(mask, remaining):
        y = target[mask]
        value = int(np.clip(np.rint(y.mean()), 0, 15))
        loss = float(np.sum((y-value)**2))
        best = None
        if remaining:
            for i, f in enumerate(features):
                left, right = mask & ~f, mask & f
                if min(left.sum(), right.sum()) < 128: continue
                score = 0.
                for sub in (left, right):
                    z = target[sub]
                    score += np.sum((z-np.rint(z.mean()))**2)
                gain = loss-score-penalty*len(target)
                if gain > 0 and (best is None or gain > best[0]):
                    best = gain, i, left, right
        if best is None: return value
        _, i, left, right = best
        lo, hi = rec(left,remaining-1), rec(right,remaining-1)
        return lo if lo == hi else [i,lo,hi]
    return rec(np.ones(len(target),dtype=bool),depth)

def generate(base, deletions, expressions, tree, shift):
    lines = ['\nclass CompensatedCandidate(Candidate):',
             '    def _product_columns(self, a, b, c, d, zero, one):',
             '        columns = super()._product_columns(a, b, c, d, zero, one)']
    used = set()
    def walk(t):
        if isinstance(t,list):
            used.add(t[0]);walk(t[1]);walk(t[2])
    walk(tree)
    for i in sorted(used):lines.append(f'        x{i} = {expressions[i]}')
    for col, slot in sorted(deletions, reverse=True):lines.append(f'        del columns[{col}][{slot}]')
    def bit(t,b):
        if isinstance(t,int):return 'one' if t & (1<<b) else 'zero'
        f,lo,hi=t; a,z=bit(lo,b),bit(hi,b)
        if a==z:return a
        if (a,z)==('zero','one'):return f'x{f}'
        if (a,z)==('one','zero'):return f'self._not(x{f})'
        return f'self._or(self._and(self._not(x{f}), {a}), self._and(x{f}, {z}))'
    for b in range(4):
        expr=bit(tree,b)
        if expr!='zero':lines.append(f'        columns[{shift+b}].append({expr})')
    lines += ['        return columns','','def build_circuit():','    return CompensatedCandidate()._build_circuit()','']
    return base+'\n'.join(lines)

records=[]
seen=set()
for parent_cost in (959,969):
    parent=next((ROOT/'future_solutions').glob(f'candidate_pareto_{parent_cost}_*'))
    base=parent.read_text();(OUT/f'parent_{parent_cost}.py').write_text(base)
    mod=gate_cost.load_module(parent)
    circuit=mod.Candidate();args=circuit.setup();cols=circuit._product_columns(*args)
    # Two/three adjacent Booth rows at the same low boundary, both products.
    plans=[('row01_col5',[(5,i) for i in (0,1,3,4)]),
           ('row12_col5',[(5,i) for i in (1,2,4,5)]),
           ('all_rows_col5',[(5,i) for i in range(6)])]
    if parent_cost==969:
        plans += [('all_rows_col4',[(4,i) for i in range(6)]),
                  ('boundary_rows12',[(4,i) for i in (1,2,4,5)]+[(5,i) for i in (1,2,4,5)])]
    a,b,c,d,zero,one=args
    for label,deletions in plans:
        expressions=[];feature_nodes=[]
        # Direct Booth controls and low multiplicand bits are cheap, interpretable X.
        for bus_name,bus in [('b',b),('d',d)]:
            for k in range(6):
                expressions.append(f'{bus_name}[{k}]');feature_nodes.append(bus[k])
            for step in (1,2):
                expressions.append(f'self._xor({bus_name}[{2*step}], {bus_name}[{2*step-1}])')
                feature_nodes.append(circuit._xor(bus[2*step],bus[2*step-1]))
        for bus_name,bus in [('a',a),('c',c)]:
            for k in range(4):
                expressions.append(f'{bus_name}[{k}]');feature_nodes.append(bus[k])
        v=values(circuit,train)
        features=[v[n] for n in feature_nodes]
        shift=min(k for k,_ in deletions)
        target=sum(v[cols[k][j]].astype(float)*(2**(k-shift)) for k,j in deletions)
        for depth in (0,1,2,3):
            for penalty in ((0.,) if depth==0 else (0.015,0.06)):
                if len(records)>=80 or time.monotonic()-START>1800:break
                tree=fit(features,target,depth,penalty)
                key=(parent_cost,label,json.dumps(tree))
                if key in seen:continue
                seen.add(key)
                name=f'p{parent_cost}_{label}_d{depth}_p{penalty}'
                path=OUT/(name+'.py')
                path.write_text(generate(base,deletions,expressions,tree,shift))
                candidate=gate_cost.load_module(path).build_circuit();candidate.validate()
                record=dict(name=name,parent=parent_cost,deletions=deletions,X=expressions,
                            tree=tree,shift=shift,gate_cost=candidate.gatecost().total,
                            pp=candidate.partial_product_count,screen_evm=evm(candidate,valid))
                records.append(record)
                path.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
                print(json.dumps({k:v for k,v in record.items() if k not in ('X','tree','deletions')}),flush=True)

# Full evaluation for promising points and the two best near-threshold diagnostics.
eligible=[r for r in records if r['screen_evm'] < -57.58]
finalists=sorted(eligible,key=lambda r:r['gate_cost'])[:4]
if not finalists:finalists=sorted(records,key=lambda r:r['screen_evm'])[:2]
for r in finalists:
    run=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(OUT/(r['name']+'.py')),
                        '--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=180)
    r['full']=json.loads(run.stdout) if run.returncode==0 else {'failure':run.stderr}
    print('FULL',json.dumps(r),flush=True)
(OUT/'summary.json').write_text(json.dumps(records,indent=2)+'\n')
