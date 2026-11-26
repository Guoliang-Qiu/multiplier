"""Deterministic wide-column search; never resets the persisted monotonic deadline.

Trials use only rows of the configured fixed stimulus, and use eval.py's
Q4.7 metrics. Complete CLI verification is separate from screening.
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
ROOT = HERE.parents[2]
STATE = HERE / 'deadline.json'
SEED = 80707
RNG = random.Random(SEED)
PARENT = HERE / 'parent.py'
STIMULUS = ROOT / 'stimulus.npy'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import eval as evaluator


def budget():
    if STATE.exists():
        return json.loads(STATE.read_text())
    start = time.monotonic()
    state = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    return state


def available(seconds=0):
    return time.monotonic() + seconds < DEADLINE


def load(path):
    spec = importlib.util.spec_from_file_location('search_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prefix_values(circuit, data):
    """Vectorized semantic values of existing precompression nodes only."""
    mask = data.astype(np.int64, copy=False)
    vals = [None] * len(circuit.nodes)
    for i, n in enumerate(circuit.nodes):
        if n.kind in ('IN_A', 'IN_B', 'IN_C', 'IN_D'):
            bus = 'ABCD'.index(n.kind[-1]); bit = circuit.input_ids.index(i) % 9
            vals[i] = ((mask[:, bus] >> bit) & 1).astype(np.int8)
        elif n.kind in ('ZERO', 'ONE'):
            vals[i] = np.full(len(data), int(n.kind == 'ONE'), dtype=np.int8)
        elif n.kind == 'NOT': vals[i] = 1 - vals[n.inputs[0]]
        elif n.kind == 'AND': vals[i] = vals[n.inputs[0]] & vals[n.inputs[1]]
        elif n.kind == 'OR': vals[i] = vals[n.inputs[0]] | vals[n.inputs[1]]
        elif n.kind == 'XOR': vals[i] = vals[n.inputs[0]] ^ vals[n.inputs[1]]
        elif n.kind == 'MUX_XOR':
            a,b,c,d,e = (vals[j] for j in n.inputs)
            vals[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(n.kind)
    return vals


def render(deletions, additions):
    """Preserve every parent implementation except local precompression edit."""
    text = PARENT.read_text()
    left, tail = text.split('    def _product_columns(self, a, b, c, d, zero, one):\n', 1)
    _, right = tail.split('\ndef build_circuit():', 1)
    method = ['    def _product_columns(self, a, b, c, d, zero, one):',
              '        """Retain parent Booth products; delete original weighted slots,',
              '        then insert explicit local correction before the unchanged compressor.',
              '        Original positions are indexed before any deletion.',
              '        """',
              '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
              '        del columns[4][4]', '        del columns[4][3]', '        del columns[4][2]',
              '        g_0 = 230', '        g_4 = self._gate("NOT", g_0)',
              '        columns[4].append(g_4)', '        columns[5].append(g_0)',
              '        # Freeze observations of the parent layout before deleting slots.']
    observations = sorted({p for _, expr in additions for p in expr[1:] if isinstance(p, tuple)})
    for k, (col, pos) in enumerate(observations):
        method.append(f'        obs_{k} = columns[{col}][{pos}]')
    names = {p: f'obs_{k}' for k,p in enumerate(observations)}
    for col, pos in sorted(deletions, reverse=True):
        method.append(f'        del columns[{col}][{pos}]  # original ({col}, {pos})')
    for col, expr in additions:
        op = expr[0]
        if op == 'ONE': value = 'one'
        elif op == 'NODE': value = names[expr[1]]
        elif op == 'NOT': value = f'self._not({names[expr[1]]})'
        elif op in ('OR', 'AND', 'XOR'):
            value = f'self._{op.lower()}({names[expr[1]]}, {names[expr[2]]})'
        else: raise ValueError(expr)
        method.append(f'        columns[{col}].append({value})  # correction at weight {col}')
    method.append('        return columns')
    return left + '\n'.join(method) + '\n\ndef build_circuit():' + right


def score_proxy(deletions, additions, cols, values, parent_raw, ref):
    residual = np.zeros(len(ref), dtype=np.int64)
    for col,pos in deletions: residual -= (1 << col) * values[cols[col][pos]].astype(np.int64)
    for col,expr in additions:
        op = expr[0]
        if op == 'ONE': v = 1
        elif op == 'NODE': v = values[cols[expr[1][0]][expr[1][1]]]
        elif op == 'NOT': v = 1-values[cols[expr[1][0]][expr[1][1]]]
        else:
            x,y = (values[cols[p[0]][p[1]]] for p in expr[1:])
            v = {'OR': lambda: x|y, 'AND': lambda: x&y, 'XOR': lambda: x^y}[op]()
        residual += (1 << col)*(v.astype(np.int64) if isinstance(v, np.ndarray) else v)
    predicted = np.floor((parent_raw + residual)/128 + .5)
    err = (ref - predicted)
    rmse = float(np.sqrt(np.mean(err*err)))
    bias = float(np.mean(residual)); variance = float(np.std(residual))
    crossings = int(np.count_nonzero(np.floor(parent_raw/128+.5) != predicted))
    # Joint objective, including boundary crossings and circuit complexity.
    proxy = rmse + .00013*len(additions) - .000045*len(deletions) + .00000005*abs(bias) + .00000001*variance
    return proxy, {'proxy_rmse': rmse, 'bias_raw':bias, 'residual_std_raw':variance,
                   'boundary_crossings':crossings, 'proxy_score':proxy}


def metrics(circuit, rows):
    inputs = [tuple(map(int, r)) for r in rows]
    raw = circuit.simulate_many(inputs)
    return evaluator._tap2_metrics(raw, *rows.T)


def objective_ok(cost, evm, slots, archive):
    return evm < -57.6 and not any(r[0] <= cost+1e-8 and r[1] <= evm+1e-8 and r[2] <= slots for r in archive)


def main():
    global DEADLINE
    state = budget(); DEADLINE = state['deadline']
    if not available(65):
        print('Deadline too close for trials; parent remains selected'); return
    parent_module = load(PARENT)
    pre = parent_module.Candidate()
    buses = pre.setup(); cols = pre._product_columns(*buses)
    parent = parent_module.build_circuit()
    samples = np.load(STIMULUS, mmap_mode='r')
    broad = np.asarray(samples[::1024][:1026])
    validation = np.asarray(samples[::128][:8208])
    vals = prefix_values(pre, broad)
    parent_raw = np.asarray(parent.simulate_many([tuple(map(int,r)) for r in broad]), dtype=np.int64)
    a,b,c,d = broad.T; ref = (a*b+c*d)/128
    archive = [x['objectives'] for x in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
    manifest = {'seed':SEED,'budget':state,'parent':{'gate_cost':parent.gatecost().total,
                 'partial_product_count':parent.partial_product_count,
                 'evm_db':-57.65277192275167}, 'original_columns':
                 {str(c):[{'position':i,'node':n,'kind':pre.nodes[n].kind} for i,n in enumerate(cols[c])]
                  for c in range(11)},'trials':[], 'archive_objectives':archive}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    slots = [(c,p) for c in range(4,11) for p,n in enumerate(cols[c]) if pre.nodes[n].kind != 'ONE']
    # Progressively widen, mixing contiguous, sparse, low-bias, and seeded restarts.
    rankings = sorted(slots, key=lambda cp: ((1<<cp[0])*float(vals[cols[cp[0]][cp[1]]].mean()), cp))
    seeded = sorted(slots,key=lambda cp:(cp[0],cp[1]))
    patterns = []
    for size in (1,2,3,4,5,6,8,10,12,16,20,24):
        patterns.append(tuple(rankings[:size]))
        patterns.append(tuple(seeded[:size]))
        for start in (0,2,4):
            patterns.append(tuple(slots[(start+3*j)%len(slots)] for j in range(size)))
        sample = slots[:]; RNG.shuffle(sample); patterns.append(tuple(sample[:size]))
    # Parent-proximal perturbations; beam-like backward deletion and restarts.
    pool = []; seen = set()
    for pattern in patterns:
        deletion = tuple(sorted(set(pattern)))
        if not deletion or len(deletion)>24 or deletion in seen: continue
        seen.add(deletion)
        # Weighted local compensation: constant, retained observation, shared
        # OR of adjacent deleted signals; stochastic deterministic hill climb.
        choices = [(), ((4,('ONE',)),), ((5,('ONE',)),), ((6,('ONE',)),)]
        for c,p in deletion[:3]:
            if c <= 9:
                choices.extend([((c,('NODE',(c,p))),), ((c+1,('NODE',(c,p))),),
                                ((c,('NOT',(c,p))),)])
        if len(deletion)>1:
            (c,p),(e,q) = deletion[:2]
            for op in ('OR','AND','XOR'):
                choices.append(((min(10,max(c,e)),(op,(c,p),(e,q))),))
        ranked = sorted((score_proxy(deletion,adds,cols,vals,parent_raw,ref)[0],adds) for adds in choices)
        for _, adds in ranked[:2]:
            proxy,details = score_proxy(deletion,adds,cols,vals,parent_raw,ref)
            pool.append((proxy,deletion,adds,details))
    pool.sort(key=lambda x:x[0])
    # Diversity quotas keep wide and sparse sets even when proxy favors tiny edits.
    selected=[]; used=set()
    for lo,hi in ((1,2),(3,5),(6,9),(10,15),(16,24)):
        for record in (x for x in pool if lo<=len(x[1])<=hi):
            if record[1] in used: continue
            selected.append(record); used.add(record[1])
            if sum(lo<=len(x[1])<=hi for x in selected)>=16: break
    selected.sort(key=lambda x:(len(x[1]),x[0]))
    best = None
    for i,(proxy,deletion,adds,detail) in enumerate(selected[:80]):
        if not available(70): break
        dirname=HERE/f'trial_{i:03d}'; dirname.mkdir(exist_ok=True)
        source=dirname/'candidate.py'; source.write_text(render(deletion,adds))
        circuit=load(source).build_circuit()
        cost=circuit.gatecost().total; count=circuit.partial_product_count
        small=metrics(circuit,broad)
        record={'trial':i,'deletions':deletion,'compensation':adds,'observations':sorted({p for _,expr in adds for p in expr[1:] if isinstance(p,tuple)}),
                'seed':SEED,'proxy':detail,'gate_cost':cost,'partial_product_count':count,
                'broad_evm_db':small['evm_db']}
        if small['evm_db'] < -57.3 and (cost<965.2 or count<91 or small['evm_db']<-57.6528) and available(45):
            large=metrics(circuit,validation);record['validation_evm_db']=large['evm_db']
            if large['evm_db'] < -57.57 and objective_ok(cost,large['evm_db'],count,archive) and available(45):
                command=[sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(STIMULUS)]
                result=subprocess.run(command,capture_output=True,text=True,timeout=42,check=True)
                complete=json.loads(result.stdout); record['complete']=complete
                if objective_ok(cost,complete['evm_db'],count,archive):
                    current=(cost,complete['evm_db'],count)
                    if best is None or (current[0] < best[0][0] or current[2]<best[0][2]) and current[1]<-57.6:
                        best=(current,str(source),record)
        (dirname/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
        manifest['trials'].append(record)
        manifest['best']={'objectives':best[0], 'source':best[1]} if best else None
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(i,'removed',len(deletion),'cost',cost,'slots',count,'broad',round(small['evm_db'],4), 'full',record.get('complete',{}).get('evm_db'),flush=True)
    print('SEARCH_DONE',json.dumps(manifest.get('best')), 'trials',len(manifest['trials']))


if __name__ == '__main__': main()
