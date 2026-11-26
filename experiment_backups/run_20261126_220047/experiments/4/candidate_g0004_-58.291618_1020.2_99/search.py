"""Deterministic, budget-limited partial-product deletion search; fixed workload only."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
root = Path('/home/guoliang/multiplier')
here = root / 'experiments/4/candidate_g0004_0004'
sys.path[:0] = [str(root), '/home/guoliang/open_question_solver']
import eval as evaluation
import gate_cost as costing
seed = 417004
rng = np.random.default_rng(seed)
workload = root / 'stimulus.npy'
data = np.load(workload, mmap_mode='r')
small = data[np.sort(rng.choice(len(data), 4096, replace=False))].astype(np.int64)
medium = data[np.sort(rng.choice(len(data), 16384, replace=False))].astype(np.int64)
parent_text = (here / 'parent.py').read_text()
spec = importlib.util.spec_from_file_location('parent', here / 'parent.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
p = module.Candidate()
columns = p._product_columns(*p.setup())
original = tuple(tuple(bucket) for bucket in columns)
slots = [(c, j) for c in range(3, 11) for j, n in enumerate(original[c])
         if p.nodes[n].kind not in ('ONE', 'ZERO')]
archive = json.loads((root / 'generations/pareto_archive/archive.json').read_text())
front = []
def extract(obj):
    if isinstance(obj, dict):
        if all(k in obj for k in ('gate_cost', 'evm_db', 'partial_product_count')):
            front.append(tuple(float(obj[k]) for k in ('gate_cost', 'evm_db', 'partial_product_count')))
        for value in obj.values(): extract(value)
    elif isinstance(obj, list):
        for value in obj: extract(value)
extract(archive)
def eligible(cost, evm, pp):
    return evm < -57.6 and not any(x <= cost and y <= evm and z <= pp and
                                    (x < cost or y < evm or z < pp) for x,y,z in front)

# Original semantic signals are observed on the fixed external workload; raw
# rounded-output error is computed via the *complete* unmodified output adder.
def values(circuit, samples, taps=()):
    n = len(samples)
    used = set(circuit.output_ids) | set(taps)
    stack = list(used)
    while stack:
        for dep in circuit.nodes[stack.pop()].inputs:
            if dep not in used: used.add(dep); stack.append(dep)
    v = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus*9:bus*9+9]):
            v[node] = ((samples[:,bus] >> bit)&1).astype(bool)
    for i in sorted(used):
        if v[i] is not None: continue
        node = circuit.nodes[i]
        x = [v[j] for j in node.inputs]
        kind = node.kind
        if kind == 'ZERO': v[i] = np.zeros(n,dtype=bool)
        elif kind == 'ONE': v[i] = np.ones(n,dtype=bool)
        elif kind == 'AND': v[i] = x[0]&x[1]
        elif kind == 'OR': v[i] = x[0]|x[1]
        elif kind == 'XOR': v[i] = x[0]^x[1]
        elif kind == 'NOT': v[i] = ~x[0]
        elif kind == 'MUX_XOR': v[i] = x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else: raise ValueError(kind)
    raw = sum(v[node].astype(np.int64)<<bit for bit,node in enumerate(circuit.output_ids))
    raw[raw >= 2**18] -= 2**19
    return raw, v

parent = module.build_circuit()
parent_raw, bits = values(parent, small, [original[c][j] for c,j in slots])
reference = (small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
ref_medium = (medium[:,0]*medium[:,1]+medium[:,2]*medium[:,3])/128
base_error = reference - np.floor(parent_raw/128+.5)
semantic = {key:bits[original[key[0]][key[1]]] for key in slots}
ranked = sorted(slots,key=lambda k: (2**k[0]*semantic[k].mean(),k))

def proxy(chosen):
    delta = np.zeros(len(small), dtype=np.int64)
    for c,j in chosen:
        delta += (2**c)*semantic[c,j].astype(np.int64)
    crossings = np.floor((parent_raw-delta)/128+.5)-np.floor(parent_raw/128+.5)
    error = np.mean((base_error-crossings)**2)
    sharing = sum((c,j-1) in chosen for c,j in chosen)
    return float(error - .00018*len(chosen) - .00008*sharing + .00002*abs(delta.mean())/128)

# Source preserves original compressor/output implementations byte for byte.
# Explicit local compensation bits are weighted column entries, not a numeric
# correction or post-build DAG replay.
start_method = parent_text.index('    def _product_columns(self, a, b, c, d, zero, one):')
end_method = parent_text.index('\ndef build_circuit():',start_method)
base_method = parent_text[start_method:end_method]
def source(deletions, compensations):
    grouped={}
    for c,j in deletions: grouped.setdefault(c,[]).append(j)
    prefix = ('    WIDE_DELETE = '+repr(tuple((c,tuple(sorted(js,reverse=True))) for c,js in sorted(grouped.items())))+'\n'
              '    WIDE_COMP = '+repr(tuple(compensations))+'\n\n')
    helper = '''    def _compensate(self, action, original, one):
        """Reuse retained Booth observations in a local weighted correction."""
        kind, operands = action
        nodes = [original[c][j] for c,j in operands]
        if kind == 'one': return one
        if kind == 'tap': return nodes[0]
        if kind == 'not': return self._not(nodes[0])
        if kind == 'and': return self._and(nodes[0],nodes[1])
        if kind == 'or': return self._or(nodes[0],nodes[1])
        return self._xor(nodes[0],nodes[1])

'''
    replacement = base_method.replace('        return columns\n', '''        original = tuple(tuple(bucket) for bucket in columns)
        for col, positions in self.WIDE_DELETE:
            for position in positions:  # original positions, reverse order
                del columns[col][position]
        for col, action in self.WIDE_COMP:
            columns[col].append(self._compensate(action, original, one))
        return columns
''')
    return parent_text[:start_method].replace('class Candidate(MultiplierCircuit):\n',
                    'class Candidate(MultiplierCircuit):\n'+prefix+helper,1)+replacement+parent_text[end_method:]

manifest={'seed':seed,'budget_seconds':1800,'start_monotonic':start,
          'stimulus_file':str(workload),'parent_cost':costing.evaluate(module),
          'parent_evm_db':-58.291617784559755,'trials':[],'finalists':[]}
(here/'trials').mkdir(exist_ok=True)
seen=set()
best=None
for prior in sorted((here/'trials').glob('*/metrics.json')):
    record=json.loads(prior.read_text())
    manifest['trials'].append(record)
    signature=(tuple(map(tuple,record['deletions'])),
               tuple((int(c),(kind,tuple(map(tuple,args)))) for c,(kind,args) in record['compensation']))
    seen.add(signature)
    if 'complete_eval' in record and eligible(record['gate_cost'],
            record['complete_eval']['evm_db'],record['partial_product_count']):
        goodness=record['gate_cost']+3*record['partial_product_count']+125*max(0,record['complete_eval']['evm_db']+58)
        if best is None or goodness<best[0]: best=(goodness,record['id'])
        manifest['finalists'].append(record['id'])

def trial(deleted,comp=(),tag=''):
    global best
    if time.monotonic()>=deadline or len(manifest['trials'])>=80: return None
    deleted=tuple(sorted(set(deleted))); comp=tuple(comp)
    if (deleted,comp) in seen: return None
    seen.add((deleted,comp)); index=len(manifest['trials'])
    directory=here/'trials'/f'{index:03d}'; directory.mkdir()
    path=directory/'candidate.py'; path.write_text(source(deleted,comp))
    report={'id':index,'label':tag,'deletions':deleted,'compensation':comp,
            'proxy':proxy(deleted),'source':str(path)}
    try:
        spec=importlib.util.spec_from_file_location('trial_'+str(index),path)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        circuit=mod.build_circuit(); metric=costing.evaluate(mod)
        report.update(metric)
        def screen(samples, ref):
            raw,_=values(circuit,samples)
            return float(20*np.log10(np.sqrt(np.mean((ref-np.floor(raw/128+.5))**2)/np.mean(ref**2))))
        report['screen_evm_db']=screen(small,reference)
        if report['screen_evm_db']< -57.35 and time.monotonic()+10<deadline:
            report['validation_evm_db']=screen(medium,ref_medium)
        if report.get('validation_evm_db',0)<-57.70 and time.monotonic()+85<deadline:
            run=subprocess.run([sys.executable,str(root/'eval.py'),str(path),
                   '--stimulus-file',str(workload)],text=True,capture_output=True,timeout=75)
            if run.returncode: report['evaluation_failure']=run.stderr[-1000:]
            else:
                report['complete_eval']=json.loads(run.stdout)
                evm=report['complete_eval']['evm_db']
                if eligible(metric['gate_cost'],evm,metric['partial_product_count']):
                    manifest['finalists'].append(index)
                    goodness=metric['gate_cost']+3*metric['partial_product_count']+125*max(0,evm+58)
                    if best is None or goodness<best[0]: best=(goodness,index)
        print('trial',index,tag,len(deleted),len(comp),metric['gate_cost'],
              metric['partial_product_count'],round(report['screen_evm_db'],4),
              round(report.get('validation_evm_db',0),4),
              round(report.get('complete_eval',{}).get('evm_db',0),4),flush=True)
    except Exception as e:
        report['failure']=repr(e); print('trial failed',index,repr(e),flush=True)
    manifest['trials'].append(report)
    (directory/'metrics.json').write_text(json.dumps(report,indent=2))
    return report

# Bias-ranked, contiguous, sparse and progressively widened deletion groups.
plans=[]
for n in (1,2,3,4,5,6,8,10,12,16,20,24):
    plans += [(tuple(ranked[:n]),'bias-ranked'),
              (tuple(sorted(slots)[:n]),'low-contiguous')]
for col in range(3,9):
    local=[k for k in slots if k[0]==col]
    for n in (2,3,4,6,8):
        if n<=len(local): plans.append((tuple(local[:n]),f'column-{col}'))
beam=[()]
for depth in range(1,25):
    if time.monotonic()>=deadline: break
    expanded=set()
    for chosen in beam:
        options=slots if depth<=7 else ranked[:min(len(slots),depth+18)]
        for slot in options:
            if slot not in chosen: expanded.add(tuple(sorted((*chosen,slot))))
    beam=sorted(expanded,key=proxy)[:4]
    if depth in (2,3,4,5,6,8,10,12,16,20,24):
        plans.extend((s,f'beam-{depth}') for s in beam[:2])
for restart in range(10):
    if time.monotonic()>=deadline: break
    chosen=tuple(sorted(slots[i] for i in rng.choice(len(slots),int(rng.integers(3,25)),replace=False)))
    for step in range(8):
        if time.monotonic()>=deadline or not chosen: break
        options=[]
        for _ in range(5):
            removed=chosen[int(rng.integers(len(chosen)))]
            options.append(tuple(sorted((set(chosen)-{removed})|{slots[int(rng.integers(len(slots)))]})))
        if len(chosen)>1:
            options.append(tuple(k for k in chosen if k!=chosen[int(rng.integers(len(chosen)))]))
        chosen=min((chosen,*options),key=proxy)
    plans.append((chosen,f'hill-{restart}'))
plans=sorted(set(plans),key=lambda x:(len(x[0])>8,proxy(x[0])))
for chosen,tag in plans:
    if time.monotonic()>=deadline or len(manifest['trials'])>=60: break
    trial(chosen,tag=tag)

# Compact observation vector; decision stumps, shared Boolean pairs and
# coordinate search over nonconsecutive correction weights. No sampled DCs.
survivors=sorted((t for t in manifest['trials'] if 'validation_evm_db' in t),
                 key=lambda t:t['validation_evm_db']+.001*t['gate_cost'])[:6]
for item in survivors:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80: break
    deleted=tuple(map(tuple,item['deletions']))
    retained=[k for k in ranked if k not in deleted][:14]
    actions=[('one',())]+[('tap',(k,)) for k in retained]+[('not',(k,)) for k in retained[:8]]
    for i,x in enumerate(retained[:7]):
        for y in retained[i+1:9]:
            actions.extend((op,(x,y)) for op in ('and','or','xor'))
    removed=np.zeros(len(small),dtype=np.int64)
    for c,j in deleted:
        removed += (2**c)*semantic[c,j].astype(np.int64)
    for col in sorted(range(3,11),key=lambda c:abs(2**c-float(removed.mean())))[:3]:
        if time.monotonic()>=deadline: break
        ranked_actions=[]
        for kind,operands in actions:
            if time.monotonic()>=deadline: break
            if kind=='one': v=np.ones(len(small),dtype=bool)
            elif kind=='tap': v=semantic[operands[0]]
            elif kind=='not': v=~semantic[operands[0]]
            else:
                x,y=(semantic[k] for k in operands)
                v={'and':x&y,'or':x|y,'xor':x^y}[kind]
            raw=parent_raw-removed+(2**col)*v
            error=reference-np.floor(raw/128+.5)
            rank=float(np.mean(error**2)+.0002*len(operands))
            ranked_actions.append((rank,kind,operands))
        for _,kind,operands in sorted(ranked_actions)[:2]:
            trial(deleted,((col,(kind,operands)),),f'comp-{item["id"]}')
manifest['elapsed_search_seconds']=time.monotonic()-start
manifest['best_trial']=best[1] if best else None
manifest['trial_count']=len(manifest['trials'])
(here/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('SEARCH_RESULT',json.dumps({'best_trial':manifest['best_trial'],
                                  'trials':manifest['trial_count'],
                                  'elapsed':manifest['elapsed_search_seconds']}),flush=True)
