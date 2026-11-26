"""Deterministic, externally stimulated wide partial-product mutation search.

Only source-level pre-compression slot removal and local compensation are varied.
The parent compressor/output and every existing gate helper remain untouched.
"""
import hashlib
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
ROOT = Path('/home/guoliang/multiplier')
sys.path.insert(0, os.environ.get('OPEN_QUESTION_SOLVER_ROOT', '/home/guoliang/open_question_solver'))
HERE = ROOT/'experiments/1/candidate_g0001_0000'
PARENT = HERE/'parent.py'
STIM = ROOT/'stimulus.npy'
ARCHIVE = ROOT/'generations/pareto_archive/archive.json'
SEED = 17401
rng = random.Random(SEED)
np.random.seed(SEED)
source = PARENT.read_text()
old = '''        del columns[4][1]
        # X refers to nodes in the original pre-compression prefix.
        g_0 = 119
        g_1 = 110
        g_2 = zero
        g_3 = one
        g_4 = self._gate('OR', g_0, g_1)
        # Match the fixed insertion buffers used by the error table.
        columns[4].append(self.add('OR', g_4, zero))'''
assert source.count(old) == 1

def load(path):
    name = 'trial_' + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

parent = load(PARENT)
c = parent.Candidate()
a,b,cc,d,z,o=c.setup()
cols=c._product_columns(a,b,cc,d,z,o)
assert sum(map(len,cols)) == 92
slots = {(k,j): n for k,bucket in enumerate(cols) for j,n in enumerate(bucket) if 4 <= k <= 10 and n != o}
by_node = {}
for pair,node in slots.items(): by_node.setdefault(node,[]).append(pair)
records = json.loads(ARCHIVE.read_text())['records']
population = [r['objectives'] for r in records]
samples = np.load(STIM, mmap_mode='r')
N = len(samples)
# Deterministic, stratified slices preserve broad multiplier operand coverage.
idx1 = np.arange(0,N,32,dtype=np.int64)
idx2 = np.arange(0,N,8,dtype=np.int64)

# Evaluate a circuit's actual DAG with vectorized Boolean gates; this is only
# a screening engine, not a substitute for standalone complete eval.py.
def simulate(circuit, ix, taps=()):
    dat = samples[ix]
    values = [None]*len(circuit.nodes)
    for bus in range(4):
        for bit,nid in enumerate(circuit.input_ids[bus*9:(bus+1)*9]):
            values[nid] = ((dat[:,bus] >> bit)&1).astype(np.uint8)
    zero = np.zeros(len(ix),dtype=np.uint8)
    one = np.ones(len(ix),dtype=np.uint8)
    for i,node in enumerate(circuit.nodes):
        if values[i] is not None: continue
        kind=node.kind
        if kind=='ZERO': v=zero
        elif kind=='ONE': v=one
        elif kind=='NOT': v=1-values[node.inputs[0]]
        elif kind=='AND': v=values[node.inputs[0]]&values[node.inputs[1]]
        elif kind=='OR': v=values[node.inputs[0]]|values[node.inputs[1]]
        elif kind=='XOR': v=values[node.inputs[0]]^values[node.inputs[1]]
        elif kind=='MUX_XOR':
            x,y,u,v0,e=(values[t] for t in node.inputs)
            v=e^((x&y)|(u&v0))
        else: raise ValueError(kind)
        values[i]=v
    raw=np.zeros(len(ix),dtype=np.int64)
    for bit,nid in enumerate(circuit.output_ids): raw += values[nid].astype(np.int64)<<bit
    raw -= ((raw>>18)&1)<<19
    return raw,{k:values[k] for k in taps}

parent_raw,observed=simulate(parent.build_circuit(),idx1,tuple(set(slots.values())|{1}))
ref = (samples[idx1,0]*samples[idx1,1]+samples[idx1,2]*samples[idx1,3]).astype(np.float64)
parent_err = np.floor(parent_raw/128+0.5)-ref/128
base_evm=-57.84158629896105

def proxy(ds, bits):
    # Signed weighted removed contribution, residual bias/variance, rounded
    # output boundary crossings and rough number of unreused observation cones.
    loss=sum((observed[slots[p]].astype(np.int32)*(1<<p[0]) for p in ds),np.zeros(len(idx1),dtype=np.int32))
    comp=sum((observed[n].astype(np.int32)*(1<<k) for k,n in bits),np.zeros(len(idx1),dtype=np.int32))
    residual=comp-loss
    hypothetical=np.floor((parent_raw+residual)/128+0.5)
    err=hypothetical-ref/128
    crossing=np.mean(hypothetical != np.floor(parent_raw/128+0.5))
    return float(np.mean(err*err)),float(np.mean(residual)),float(np.std(residual)),float(crossing)

# Only retained existing semantic nodes or compact combinations of such nodes
# may be observed. Node IDs are parent pre-compression IDs, stable across trials.
choices=[]
for n, pairs in by_node.items():
    for k in range(4,11):
        choices.append((k,n))
choices.extend((k, 1) for k in range(4,11))

def compensation(ds):
    """Nearest weighted conditional-mean action, greedy coordinate descent.

    The residual estimator treats absence in samples as unknown; it neither
    declares nor exploits a don't-care. Outputs are actual Boolean column bits.
    """
    bits=[]
    cur=proxy(ds,bits)[0]
    used=set(slots[p] for p in ds)
    candidates=[(k,n) for k,n in choices if k<=9 and (n==1 or (n not in used and any(p not in ds for p in by_node[n])))]
    # Rank conditional-mean actions by signed residual covariance before the
    # expensive rounded-output coordinate descent.
    loss=sum((observed[slots[p]].astype(np.int32)*(1<<p[0]) for p in ds),np.zeros(len(idx1),dtype=np.int32))
    candidates=sorted(candidates,key=lambda kn:(abs(np.mean((observed[kn[1]].astype(np.int32)*(1<<kn[0])-loss))),kn[0],kn[1]))[:32]
    # Adjacent, nonconsecutive and repeated output columns are all available.
    for _ in range(8):
        if time.monotonic()>=deadline: break
        ranked=[]
        for pair in candidates:
            score,bias,var,cross=proxy(ds,bits+[pair])
            ranked.append((score+2e-7*(len(bits)+1)+1e-8*(pair[1] not in [x[1] for x in bits]),pair,score))
        if not ranked: break
        _,best,score=min(ranked)
        if score>=cur-1e-7: break
        bits.append(best);cur=score
    # Backward pruning of redundant compensators, including repeated outputs.
    for bit in bits[:]:
        if time.monotonic()>=deadline: break
        candidate=bits[:];candidate.remove(bit)
        if proxy(ds,candidate)[0]<=cur+1e-7:
            bits=candidate;cur=proxy(ds,bits)[0]
    return bits

def render(ds,bits):
    code=['        # Original parent column/position pairs; reverse-index deletion.']
    grouped={}
    for k,j in ds: grouped.setdefault(k,[]).append(j)
    for k in sorted(grouped):
        for j in sorted(grouped[k],reverse=True): code.append(f'        del columns[{k}][{j}]')
    for k,n in bits:
        # The constant is an explicit compensation slot, and other nodes are
        # retained original semantic partial-product signals, not output logic.
        code.append(f'        columns[{k}].append({"one" if n==1 else str(n)})')
    return source.replace(old,'\n'.join(code))

def dominates(x,y):
    return all(a<=b+1e-8 for a,b in zip(x,y)) and any(a<b-1e-8 for a,b in zip(x,y))

manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'workload':str(STIM),'parent':{'gate_cost':969.2,'evm_db':base_evm,'partial_product_count':92},'population':population,'original_columns':{str(k):[{'position':j,'node':n,'kind':c.nodes[n].kind} for j,n in enumerate(bucket)] for k,bucket in enumerate(cols)},'trials':[],'finalists':[]}
(HERE/'trials').mkdir(exist_ok=True)
allpairs=list(slots)
# Deletion families: contiguous low columns, sparse weighted, bias rank,
# same-node repeated uses, diverse large-set random-restart hill climbing.
ranked=sorted(allpairs,key=lambda p: (np.mean(observed[slots[p]])*(1<<p[0]),p))
seeds=[]
for p in ranked[:15]: seeds.append((p,))
for width in (2,3,4,6,8,12,16,20,24):
    for startcol in (4,5,6,7,8):
        x=[p for p in ranked if startcol<=p[0]<min(startcol+3,11)]
        if len(x)>=width: seeds.append(tuple(x[:width]))
for width in (2,4,8,12,16,20,24):
    seeds.append(tuple(ranked[:width]))
    seeds.append(tuple(sorted(allpairs,key=lambda p:(p[0],p[1]))[:width]))
    seeds.append(tuple(sorted(allpairs,key=lambda p:(p[0],p[1]))[::3][:width]))
for repeated in by_node.values():
    if len(repeated)>1: seeds.append(tuple(repeated[:24]))
for width in (4,8,12,16,20,24):
    for _ in range(6): seeds.append(tuple(rng.sample(allpairs,min(width,len(allpairs)))))
# Seeded beam over broad proxy scores; backward-delete refinements and greedy
# expansion are interleaved with restarts.  The 80 cap counts complete trial
# configurations, not inexpensive heuristic scores.
beam=[tuple()]
for width in (1,2,3,4,6,8,12,16,20,24):
    if time.monotonic()>=deadline: break
    expanded=[]
    for prev in beam:
        if time.monotonic()>=deadline: break
        options=[p for p in ranked if p not in prev]
        for p in options[:min(18,len(options))]:
            x=tuple(sorted(set(prev)|{p}))
            if len(x)<=width: expanded.append(x)
    expanded=sorted(set(expanded),key=lambda x:(proxy(x,())[0]-.000002*len(x),x))
    beam=expanded[:7]
    seeds.extend(beam)

seen=set()
# Rank and diversify; always progressively test small sets before wider ones.
unique=[]
for x in seeds:
    x=tuple(sorted(set(x)))
    if x and x not in seen and len(x)<=24:
        seen.add(x); unique.append(x)
unique.sort(key=lambda ds:(len(ds)//3,proxy(ds,())[0]-.000002*len(ds),ds))
# Bound costly screening while retaining wide and diverse candidates.
short=[]
for ds in unique:
    if time.monotonic()>=deadline: break
    bits=compensation(ds)
    score=proxy(ds,bits)
    short.append((score[0]-.000003*len(ds)+.000001*len(bits),ds,bits,score))
short.sort(key=lambda q:q[0])
selected=[]
for category in (1,2,3,4,6,8,12,16,20,24):
    pick=[v for v in short if len(v[1])>=category and len(v[1])<category+max(1,category//3)]
    selected.extend(pick[:8])
selected=list(dict(((x[1],tuple(x[2])),x) for x in selected).values())[:80]
selected.sort(key=lambda x:(len(x[1]),x[0]))

best=None
for rank,(priority,ds,bits,stats) in enumerate(selected):
    if time.monotonic()>=deadline or len(manifest['trials'])>=80: break
    if deadline-time.monotonic()<95: break
    trial=HERE/'trials'/f'trial_{rank:03d}'
    trial.mkdir(exist_ok=True)
    src=trial/'candidate.py'
    src.write_text(render(ds,bits))
    try:
        circuit=load(src).build_circuit();circuit.validate()
        cost=circuit.gatecost().total
        pp=circuit.partial_product_count
        raw1,_=simulate(circuit,idx1)
        err=np.floor(raw1/128+0.5)-ref/128
        v1=float(np.mean(err*err))
        entry={'deletions':[list(p) for p in ds],'compensation':[{'column':k,'observation_node':n,'kind':'ONE' if n==1 else c.nodes[n].kind} for k,n in bits],'proxy':{'mse':stats[0],'bias_raw':stats[1],'std_raw':stats[2],'boundary_crossing_rate':stats[3],'priority':priority},'path':str(src),'gate_cost':cost,'partial_product_count':pp,'screen_mse':v1}
        # Avoid dominated high-cost candidates, but allow inexpensive wider
        # trials through validation despite weaker small-subset errors.
        if (v1<.115 or (pp<=88 and v1<.18)) and time.monotonic()<deadline-60:
            raw2,_=simulate(circuit,idx2)
            f2=(samples[idx2,0]*samples[idx2,1]+samples[idx2,2]*samples[idx2,3]).astype(np.float64)/128
            er2=np.floor(raw2/128+0.5)-f2
            entry['validation_mse']=float(np.mean(er2*er2))
            if entry['validation_mse']<.102 and (cost<969.2 or pp<92 or entry['validation_mse']<.094):
                # Standalone complete evaluation, not proxy or sampled absence.
                env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
                cmd=[sys.executable,str(ROOT/'eval.py'),str(src),'--stimulus-file',str(STIM)]
                result=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=min(90,max(1,deadline-time.monotonic()-5)))
                if result.returncode: entry['eval_error']=result.stderr[-1500:]
                else:
                    metrics=json.loads(result.stdout)
                    entry['complete_metrics']=metrics
                    objectives=[cost,metrics['evm_db'],pp]
                    entry['objectives']=objectives
                    entry['nondominated']=not any(dominates(x,objectives) or x==objectives for x in population)
                    if metrics['evm_db'] < -57.6 and entry['nondominated']:
                        manifest['finalists'].append(entry)
                        # Prefer objective savings in both cost and slot count,
                        # preserving strongest EVM among close-cost designs.
                        quality=(pp,cost,metrics['evm_db'])
                        if best is None or quality < best[0]: best=(quality,entry)
        manifest['trials'].append(entry)
    except Exception as exc:
        manifest['trials'].append({'path':str(src),'deletions':[list(x) for x in ds],'error':repr(exc)})
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['trial_count']=len(manifest['trials'])
manifest['chosen']=best[1] if best else None
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'elapsed':manifest['search_elapsed_seconds'],'trials':manifest['trial_count'],'finalists':len(manifest['finalists']),'chosen':best[1]['objectives'] if best else None},indent=2),flush=True)
