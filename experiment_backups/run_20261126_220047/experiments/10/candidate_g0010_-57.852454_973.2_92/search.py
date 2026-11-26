"""Deadline-preserving deterministic wide pre-compression deletion search.

All proxy input rows are slices of the configured external stimulus. Circuit
construction, compression and output assembly remain in the frozen parent.
"""
import importlib.util
import json
import math
import pathlib
import random
import subprocess
import sys
import time
import numpy as np

ROOT = pathlib.Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/10/candidate_g0010_0004'
PARENT = HERE / 'parent.py'
DEADLINE = json.loads((HERE / 'deadline.json').read_text())['deadline']
STIM = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
SEED = 10004
rng = random.Random(SEED)
source = PARENT.read_text()
assert source.count('        return cols\n\n    def _compress_columns(self):') == 1
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
c = mod.Candidate()
a,b,d,e,z,o = c.setup()
cols = c._product_columns(a,b,d,e,z,o)
original = [(i,j,n) for i,col in enumerate(cols[:11]) for j,n in enumerate(col) if n not in (z,o)]
slots = [(i,j) for i,j,n in original]
node_of = {(i,j):n for i,j,n in original}
subset = np.asarray(STIM[::128], dtype=np.int64)
validation = np.asarray(STIM[::16], dtype=np.int64)
ref = subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]
original_nodes = list(c.nodes)
original_input_ids = list(c.input_ids)
parent_circuit = mod.build_circuit()
raw = np.asarray(parent_circuit.simulate_many(subset.tolist()), dtype=np.int64)
# Evaluate original semantic DAG nodes, not compressed numerical approximations.
values = []
for node in original_nodes:
    k = node.kind
    if k == 'ZERO': v = np.zeros(len(subset), dtype=np.bool_)
    elif k == 'ONE': v = np.ones(len(subset), dtype=np.bool_)
    elif k.startswith('IN_'):
        n = original_input_ids.index(len(values))
        v = ((subset[:,n//9] >> (n%9)) & 1).astype(np.bool_)
    else:
        x = [values[t] for t in node.inputs]
        if k == 'AND':v=x[0]&x[1]
        elif k == 'OR':v=x[0]|x[1]
        elif k == 'XOR':v=x[0]^x[1]
        elif k == 'NOT':v=~x[0]
        elif k == 'MUX_XOR':v=x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else:raise ValueError(k)
    values.append(v)
slot_signal = {p:values[n].astype(np.int16) for p,n in node_of.items()}
# Retained precompression signals and input leaves are legitimate observations.
observations = [(name,n) for name,n in [('a0',a[0]),('a1',a[1]),('a2',a[2]),('b0',b[0]),('b1',b[1]),('b2',b[2]),('c0',d[0]),('c1',d[1]),('d0',e[0]),('d1',e[1])]]
observations += [('s%d_%d'%p,node_of[p]) for p in slots if p[0] <= 7 and p[1] <= 1]
obsvals = {name:values[n].astype(np.int16) for name,n in observations}

population = json.loads((ROOT/'generations/9/summary.json').read_text())['population']
archive = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
front = [r['objectives'] for r in population+archive]
manifest = {'seed':SEED,'start':json.loads((HERE/'deadline.json').read_text())['start'],
            'deadline':DEADLINE,'parent':{'source':str(PARENT),'gate_cost':973.2,'evm_db':-57.852453944355204,'partial_product_count':92},
            'original_columns':[[int(n) for n in col] for col in cols], 'population_objectives':front,
            'trials':[], 'finalists':[], 'selection':None}
def save(): (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
save()

def predicted(deletions, actions):
    delta = np.zeros(len(subset),dtype=np.int32)
    for i,j in deletions:delta -= (1<<i)*slot_signal[i,j]
    for column,obs in actions:delta += (1<<column)*(1 if obs=='one' else obsvals[obs])
    proposed=raw+delta
    err = ref - ((proposed+64)//128)*128
    mse=float(np.mean(err.astype(np.float64)**2))
    # Quantization crossings are included explicitly in the rounded-output loss.
    crossings=float(np.mean(((raw+64)//128)!=((proposed+64)//128)))
    variance=float(np.var(delta));bias=float(np.mean(delta))
    return mse, crossings, variance, bias

def compensate(ds):
    # Deterministic greedy coordinate descent, with nonconsecutive/repeated actions.
    actions=[]
    best=predicted(ds,actions)[0]
    for _ in range(8):
        if time.monotonic() >= DEADLINE-90:break
        choices=[]
        for col in (4,5,6,7,8,9,10):
            for obs in ['one']+list(obsvals):
                if obs.startswith('s') and tuple(map(int,obs[1:].split('_'))) in ds:continue
                act=(col,obs)
                score=predicted(ds,actions+[act])[0]+ 2.0*(len(actions)+1) + (3.0 if obs!='one' else 0.)
                choices.append((score,act))
        if not choices:break
        score,act=min(choices)
        if score >= best-1:break
        actions.append(act); best=predicted(ds,actions)[0]
    # Backward removal of redundant action slots.
    for action in actions[:]:
        t=actions.copy();t.remove(action)
        if predicted(ds,t)[0]<=predicted(ds,actions)[0]+1:actions=t
    return actions

def render(ds,actions):
    insert='        # Delete original slots in reverse position order; preserve stage boundaries.\n'
    insert+='        for col, pos in sorted('+repr(tuple(ds))+', reverse=True):\n            del cols[col][pos]\n'
    for col,obs in actions:
        if obs=='one':expr='one'
        elif obs.startswith('s'):
            p=tuple(map(int,obs[1:].split('_')))
            expr='original_observations[%d]'%slots.index(p)
        else:
            expr={'a':'a','b':'b','c':'c','d':'d'}[obs[0]]+'[%s]'%obs[1:]
        insert+='        cols[%d].append(%s)\n'%(col,expr)
    if any(obs.startswith('s') for _,obs in actions):
        insert='        original_observations = '+repr(tuple(node_of[p] for p in slots))+'\n'+insert
        # IDs here are obtained at construction, not hardcoded into source; replace with column access.
        insert=insert.replace('        original_observations = '+repr(tuple(node_of[p] for p in slots))+'\n',
            '        original_observations = [cols[i][j] for i, j in '+repr(tuple(slots))+']\n')
    return source.replace('        return cols\n\n    def _compress_columns(self):',insert+'        return cols\n\n    def _compress_columns(self):')

def dominated(v):return any(all(x<=y+1e-9 for x,y in zip(q,v)) for q in front)

# Seeded diverse greedy expansion, contiguous, sparse, bias and shared-node patterns.
ranked = sorted(slots,key=lambda p:(p[0],p[1]))
shared = {}
for p,n in node_of.items():shared.setdefault(n,[]).append(p)
seeds=[tuple(ranked[:k]) for k in (1,2,4,6,8,12,16,20,24)]
seeds += [tuple(ranked[i:i+k]) for k in (2,4,8,12,20,24) for i in (0,5,15,28,40) if i+k<=len(ranked)]
seeds += [tuple(ranked[::step][:k]) for step in (2,3,4,5) for k in (4,8,12,20)]
seeds += [tuple(v) for v in shared.values() if len(v)>1]
# Signed contribution and cone proxy: low-cost abs mean and low variance first.
slot_ranks=sorted(slots,key=lambda p: (2**p[0])*abs(np.mean(slot_signal[p])) + 0.15*(2**p[0])*np.std(slot_signal[p]))
seeds += [tuple(slot_ranks[:k]) for k in (2,4,6,8,12,16,20,24)]
for _ in range(250):
    if time.monotonic()>=DEADLINE-100:break
    base=rng.choice(seeds) if rng.random()<.65 else ()
    ds=set(base)
    target=rng.randint(max(1,len(ds)),24)
    while len(ds)<target and time.monotonic()<DEADLINE-100:ds.add(rng.choice(slot_ranks[:min(len(slots),rng.randint(15,len(slots)))]))
    seeds.append(tuple(sorted(ds)))

# Beam: proxy search with small neighborhoods and deterministic hill-climb restarts.
pool=[];seen=set()
for ds in seeds:
    if time.monotonic()>=DEADLINE-90:break
    ds=tuple(sorted(set(ds)))
    if not ds or len(ds)>24 or ds in seen:continue
    seen.add(ds)
    actions=compensate(ds)
    mse,cross,var,bias=predicted(ds,actions)
    # Removal savings approximate cone and compressor savings; actual gate_cost is authoritative.
    proxy=mse + 12*len(actions)- 30*len(ds) + .0001*var + .02*abs(bias) + 30*cross
    pool.append((proxy,ds,actions,mse))
for _ in range(3):
    for _,ds,_,_ in sorted(pool)[:12]:
        if time.monotonic()>=DEADLINE-90:break
        for p in rng.sample(slots,min(12,len(slots))):
            candidate=tuple(sorted((set(ds)^{p})))
            if not candidate or len(candidate)>24 or candidate in seen:continue
            seen.add(candidate)
            act=compensate(candidate)
            mse,cross,var,bias=predicted(candidate,act)
            pool.append((mse+12*len(act)-30*len(candidate)+.0001*var+.02*abs(bias)+30*cross,candidate,act,mse))
    if time.monotonic()>=DEADLINE-90:break

# Progressive size diversity: proxy shortlist plus deliberately wide random patterns.
short=[];chosen=set()
for bracket in ((1,3),(4,7),(8,12),(13,18),(19,24)):
    group=sorted((x for x in pool if bracket[0]<=len(x[1])<=bracket[1]),key=lambda x:x[0])
    for x in group[:12]:
        if x[1] not in chosen:short.append(x);chosen.add(x[1])
short=short[:80]
manifest['proxy_pool_size']=len(pool);manifest['proxy_shortlist_size']=len(short);save()

for idx,(proxy,ds,actions,mse) in enumerate(short):
    if time.monotonic()>=DEADLINE-100:break
    trial=HERE/('trial_%03d'%idx);trial.mkdir(exist_ok=True)
    path=trial/'candidate.py';path.write_text(render(ds,actions))
    record={'index':idx,'deletions':[list(p) for p in ds],'observations':sorted({o for _,o in actions if o!='one'}),
            'compensation':[{'column':col,'observation':obs} for col,obs in actions],
            'proxy':proxy,'proxy_mse':mse,'source':str(path)}
    try:
        s=importlib.util.spec_from_file_location('trial_%03d'%idx,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
        circuit=m.build_circuit();cst=circuit.gatecost().total;count=circuit.partial_product_count
        r=np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.int64)
        err=ref-((r+64)//128)*128
        rmse=float(np.mean(err.astype(np.float64)**2));record.update(cost=cst,slots=count,screen_mse=rmse)
        # More conservative validation if apparent Pareto potential.
        if rmse<1600 and time.monotonic()<DEADLINE-100:
            rv=np.asarray(circuit.simulate_many(validation.tolist()),dtype=np.int64)
            vref=validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3]
            verr=vref-((rv+64)//128)*128
            record['validation_mse']=float(np.mean(verr.astype(np.float64)**2))
        if 'validation_mse' in record and record['validation_mse']<1350 and not dominated([cst,-58.0,count]) and time.monotonic()<DEADLINE-90:
            # Full authoritative verification; reserve at least 90 seconds before deadline.
            env={'PYTHONPATH':'/home/guoliang/open_question_solver'}
            gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,timeout=15,check=True)
            ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=65,check=True)
            record['full_cost']=json.loads(gc.stdout);record['full_eval']=json.loads(ev.stdout)
            manifest['finalists'].append(idx)
    except Exception as ex:record['failure']=repr(ex)
    manifest['trials'].append(record);save()
    if idx%10==0:print('trial',idx,'remaining',round(DEADLINE-time.monotonic()),'record',str(record)[:300],flush=True)
manifest['search_finished_monotonic']=time.monotonic();save()
print('Finished',len(manifest['trials']),'trials, remaining',DEADLINE-time.monotonic(),flush=True)
