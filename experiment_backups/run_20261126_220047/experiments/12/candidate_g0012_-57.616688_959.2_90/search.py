"""Deadline-preserving deterministic partial-product deletion search (seed 120006).

Uses only the fixed evaluator workload; proxy ranks but every finalist is checked
with the authoritative gate_cost.py and full eval.py. Does not alter the library.
"""
import json, os, time, random, subprocess, sys, importlib.util
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30*60, 'budget_seconds': 1800, 'seed': 120006}, indent=2)+'\n')
clock = json.loads(CLOCK.read_text())
deadline = clock['deadline']
SEED = clock['seed']
rng = random.Random(SEED)
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, str(ROOT))
import eval as evaluator
PARENT = HERE / 'parent.py'
source = PARENT.read_text()
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
base = module.Candidate()
a,b,c,d,zero,one = base.setup()
original = base._product_columns(a,b,c,d,zero,one)
slots = [(col,pos,signal) for col in range(4,11) for pos,signal in enumerate(original[col]) if signal != one]
slotmap = {(col,pos):signal for col,pos,signal in slots}
workload = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
# Uniformly spaced deterministic samples span the entire configured workload.
small = np.asarray(workload[::256], dtype=np.int64)
medium = np.asarray(workload[::64], dtype=np.int64)
inputs_small = [tuple(map(int,row)) for row in small]
inputs_medium = [tuple(map(int,row)) for row in medium]
parent_circuit = module.build_circuit()
parent_raw = np.asarray(parent_circuit.simulate_many(inputs_small), dtype=np.int64)
reference = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(float)/128
norm = np.mean(reference**2)
# Evaluate semantic prefix nodes on the actual external stimulus. No guessed
# don't-cares: every observation is a valid Boolean function on all inputs.
values = np.zeros((len(base.nodes),len(small)),dtype=np.uint8)
for bus,ids in enumerate((a,b,c,d)):
    for bit,node in enumerate(ids): values[node] = ((small[:,bus] >> bit)&1)
for i,node in enumerate(base.nodes):
    k=node.kind
    if k=='ONE': values[i]=1
    elif k=='NOT': values[i]=1-values[node.inputs[0]]
    elif k in ('AND','OR','XOR'):
        x,y=(values[j] for j in node.inputs)
        values[i] = {'AND':np.bitwise_and,'OR':np.bitwise_or,'XOR':np.bitwise_xor}[k](x,y)
    elif k=='MUX_XOR':
        x,y,z,w,e=(values[j] for j in node.inputs)
        values[i]= e ^ ((x&y)|(z&w))
slotvalues={(col,pos):values[signal].astype(np.int16) for col,pos,signal in slots}
# Reachability proxy: node sharing is measured by repeated uses in original columns.
usecount={}
for column in original:
    for signal in column: usecount[signal]=usecount.get(signal,0)+1
baseline_score = float(np.mean((reference-np.floor(parent_raw/128+.5))**2))
manifest={'seed':SEED,'clock':clock,'workload':str(ROOT/'stimulus.npy'),
          'parent':{'gate_cost':959.2,'evm_db':-57.61668813404249,'partial_product_count':90},
          'original_columns':{str(i):[{'position':j,'node':n,'kind':base.nodes[n].kind} for j,n in enumerate(original[i])] for i in range(11)},
          'trials':[],'baseline_subset_mse':baseline_score}
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
population=[r['objectives'] for r in archive['records']]
for p in (ROOT/'generations/10',ROOT/'generations/11',ROOT/'generations/12'):
    for f in p.glob('*.json'):
        try:
            obj=json.loads(f.read_text()).get('objectives')
            if obj and len(obj)==3: population.append(obj)
        except (ValueError,OSError): pass

def dominated(v):
    return any(all(x<=y+1e-8 for x,y in zip(p,v)) and any(x<y-1e-8 for x,y in zip(p,v)) for p in population)

def proxy(deletions, actions=()):
    delta=np.zeros(len(small),dtype=np.int32)
    for col,pos in deletions: delta -= (1<<col)*slotvalues[col,pos]
    for col,signal in actions: delta += (1<<col)*values[signal].astype(np.int32)
    pred=np.floor((parent_raw+delta)/128+.5)
    mse=float(np.mean((reference-pred)**2))
    bias=float(np.mean(delta)); var=float(np.var(delta))
    crossing=float(np.mean(np.floor(parent_raw/128+.5)!=pred))
    saved=sum(1.0/max(1,usecount[slotmap[s]]) for s in deletions)
    # Rounded-output error dominates; cone savings, variance, and slots break ties.
    return mse + .00012*len(actions) - .00001*saved, {'mse':mse,'bias_raw':bias,'variance_raw':var,'boundary_crossing':crossing,'cone_savings':saved}

# Candidate retained observations exclude removed slots and include cheap input
# bits; choose high-correlation nodes for compensation without assuming that
# unobserved input combinations are don't-cares.
def compensation(deletions, maxbits=3):
    removed={slotmap[s] for s in deletions}
    observation=list(dict.fromkeys(n for col in range(4,11) for n in original[col] if n not in removed and n!=one))
    observation+=list(range(2,38))
    observation=list(dict.fromkeys(observation))
    desired=sum(((1<<col)*slotvalues[col,pos] for col,pos in deletions),np.zeros(len(small),dtype=np.int32))
    ranked=sorted(observation,key=lambda n: abs(float(np.cov(values[n],desired)[0,1])) if np.std(values[n]) else 0,reverse=True)[:22]
    # Greedy weighted actions + coordinate replacement, including repeated and
    # nonconsecutive columns; quantization crossings are in proxy().
    candidates=[(col,n) for col in range(4,11) for n in [one]+ranked]
    chosen=[]; best,details=proxy(deletions)
    for _ in range(maxbits):
        if time.monotonic()>=deadline-120: break
        opts=sorted(((proxy(deletions,chosen+[act])[0],act) for act in candidates),key=lambda t:t[0])
        if not opts or opts[0][0]>=best-0.00004: break
        best,act=opts[0];chosen.append(act)
    for _ in range(2):
        if time.monotonic()>=deadline-120: break
        for ix in range(len(chosen)):
            rest=chosen[:ix]+chosen[ix+1:]
            opts=sorted(((proxy(deletions,rest+[act])[0],act) for act in candidates),key=lambda t:t[0])
            if opts and opts[0][0]<best-1e-7: best,chosen[ix]=opts[0]
    return chosen,proxy(deletions,chosen)

def make_source(deletions,actions):
    assert len(deletions)<=24 and len(actions)<=8
    head,tail=source.split('\ndef build_circuit():',1)
    assert head.count('    def _product_columns(self,')==1
    head=head.replace('    def _product_columns(self,','    def _product_columns_original(self,')
    code='\n    def _product_columns(self, a, b, c, d, zero, one):\n'
    code+='        """Delete original weighted slots, then insert local Boolean compensation."""\n'
    code+='        columns = self._product_columns_original(a, b, c, d, zero, one)\n'
    for col,pos in sorted(deletions,reverse=True): code+=f'        del columns[{col}][{pos}]\n'
    for col,n in actions: code+=f'        columns[{col}].append({"one" if n==one else str(n)})\n'
    code+='        return columns\n'
    return head+code+'\ndef build_circuit():'+tail

def evaluation(path,samples):
    spec=importlib.util.spec_from_file_location('trial_'+path.stem,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    circ=mod.build_circuit();circ.validate()
    raw=np.asarray(circ.simulate_many(samples),dtype=np.int64)
    arr=np.asarray(samples,dtype=np.int64)
    ref=(arr[:,0]*arr[:,1]+arr[:,2]*arr[:,3])/128.
    mse=float(np.mean((ref-np.floor(raw/128+.5))**2))
    return {'mse':mse,'evm_db':float(10*np.log10(mse/np.mean(ref**2))),
            'cost':circ.gatecost().total,'slots':circ.partial_product_count}

def run_tool(tool,path):
    env=os.environ.copy();env['OPEN_QUESTION_SOLVER_ROOT']='/home/guoliang/open_question_solver'
    cmd=[sys.executable,str(ROOT/tool),str(path)]
    if tool=='eval.py':cmd+=['--stimulus-file',str(ROOT/'stimulus.npy')]
    return json.loads(subprocess.check_output(cmd,cwd=ROOT,env=env,text=True,timeout=95))

# Layered beam, greedy expansions, backward deletion and seeded diverse restarts.
# Each set is represented exclusively in immutable original column/position IDs.
ordered=sorted(slotmap,key=lambda s:(s[0],s[1]))
ranked=sorted(ordered,key=lambda s:((1<<s[0])**2)*float(np.var(slotvalues[s]))/(1+max(0,s[0]-7)))
patterns=[]
for length in (2,3,4,6,8,12,16,20,24):
    for start_col in (4,5,6,7,8):
        group=[s for s in ordered if start_col<=s[0]<start_col+3]
        patterns.append(tuple(group[:length]))
        patterns.append(tuple(group[-length:]))
    patterns.append(tuple(ranked[:length]))
    patterns.append(tuple(ranked[::2][:length]))
    for _ in range(8):
        batch=rng.sample(ordered,min(length,len(ordered)))
        patterns.append(tuple(sorted(batch)))
# Shared-node repeated uses and bias-balanced greedy expansions.
for signal in set(slotmap.values()):
    ss=[s for s in ordered if slotmap[s]==signal]
    if len(ss)>1: patterns.append(tuple(ss))
beam=[tuple()]
for width in (2,4,6,8,12,16,20,24):
    if time.monotonic()>=deadline-140: break
    expansions=list(patterns)
    for state in beam:
        for extra in ranked[:30]:
            if extra not in state: expansions.append(tuple(sorted(set(state+(extra,)))))
    seen=set(); scored=[]
    for s in expansions:
        s=tuple(sorted(set(s)))
        if not s or len(s)>width or s in seen:continue
        seen.add(s)
        sc,_=proxy(s)
        scored.append((sc,s))
    scored.sort(key=lambda t:t[0]); beam=[s for _,s in scored[:12]]
    for s in beam[:4]:
        for remove in s:
            smaller=tuple(x for x in s if x!=remove)
            if smaller: patterns.append(smaller)
    patterns.extend(beam)
# Rank all candidate sets by predicted rounded error and reachable savings.
patterns=list(set(tuple(sorted(set(p))) for p in patterns if p and len(p)<=24))
patterns.sort(key=lambda p:(proxy(p)[0],-len(p)))
# Mix smaller and larger sets, instead of letting cheap tiny mutations monopolize.
queue=[]; seen=set()
for size in (2,3,4,6,8,12,16,20,24):
    eligible=[p for p in patterns if max(1,size-2)<=len(p)<=size]
    for p in eligible[:10]:
        if p not in seen:queue.append(p);seen.add(p)
for p in patterns:
    if p not in seen:queue.append(p);seen.add(p)

best=None
for deletions in queue:
    if len(manifest['trials'])>=80 or time.monotonic()>=deadline-115:break
    actions,(score,features)=compensation(deletions,maxbits=min(5,max(1,len(deletions)//3)))
    # Preserve best provisional shortlist only after completed broad/large screens.
    index=len(manifest['trials'])
    trialdir=HERE/f'trial_{index:03d}';trialdir.mkdir(exist_ok=True)
    path=trialdir/'candidate.py';path.write_text(make_source(deletions,actions))
    try:
        screen=evaluation(path,inputs_small)
        validation=evaluation(path,inputs_medium) if screen['evm_db'] < -56.6 and time.monotonic()<deadline-110 else None
        rec={'trial':index,'deletions':deletions,'observations':[n for col,n in actions if n!=one],
             'compensation':[{'column':col,'node':n,'kind':'ONE' if n==one else base.nodes[n].kind} for col,n in actions],
             'proxy_score':score,'proxy_features':features,'screen':screen,'validation':validation}
        manifest['trials'].append(rec)
        if validation and validation['evm_db'] < -57.62 and not dominated((validation['cost'],validation['evm_db'],validation['slots'])):
            if best is None or validation['evm_db'] < best[0]['validation']['evm_db'] or (validation['cost'] < best[0]['validation']['cost'] and validation['evm_db'] < -57.7):
                best=(rec,path)
    except Exception as exc:
        manifest['trials'].append({'trial':index,'deletions':deletions,'error':repr(exc)})
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if index%8==0: print('trial',index,'time_remaining',round(deadline-time.monotonic()),'best',None if best is None else best[0]['validation'],flush=True)

# Deadline excludes final verification. Every delivered change receives full
# gate-cost and EVM checks; otherwise the frozen, fully checked parent wins.
if best:
    rec,path=best
    try:
        cost=run_tool('gate_cost.py',path)
        perf=run_tool('eval.py',path)
        rec['complete']={'cost':cost,'performance':perf}
        objectives=(cost['gate_cost'],perf['evm_db'],cost['partial_product_count'])
        if perf['evm_db'] < -57.6 and not dominated(objectives) and cost['partial_product_count']==90-len(rec['deletions'])+len(rec['compensation']):
            chosen=path;manifest['outcome']='improved';manifest['final_objectives']=objectives
        else:
            chosen=PARENT;manifest['outcome']='verified_parent_no_eligible_improvement'
    except Exception as exc:
        manifest['verification_error']=repr(exc);chosen=PARENT;manifest['outcome']='verified_parent_after_failed_verification'
else:
    chosen=PARENT;manifest['outcome']='verified_parent_no_eligible_improvement'
if chosen==PARENT:
    manifest['final_objectives']=[959.2,-57.61668813404249,90]
    # Frozen parent was independently checked with authoritative tools at start.
manifest['elapsed_seconds']=time.monotonic()-clock['start']
manifest['complete_trials']=len(manifest['trials'])
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
import shutil
shutil.copyfile(chosen,ROOT/'generations/12/candidate_g0012_0006.py')
(HERE/'partial_product.complete').write_text('complete\n')
print(json.dumps({'outcome':manifest['outcome'],'objectives':manifest['final_objectives'],'trials':len(manifest['trials']),'elapsed':manifest['elapsed_seconds']}),flush=True)
