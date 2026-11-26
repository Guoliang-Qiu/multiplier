"""Wide deletion / local compensation deterministic bounded search on fixed stimulus."""
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np
from search import ROOT, deadline, within_budget

SOLVER = '/home/guoliang/open_question_solver'
sys.path.insert(0, SOLVER)
sys.path.insert(0, str(ROOT.parent.parent.parent))
import eval as evaluator
PARENT = (ROOT / 'parent.py').read_text()
PARENT_STAGE = PARENT[PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):'):PARENT.index('\ndef build_circuit():')]
PREFIX = PARENT[:PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):')] + PARENT_STAGE.replace('    def _product_columns(self, a, b, c, d, zero, one):', '    def _parent_product_layout(self, a, b, c, d, zero, one):', 1)
SUFFIX = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
RNG = np.random.default_rng(140004)
manifest = {'seed': 140004, 'start': json.loads((ROOT/'search_clock.json').read_text())['start'], 'deadline':deadline,
            'parent': {'gate_cost':986.2,'evm_db':-57.90019115841574,'partial_product_count':92},'trials':[]}
samples = np.load('/home/guoliang/multiplier/stimulus.npy',mmap_mode='r')
index = np.unique(np.r_[np.arange(0,len(samples),640),np.arange(110, len(samples),1013)])
inputs = np.asarray(samples[index],dtype=np.int64)
ref = (inputs[:,0]*inputs[:,1]+inputs[:,2]*inputs[:,3]).astype(np.float64)/128

def load(path):
    name='trial_'+str(time.monotonic_ns()); spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

parent = load(ROOT/'parent.py').Candidate()
a,b,c,d,z,o = parent.setup()
original = parent._product_columns(a,b,c,d,z,o)
original_count=sum(map(len,original))
assert original_count==92
# Vectorized semantic evaluation of original pre-compression observations; no alternative workload.
value=[None]*len(parent.nodes)
for ix,node in enumerate(parent.nodes):
    typ=node.kind
    if typ in ('ZERO','ONE'):value[ix]=np.full(len(inputs),typ=='ONE',dtype=np.bool_)
    elif typ.startswith('IN_'):
        bus='ABCD'.index(typ[-1]); bit=parent.input_ids.index(ix)%9
        value[ix]=((inputs[:,bus]>>bit)&1).astype(np.bool_)
    else:
        ins=[value[v] for v in node.inputs]
        if typ=='NOT':value[ix]=~ins[0]
        elif typ=='AND':value[ix]=ins[0]&ins[1]
        elif typ=='OR':value[ix]=ins[0]|ins[1]
        elif typ=='XOR':value[ix]=ins[0]^ins[1]
        elif typ=='MUX_XOR':value[ix]=ins[4]^((ins[0]&ins[1])|(ins[2]&ins[3]))
        else:raise ValueError(typ)
slots=[(col,pos) for col in range(4,11) for pos,node in enumerate(original[col]) if node!=o]
weighted={p: value[original[p[0]][p[1]]].astype(np.int16)*(1<<p[0]) for p in slots}
# Baseline has compressor/output approximations, so only use local arithmetic differences as a ranking proxy.
parent_full=load(ROOT/'parent.py').build_circuit()
baseline=np.asarray(parent_full.simulate_many(inputs.tolist()),dtype=np.int64)
print('slots',len(slots),'baseline subset',len(inputs),flush=True)

# Candidate corrections are explicit semantic observations (retained column node) or constants;
# unlike an opaque numeric output adjustment, every bit is inserted before compression.
features=[(col,pos,node) for col in range(4,11) for pos,node in enumerate(original[col]) if node!=o]
feature_values={(col,pos):value[node].astype(np.int16) for col,pos,node in features}

# Nearest residual action coordinate descent, with compact per-bit Boolean stumps and shared signals.
def proxy(deletions,comp):
    delta=sum((weighted[p] for p in deletions),np.zeros(len(inputs),dtype=np.int32))
    for source,col in comp:
        delta-= (1<<col)*(feature_values[source] if source is not None else 1)
    rounded=np.floor((baseline-delta)/128+.5)
    err=ref-rounded
    evm=20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref))
    crossings=int(np.count_nonzero(rounded!=np.floor(baseline/128+.5)))
    return float(evm),crossings,float(delta.mean()),float(delta.var())

def optimize(deletions):
    removed=set(deletions); options=[]
    for col,pos,node in features:
        if (col,pos) not in removed:
            for dest in range(4,11):
                if abs(dest-col)<=2:options.append(((col,pos),dest))
    options.extend((None,col) for col in range(4,11))
    selected=[]; score=proxy(deletions,selected)[0]
    for iteration in range(8):
        if not within_budget(80):break
        best=(score,None)
        for opt in options:
            if opt in selected:continue
            pred=proxy(deletions,selected+[opt])[0]
            # Require real rounding-quality gain; forbid compensation complexity with no gain.
            if pred < best[0]-0.0003:best=(pred,opt)
        if best[1] is None:break
        selected.append(best[1]);score=best[0]
    # Remove redundant compensation bits by backward deletion.
    for opt in selected.copy():
        if not within_budget(80):break
        candidate=selected.copy();candidate.remove(opt)
        if proxy(deletions,candidate)[0]<=score+0.0003:selected=candidate;score=proxy(deletions,selected)[0]
    return selected,proxy(deletions,selected)

def source(deletions,comp):
    bycol={}
    for col,pos in deletions:bycol.setdefault(col,[]).append(pos)
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted slots and insert local observation compensation."""',
           '        columns = self._parent_product_layout(a, b, c, d, zero, one)']
    for i,(obs,col) in enumerate(comp):
        if obs is not None:lines.append(f'        observation_{i} = columns[{obs[0]}][{obs[1]}]')
    for col,positions in sorted(bycol.items()):
        for pos in sorted(positions,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    for i,(obs,col) in enumerate(comp):
        lines.append(f'        columns[{col}].append('+('one' if obs is None else f'observation_{i}')+')')
    lines.append('        return columns')
    return PREFIX+'\n'.join(lines)+'\n'+SUFFIX

archive=json.loads((ROOT.parent.parent.parent/'generations/pareto_archive/archive.json').read_text())['records']
population=[r['objectives'] for r in archive]
for p in (ROOT.parent.parent.parent/'generations/14').glob('*.json'):
    try:
        data=json.loads(p.read_text());v=data.get('objectives')
        if v:population.append(v)
    except (ValueError,TypeError):pass

def nondominated(cost,evm,count):
    return not any(x[0]<=cost+1e-8 and x[1]<=evm+1e-8 and x[2]<=count and
                   (x[0]<cost-1e-8 or x[1]<evm-1e-8 or x[2]<count) for x in population)

# Greedy expansion, seeded diverse contiguous/sparse/repeated-node patterns,
# and random-restart hill climbing; inexpensive proxy is never a complete verdict.
ranked=sorted(slots,key=lambda p:(p[0],float(np.std(weighted[p])),p[1]))
seeds=[[],[(4,p) for p in range(len(original[4])) if original[4][p]!=o],
       [p for p in ranked if p[0] in (4,6,8)][:12],
       [p for p in ranked if p[0] in (5,7,9)][:12]]
seeds += [list(RNG.choice(len(ranked),size=6,replace=False)) for _ in range(5)]
seeds = [([ranked[int(i)] for i in s] if s and isinstance(s[0],np.integer) else s) for s in seeds]
previous_path=ROOT/'manifest.json'
if previous_path.exists():
    previous=json.loads(previous_path.read_text())
    seen={tuple(tuple(p) for p in entry['deletions']) for entry in previous.get('trials',[]) if 'deletions' in entry}
    manifest['previous_trials']=previous.get('trials',[])
else:seen=set()
finalists=[]; trial_number=len(manifest.get('previous_trials',[]))

def trial(deletions):
    global trial_number
    deletions=tuple(sorted(set(deletions)))
    if not deletions or len(deletions)>24 or deletions in seen or trial_number>=80 or not within_budget(90):return None
    seen.add(deletions)
    comp,pr=optimize(deletions)
    # Proxy can be optimistic: keep broad error slack, but require meaningful original-slot savings.
    if pr[0]>-56.8:return pr[0]
    number=trial_number;trial_number+=1
    directory=ROOT/'trials'/f'{number:03d}';directory.mkdir(parents=True,exist_ok=True)
    path=directory/'candidate.py';path.write_text(source(deletions,comp))
    try:
        circuit=load(path).build_circuit();circuit.validate();cost=circuit.gatecost().total
        raw=np.asarray(circuit.simulate_many(inputs.tolist()),dtype=np.int64)
        error=ref-np.floor(raw/128+.5)
        small=20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref))
        entry={'path':str(path),'deletions':deletions,'compensation':[{'observation':obs,'column':col} for obs,col in comp],
               'proxy':{'evm_db':pr[0],'crossings':pr[1],'bias_raw':pr[2],'variance_raw':pr[3]},
               'subset_evm_db':float(small),'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
        if small<-57.4 and within_budget(55):
            validation_inputs=np.asarray(samples[::101],dtype=np.int64)
            validation_ref=(validation_inputs[:,0]*validation_inputs[:,1]+validation_inputs[:,2]*validation_inputs[:,3]).astype(np.float64)/128
            raw=np.asarray(circuit.simulate_many(validation_inputs.tolist()),dtype=np.int64)
            err=validation_ref-np.floor(raw/128+.5)
            entry['validation_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(validation_ref)))
            if entry['validation_evm_db']<-57.4 and nondominated(cost,entry['validation_evm_db'],circuit.partial_product_count):
                finalists.append(entry)
        manifest['trials'].append(entry)
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(number,len(deletions),len(comp),round(pr[0],3),round(small,3),cost,circuit.partial_product_count,flush=True)
        return float(small)
    except Exception as exc:
        manifest['trials'].append({'path':str(path),'exception':repr(exc),'deletions':deletions})
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('failed',repr(exc),flush=True)
        return None

# Order the greedy frontier via weighted residual, rounding crossings, and cost/slot savings.
def priority(ds):
    if not ds:return 0
    delta=sum((weighted[p] for p in ds),np.zeros(len(inputs),dtype=np.int32))
    residual=baseline-delta
    rounded=np.floor(residual/128+.5)
    err=ref-rounded
    pred=float(np.mean(err*err))
    return pred + .00004*len(ds) - .00006*sum(original[c][p] not in (z,o) for c,p in ds) + .00000002*float(delta.var())

for restart in range(35):
    if not within_budget(100) or trial_number>=80:break
    active=list(seeds[restart%len(seeds)]) if restart<len(seeds) else list(dict.fromkeys(ranked[int(i)] for i in RNG.choice(len(ranked),size=RNG.integers(2,9),replace=False)))
    active=list(dict.fromkeys(active))[:24]
    for step in range(25):
        if not within_budget(100) or trial_number>=80:break
        if active:trial(active)
        if len(active)>=24:break
        remaining=[p for p in ranked if p not in active]
        if not remaining:break
        # Seeded frontier: mixed contiguous low, sparse weights and nonlinear proxy local neighbors.
        candidates=remaining if step<5 else [remaining[int(i)] for i in RNG.choice(len(remaining),size=min(16,len(remaining)),replace=False)]
        scored=sorted(((priority(active+[p]),p) for p in candidates),key=lambda v:v[0])
        choice=scored[min(restart%4,len(scored)-1)][1]
        active.append(choice)
        if len(active)>7 and step%4==3:
            # Backward deletion: remove the least helpful selected slot, if lower proxy score.
            best=min((priority(active[:i]+active[i+1:]),i) for i in range(len(active)))
            if best[0]<priority(active)-.002:active.pop(best[1])

manifest['search_end']=time.monotonic()
manifest['trial_count']=trial_number
manifest['finalists']=finalists
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('FINALISTS',json.dumps(finalists),flush=True)
