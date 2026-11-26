"""Budgeted deterministic wide partial-product search on fixed workload."""
import importlib.util, json, os, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic()
deadline=start+30*60
root=Path('/home/guoliang/multiplier')
exp=root/'experiments/3/candidate_g0003_0007'
sys.path.insert(0,os.environ.get('OPEN_QUESTION_SOLVER_ROOT','/home/guoliang/open_question_solver'))
sys.path.insert(0,str(root))
import eval as evaluator
parent_path=exp/'parent.py'
source=parent_path.read_text().replace('    def _product_columns(self,','    def _product_columns_parent(self,')
parent_module=evaluator.load_module(parent_path)
parent=parent_module.Candidate()
a,b,c,d,z,o=parent.setup()
columns=parent._product_columns(a,b,c,d,z,o)
assert sum(map(len,columns))==100
stim=np.load(root/'stimulus.npy',mmap_mode='r')
small=np.asarray(stim[::max(1,len(stim)//2048)][:2048],dtype=np.int64)
large=np.asarray(stim[19::max(1,len(stim)//12000)][:12000],dtype=np.int64)
base=parent_module.build_circuit()
def mse(circuit,data):
    reference=(data[:,0]*data[:,1]+data[:,2]*data[:,3])/128
    raw=np.asarray(circuit.simulate_many(data.tolist()))
    return float(np.mean((reference-np.floor(raw/128+.5))**2)),raw
baseline,raw=mse(base,small)
baseline_large,_=mse(base,large)
# Evaluate semantic original pre-compression nodes without an alternate stimulus.
values=[]
input_index={kind:0 for kind in ('IN_A','IN_B','IN_C','IN_D')}
for node in parent.nodes:
    kind=node.kind
    if kind=='ZERO':v=np.zeros(len(small),dtype=np.int64)
    elif kind=='ONE':v=np.ones(len(small),dtype=np.int64)
    elif kind.startswith('IN_'):
        bus={'IN_A':0,'IN_B':1,'IN_C':2,'IN_D':3}[kind]
        v=(small[:,bus]>>input_index[kind])&1
        input_index[kind]+=1
    else:
        x=[values[i] for i in node.inputs]
        if kind=='AND':v=x[0]&x[1]
        elif kind=='OR':v=x[0]|x[1]
        elif kind=='XOR':v=x[0]^x[1]
        elif kind=='NOT':v=1-x[0]
        elif kind=='MUX_XOR':v=x[4]^((x[0]&x[1])|(x[2]&x[3]))
        else:raise ValueError(kind)
    values.append(v)
slots=[(c,p,n) for c in range(3,11) for p,n in enumerate(columns[c]) if n!=z]
reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
ranking=[]
for c,p,n in slots:
    delta=(1<<c)*values[n]
    residual=reference-np.floor((raw-delta)/128+.5)
    crossing=float(np.mean(np.floor(raw/128+.5)!=np.floor((raw-delta)/128+.5)))
    ranking.append((float(np.mean(residual**2))-baseline-crossing*.0001,c,p,n,float(np.mean(delta))/128,crossing))
ranking.sort()
manifest={'seed':370007,'budget_seconds':1800,'start_monotonic':start,'deadline_monotonic':deadline,
 'workload':str(root/'stimulus.npy'),'original_column_sizes':[len(x) for x in columns],
 'parent':{'gate_cost':1063,'evm_db':-58.291617784559755,'partial_product_count':100,
           'screen_mse':baseline,'validation_mse':baseline_large},
 'ranked_slots':[{'column':c,'position':p,'node':n,'proxy_delta':v,'weighted_mean':m,'rounding_crossing':b} for v,c,p,n,m,b in ranking],
 'trials':[],'finalists':[]}
def persist(): (exp/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
def render(deleted,compensation):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
       '        """Delete original weighted slots; append local observation compensation."""',
       '        columns = self._product_columns_parent(a, b, c, d, zero, one)']
    for c,p in sorted(deleted,reverse=True):lines.append(f'        del columns[{c}][{p}]')
    for c,n in compensation:lines.append(f'        columns[{c}].append({n})')
    lines.extend(['        return columns',''])
    return source.replace('def build_circuit():','\n'.join(lines)+'\ndef build_circuit():')
def proxy(deleted,comp):
    delta=sum(((1<<c)*values[columns[c][p]] for c,p in deleted),np.zeros(len(small),dtype=np.int64))
    for c,n in comp:delta-=(1<<c)*values[n]
    residual=reference-np.floor((raw-delta)/128+.5)
    error=float(np.mean(residual**2))
    return error + .0001*len(comp)-.000015*len(deleted),{'mse':error,'bias':float(np.mean(delta))/128,'variance':float(np.var(delta/128)),'rounding_crossing':float(np.mean(np.floor(raw/128+.5)!=np.floor((raw-delta)/128+.5)))}
def compensate(deleted):
    retained={n for c,p,n in slots if (c,p) not in deleted}
    observations=sorted(retained)
    target=sum(((1<<c)*values[columns[c][p]] for c,p in deleted),np.zeros(len(small),dtype=np.int64))
    observations=sorted(observations,key=lambda n:-abs(np.mean((values[n]-values[n].mean())*(target-target.mean()))))[:25]
    output=[]
    best,info=proxy(deleted,output)
    permitted=sorted({c for c,p in deleted if c>=3}|{min(10,c+1) for c,p in deleted}|{6,7,8})
    for i in range(min(8,len(deleted))):
        if time.monotonic()>=deadline:break
        improved=(best,None,None)
        for col in permitted:
            if time.monotonic()>=deadline:break
            for node in observations:
                score,record=proxy(deleted,output+[(col,node)])
                if score<improved[0]-1e-10:improved=(score,(col,node),record)
        if improved[1] is None:break
        best,action,info=improved
        output.append(action)
    return output,best,info
rng=random.Random(370007)
ranked=[(c,p) for v,c,p,n,m,b in ranking]
proposals=[]
for size in (1,2,3,4,5,7,9,12,16,20,24):
    if time.monotonic()>=deadline:break
    for offset in (0,2,5):proposals.append(tuple(sorted(ranked[offset:offset+size])))
    for limit in (4,5,6,7,8,9,10):
        proposals.append(tuple(sorted((c,p) for v,c,p,n,m,b in ranking if c<=limit)[:size]))
    for restart in range(3):
        pool=[x for x in ranked if x[0]<=min(10,4+size//3)]
        if len(pool)>=size:proposals.append(tuple(sorted(rng.sample(pool,size))))
    groups={}
    for c,p,n in slots:groups.setdefault(n,[]).append((c,p))
    for group in groups.values():
        if len(group)>1:proposals.append(tuple(sorted(group[:size])))
for proposal in list(proposals):
    if time.monotonic()>=deadline:break
    if len(proposal)>5:
        for k in (1,2):proposals.append(tuple(sorted(sorted(proposal,key=lambda x:next(r[0] for r in ranking if r[1:3]==x))[:-k])))
# Interleave progressively widened deletion sizes to keep the 80-trial cap diverse.
proposals.sort(key=lambda group:(min(6,len(group)//4), len(group)%4, sum(c for c,p in group)%7))
manifest['proposed_sets']=len(proposals)
persist()
seen=set()
for deleted in proposals:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
    if not deleted or len(deleted)>24 or deleted in seen:continue
    seen.add(deleted)
    comp,priority,prediction=compensate(deleted)
    if time.monotonic()>=deadline:break
    for variant in ([comp,[]] if comp else [[]]):
        if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
        index=len(manifest['trials'])
        folder=exp/'trials'/f'{index:03d}'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'candidate.py'
        path.write_text(render(deleted,variant))
        record={'id':index,'deleted_original_slots':[list(x) for x in deleted],
          'observations':sorted({n for c,n in variant}),'compensation_bits':[list(x) for x in variant],
          'seed':370007,'proxy_priority':priority,'proxy':prediction}
        try:
            circuit=evaluator.load_module(path).build_circuit()
            circuit.validate()
            record['gate_cost']=circuit.gatecost().total
            record['partial_product_count']=circuit.partial_product_count
            record['screen_mse'],_=mse(circuit,small)
            if record['screen_mse']<baseline*1.55 and record['gate_cost']<1063 and time.monotonic()<deadline:
                record['validation_mse'],_=mse(circuit,large)
                if record['validation_mse']<baseline_large*1.38:manifest['finalists'].append(index)
        except Exception as exc:record['failure']=repr(exc)
        manifest['trials'].append(record)
        persist()
manifest['stop_monotonic']=time.monotonic()
manifest['stop_reason']='deadline' if time.monotonic()>=deadline else 'trial_cap' if len(manifest['trials'])>=80 else 'exhausted'
persist()
print(json.dumps({'trials':len(manifest['trials']),'finalists':manifest['finalists'],'stop':manifest['stop_reason'],'elapsed':time.monotonic()-start}))
