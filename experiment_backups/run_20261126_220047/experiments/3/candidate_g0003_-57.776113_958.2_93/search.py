"""Deterministic 30-minute wide-slot search on the fixed evaluator workload."""
import json, random, sys, time
from pathlib import Path
start=time.monotonic()
deadline=start+30*60
root=Path('/home/guoliang/multiplier')
dir=root/'experiments/3/candidate_g0003_0002'
sys.path[:0]=[str(root),'/home/guoliang/open_question_solver']
import numpy as np
import gate_cost, eval as evaluator
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
seed=30912
rng=random.Random(seed)
text=(dir/'parent.py').read_text()
Parent=evaluator.load_module(dir/'parent.py').Candidate
class Inspection(Parent):
    def _product_columns(self,a,b,c,d,z,o):
        self.original=self._product_columns_before_compensation(a,b,c,d,z,o)
        return super()._product_columns(a,b,c,d,z,o)
model=Inspection()._build_circuit()
columns=model.original
slots=[(c,p,n) for c,col in enumerate(columns[:11]) for p,n in enumerate(col) if c>=4 and n not in (model._zero,model._one)]
samples=np.load(root/'stimulus.npy',mmap_mode='r')
small=np.asarray(samples[np.linspace(0,len(samples)-1,2048,dtype=np.int64)])
large=np.asarray(samples[np.linspace(0,len(samples)-1,16384,dtype=np.int64)])
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128.
parent_raw=np.asarray(model.simulate_many(small.tolist()),dtype=np.int64)
parent_mse=float(np.mean((ref-np.floor(parent_raw/128.+.5))**2))
needed={n for c,p,n in slots}|set(model.input_ids)|{model._one}
semantic={n:np.zeros(len(small),dtype=np.int32) for n in needed}
for offset in range(0,len(small),64):
    block=small[offset:offset+64].tolist()
    packed=_simulate_packed_values(model,block,input_width=9)
    for n in needed:
        semantic[n][offset:offset+len(block)]=[(packed[n]>>i)&1 for i in range(len(block))]
lookup={(c,p):n for c,p,n in slots}
def loss(deletions):
    total=np.zeros(len(small),dtype=np.int32)
    for c,p in deletions: total+=(1<<c)*semantic[lookup[c,p]]
    return total
def mse(delta):
    return float(np.mean((ref-np.floor((parent_raw+delta)/128.+.5))**2))
def proxy(s):
    x=loss(s)
    boundary=np.mean(np.floor((parent_raw-x)/128.+.5)!=np.floor(parent_raw/128.+.5))
    return mse(-x)+.000003*float(np.var(x))+.0000002*float(np.mean(x)**2)+.0005*boundary-.0003*len(s)
occ={}
for c,p,n in slots:occ.setdefault(n,[]).append((c,p))
keys=[(c,p) for c,p,n in slots]
sets=[]
for size in (1,2,3,4,5,6,8,10,12,16,20,24):
    for basis in (slots,sorted(slots,key=lambda t:(t[0],abs(float(np.mean(semantic[t[2]]))-.5),t[1]))):
        sets.append(tuple(sorted((c,p) for c,p,n in basis[:size])))
    for col in (4,5,6,7,8):
        sets.append(tuple(sorted((c,p) for c,p,n in slots if col<=c<=col+3)[:size]))
    for repeated in occ.values():
        if len(repeated)>1: sets.append(tuple(sorted(repeated[:size])))
for restart in range(10):
    if time.monotonic()>=deadline:break
    current=set(rng.sample(keys,1+restart%3))
    for iteration in range(24):
        if time.monotonic()>=deadline:break
        alternatives=[k for k in rng.sample(keys,min(len(keys),16)) if k not in current]
        if alternatives:current.add(min(alternatives,key=lambda k:proxy(current|{k})))
        if iteration in (2,4,7,11,15,19,23):sets.append(tuple(sorted(current)))
        if iteration%5==4 and len(current)>3:
            current.remove(min(current,key=lambda k:proxy(current-{k})))
sets=list(dict.fromkeys(s for s in sets if s and len(s)<=24))
ranked=sorted(sets,key=proxy)
shortlist=list(dict.fromkeys(ranked[:35]+[s for s in sets if len(s)>=10][:30]))
observations=sorted(needed-{model._one},key=lambda n:(model.nodes[n].kind not in ('IN_A','IN_B','IN_C','IN_D'),-sum(n in col for col in columns),n))[:35]
anchor=text.index('    def _product_columns(self, a, b, c, d, zero, one):')
tail=text.index('\ndef build_circuit():',anchor)
def render(deletions,actions):
    src='    def _product_columns(self, a, b, c, d, zero, one):\n        """Remove original slots and append local pre-compression compensation."""\n        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)\n'
    for n in sorted({n for c,n in actions if n not in model.input_ids and n!=model._one}):
        c,p=next((c,p) for c,col in enumerate(columns) for p,v in enumerate(col) if v==n)
        src+=f'        observation_{n} = columns[{c}][{p}]\n'
    for c,p in sorted(deletions,reverse=True):src+=f'        del columns[{c}][{p}]\n'
    for c,n in actions:
        if n==model._one:expr='one'
        elif n in model.input_ids:
            i=model.input_ids.index(n);expr=f'{"abcd"[i//9]}[{i%9}]'
        else:expr=f'observation_{n}'
        src+=f'        columns[{c}].append({expr})\n'
    return text[:anchor]+src+'        return columns\n'+text[tail:]
pop=[]
for path in root.glob('generations/*/*.json'):
    try:
        data=json.loads(path.read_text());o=data.get('objectives') or data.get('metrics',{}).get('objectives')
        if o and len(o)==3:pop.append((o,str(path)))
    except (ValueError,TypeError):pass
for record in json.loads((root/'generations/pareto_archive/archive.json').read_text())['records']:
    pop.append((record['objectives'],record['source_path']))
def dominated(o):return any(all(a<=b+1e-9 for a,b in zip(point,o)) for point,path in pop)
manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':958.2,'evm_db':-57.77611271366918,'partial_product_count':93},'original_columns':[[{'column':c,'position':p,'node':n,'kind':model.nodes[n].kind} for p,n in enumerate(col)] for c,col in enumerate(columns)],'population':pop,'trials':[],'best':None}
(dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
trial=0
for deletions in shortlist:
    if time.monotonic()>=deadline-65 or trial>=80:break
    removed=loss(deletions)
    choices=[((),mse(-removed))]
    delta=-removed.copy()
    for step in range(3):
        if time.monotonic()>=deadline-65:break
        prospects=[]
        for c in range(4,11):
            for n in [model._one]+observations[:28]:
                value=mse(delta+(1<<c)*semantic[n]);prospects.append((value+.0004*(step+1),c,n,value))
        _,c,n,value=min(prospects)
        if value>=choices[-1][1]-.0002:break
        delta+=(1<<c)*semantic[n]
        choices.append((choices[-1][0]+((c,n),),value))
    for bit in (4,5,6,7,8,9,10):
        if time.monotonic()>=deadline-65:break
        choices.append((((bit,model._one),),mse(-removed+(1<<bit))))
    for actions,estimated in sorted(choices,key=lambda v:v[1]+.0004*len(v[0]))[:2]:
        if time.monotonic()>=deadline-65 or trial>=80:break
        td=dir/f'trial_{trial:03d}';td.mkdir(exist_ok=True)
        path=td/'candidate.py';path.write_text(render(deletions,actions))
        try:
            module=evaluator.load_module(path);cost=gate_cost.evaluate(module)
            assert cost['partial_product_count']==93-len(deletions)+len(actions)
            circuit=module.build_circuit();raw=np.asarray(circuit.simulate_many(small.tolist()),dtype=np.int64)
            screen=float(np.mean((ref-np.floor(raw/128.+.5))**2))
            record={'trial':trial,'deletions':deletions,'observations':[{'column':c,'node':n,'kind':model.nodes[n].kind} for c,n in actions],'proxy':estimated,'set_proxy':proxy(deletions),'screen_mse':screen,'cost':cost,'path':str(path)}
            if screen<parent_mse*1.18 and cost['gate_cost']<970 and not dominated((cost['gate_cost'],-57.601,cost['partial_product_count'])):
                val=np.asarray(circuit.simulate_many(large.tolist()),dtype=np.int64)
                target=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128.
                record['validation_evm_db']=float(20*np.log10(np.linalg.norm(target-np.floor(val/128.+.5))/np.linalg.norm(target)))
                if record['validation_evm_db']<-57.62 and not dominated((cost['gate_cost'],record['validation_evm_db']+.05,cost['partial_product_count'])):
                    best=manifest['best']
                    if best is None or cost['gate_cost']+.8*cost['partial_product_count']+40*(record['validation_evm_db']+57.6)<best['cost']['gate_cost']+.8*best['cost']['partial_product_count']+40*(best['validation_evm_db']+57.6):manifest['best']=record
            manifest['trials'].append(record)
        except Exception as exc:manifest['trials'].append({'trial':trial,'error':repr(exc),'deletions':deletions,'path':str(path)})
        (td/'result.json').write_text(json.dumps(manifest['trials'][-1],indent=2))
        trial+=1
        (dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['elapsed_seconds']=time.monotonic()-start;manifest['trial_count']=trial
(dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'elapsed_seconds':manifest['elapsed_seconds'],'trial_count':trial,'best':manifest['best']}))
