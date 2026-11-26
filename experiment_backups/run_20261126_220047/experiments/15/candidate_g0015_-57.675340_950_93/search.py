"""Bounded deterministic weighted partial-product deletion search."""
import json, time, pathlib, importlib.util, sys, random, subprocess, os
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); H=R/'experiments/15/candidate_g0015_0001'
d=json.loads((H/'deadline.json').read_text()); start,deadline,seed=d['start'],d['deadline'],d['seed']; rng=random.Random(seed)
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
p=H/'parent.py'; spec=importlib.util.spec_from_file_location('parent',p); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
parent=mod.Candidate(); args=parent.setup(); cols=parent._product_columns_before_compensation(*args)
slots=[(i,j,n) for i in range(4,11) for j,n in enumerate(cols[i]) if n not in (parent._zero,parent._one)]
source=p.read_text();prefix=source[:source.index('    def _product_columns(self, a, b, c, d, zero, one):')];suffix='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
pop=[r['objectives'] for r in json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']]
manifest={'start':start,'deadline':deadline,'seed':seed,'parent':{'gate_cost':950.,'evm_db':-57.67533952310306,'partial_product_count':93},'original_columns':{str(i):[(j,n,parent.nodes[n].kind) for j,n in enumerate(cols[i])] for i in range(4,11)},'population':pop,'trials':[]}
(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
data=np.load(R/'stimulus.npy',mmap_mode='r'); idx=np.arange(0,len(data),max(1,len(data)//8192))[:8192];idx2=np.arange(7,len(data),max(1,len(data)//32768))[:32768]
inputs=[tuple(map(int,row)) for row in data[idx]]; reference=(data[idx,0].astype(np.int64)*data[idx,1]+data[idx,2]*data[idx,3]).astype(np.int64)
parent._columns=[list(bucket) for bucket in cols];parent.partial_product_count=sum(map(len,cols));parent._compress_columns();parent._build_outputs();raw0=np.array(parent.simulate_many(inputs),dtype=np.int64)
nodes=set(n for _,_,n in slots)|set(parent.input_ids);bits={n:[] for n in nodes}
for start_idx in range(0,len(inputs),64):
    batch=inputs[start_idx:start_idx+64];v=_simulate_packed_values(parent,batch,input_width=9)
    for n in nodes:bits[n].extend((v[n]>>k)&1 for k in range(len(batch)))
bits={n:np.array(x,dtype=np.int64) for n,x in bits.items()};vec={(i,j):bits[n]*(1<<i) for i,j,n in slots};keys_all=list(vec)
rank=sorted(keys_all,key=lambda k:(float(np.var(vec[k])),k[0],k[1]));observations=list(dict.fromkeys(n for i,j,n in slots if i<=8))+parent.input_ids

def mse(raw):
    e=np.floor_divide(raw+64,128)*128-reference
    return float(np.mean(e.astype(np.float64)**2))
def compensation(keys):
    removed={cols[i][j] for i,j in keys};available=[n for n in observations if n not in removed and (n in parent.input_ids or any(n in bucket for bucket in cols))]
    raw=raw0-sum((vec[k] for k in keys),np.zeros(len(raw0),dtype=np.int64));terms=[];score=mse(raw)
    for step in range(5):
        if time.monotonic()>=deadline-100:break
        candidates=[]
        for col in range(4,11):
            for n in [parent._one]+available[:30]:
                if (col,n) in terms:continue
                new=mse(raw+(1<<col)*(1 if n==parent._one else bits[n]));candidates.append((new,col,n))
        new,col,n=min(candidates)
        if new>=score-1:break
        terms.append((col,n));score=new;raw=raw+(1<<col)*(1 if n==parent._one else bits[n])
    return terms,score

def render(keys,terms):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):','        """Delete original slots and add explicit local weighted compensation."""','        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for i,j in sorted(keys,reverse=True):lines.append(f'        del columns[{i}][{j}]')
    for col,n in terms:
        if n==parent._one:expr='one'
        elif n in parent.input_ids:
            i=parent.input_ids.index(n);expr=f'{"abcd"[i//9]}[{i%9}]'
        else:
            i,j=next((i,j) for i,bucket in enumerate(cols) for j,v in enumerate(bucket) if v==n and (i,j) not in keys)
            expr=f'columns[{i}][{j-sum(1 for x,y in keys if x==i and y<j)}]'
        lines.append(f'        columns[{col}].append({expr})')
    return prefix+'\n'.join(lines)+'\n        return columns\n'+suffix

def screening(circuit,index):
    sample=data[index];pred=np.array(circuit.simulate_many([tuple(map(int,row)) for row in sample]),dtype=np.int64)
    ref=(sample[:,0].astype(np.int64)*sample[:,1]+sample[:,2]*sample[:,3]).astype(np.float64)/128
    error=ref-np.floor(pred/128+0.5)
    return float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref)))
def dominates(x,y):return all(a<=b+1e-8 for a,b in zip(x,y)) and any(a<b-1e-8 for a,b in zip(x,y))
visited=set();beam=[tuple()];best=None;trial=0
while time.monotonic()<deadline-110 and trial<80:
    depth=min(24,trial//8+1);sets=[]
    for key in rank[:min(len(rank),16+depth*3)]:
        for old in beam[:6]:
            if key not in old and len(old)<24:sets.append(tuple(sorted((*old,key))))
    for _ in range(18):
        n=min(24,max(1,depth+rng.randrange(-1,3)));mode=rng.randrange(4)
        group=([k for k in keys_all if k[0] in (4+depth%7, min(10,5+depth%7))] if mode==0 else rank[:min(len(rank),n*4)] if mode==1 else [k for k in keys_all if k[0]%2==depth%2] if mode==2 else keys_all)
        sets.append(tuple(sorted(rng.sample(group,min(n,len(group))))))
    proposals=[]
    for keys in sets:
        if time.monotonic()>=deadline-110:break
        if keys in visited or not keys:continue
        visited.add(keys);removed=sum((vec[k] for k in keys),np.zeros(len(raw0),dtype=np.int64))
        proxy=mse(raw0-removed)+.06*float(np.var(removed))+.1*float(np.mean(removed))**2-50*len(keys)
        proposals.append((proxy,keys))
    if not proposals:break
    follow=[]
    for proxy,keys in sorted(proposals)[:min(11,80-trial)]:
        if time.monotonic()>=deadline-100:break
        terms,estimate=compensation(keys)
        if time.monotonic()>=deadline-95:break
        directory=H/f'trial_{trial:03d}';directory.mkdir(exist_ok=True);path=directory/'candidate.py';path.write_text(render(keys,terms))
        spec=importlib.util.spec_from_file_location(f'trial_{trial}',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        circuit=module.build_circuit();circuit.validate();cost=float(circuit.gatecost().total);count=circuit.partial_product_count
        broad=screening(circuit,idx)
        record={'id':trial,'deletions':keys,'observations':[n for col,n in terms if n!=parent._one],'compensation':terms,'proxy':proxy,'estimated_mse':estimate,'gate_cost':cost,'partial_product_count':count,'broad_evm_db':broad}
        if broad < -57.44 and cost<1060 and time.monotonic()<deadline-85:
            validation=screening(circuit,idx2);record['validation_evm_db']=validation
            if validation < -57.5 and time.monotonic()<deadline-65:
                env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
                result=subprocess.run([sys.executable,str(R/'eval.py'),str(path),'--stimulus-file',str(R/'stimulus.npy')],capture_output=True,text=True,timeout=min(65,max(1,deadline-time.monotonic()-15)),env=env)
                if result.returncode==0:
                    full=json.loads(result.stdout);record['complete_metrics']=full;objectives=[cost,full['evm_db'],count];record['objectives']=objectives
                    record['nondominated']=full['evm_db'] < -57.6 and not any(dominates(x,objectives) for x in pop)
                    if record['nondominated'] and (best is None or cost<best['gate_cost'] or cost==best['gate_cost'] and full['evm_db']<best['objectives'][1]):best=record
                else:record['eval_error']=result.stderr
        manifest['trials'].append(record);manifest['best']=best;(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        follow.append((estimate-75*len(keys),keys));trial+=1
        print('trial',trial,'removed',len(keys),'comp',len(terms),'cost',cost,'broad',round(broad,4),'best',None if best is None else best['id'],flush=True)
        if trial>=80:break
    beam=[k for _,k in sorted(follow)[:5]]
    for keys in list(beam):
        if len(keys)>2:beam.append(tuple(k for k in keys if k!=rng.choice(keys)))
    if not beam:beam=[tuple()]
manifest['finished_at']=time.monotonic();manifest['best']=best;(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('FINISHED',trial,'best',None if best is None else best['id'],flush=True)
