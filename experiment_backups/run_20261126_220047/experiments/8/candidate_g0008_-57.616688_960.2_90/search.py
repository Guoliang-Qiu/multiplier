"""Deterministic timed wide-deletion and local compensation search."""
import importlib.util, json, pathlib, random, sys, time
import numpy as np
H=pathlib.Path(__file__).resolve().parent
ROOT=H.parents[2]
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'open_question_solver')]
CLOCK=H/'search_clock.json'
def clock():
    if CLOCK.exists(): return json.loads(CLOCK.read_text())
    start=time.monotonic(); d=dict(start=start,deadline=start+1800,budget_seconds=1800)
    CLOCK.write_text(json.dumps(d,indent=2)+'\n');return d
def module(path):
    spec=importlib.util.spec_from_file_location('frozen_parent',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def circuit(parent,deleted=(),actions=(),capture=False):
    class Trial(parent.Candidate):
        def _product_columns(self,a,b,c,d,zero,one):
            cols=super()._product_columns(a,b,c,d,zero,one)
            if capture:self.original=[tuple(col) for col in cols]
            for col,pos in sorted(deleted,reverse=True):del cols[col][pos]
            for col,op,x,y in actions:
                n=one if op=='ONE' else x if op=='SIGNAL' else self._not(x) if op=='NOT' else self._gate(op,x,y)
                cols[col].append(n)
            return cols
    c=Trial()._build_circuit();return c
def vectors(c,s,targets=None):
    v=[None]*len(c.nodes);n=len(s)
    for bit,i in enumerate(c.input_ids):v[i]=((s[:,bit//9]>>(bit%9))&1).astype(np.uint8)
    for i,node in enumerate(c.nodes):
        if v[i] is not None:continue
        k=node.kind
        if k=='ZERO':v[i]=np.zeros(n,dtype=np.uint8)
        elif k=='ONE':v[i]=np.ones(n,dtype=np.uint8)
        elif k=='NOT':v[i]=1-v[node.inputs[0]]
        else:
            x=[v[j] for j in node.inputs]
            if k=='AND':v[i]=x[0]&x[1]
            elif k=='OR':v[i]=x[0]|x[1]
            elif k=='XOR':v[i]=x[0]^x[1]
            elif k=='MUX_XOR':v[i]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
            else:raise ValueError(k)
    if targets is not None:return {i:v[i] for i in targets}
    raw=np.zeros(n,dtype=np.int64)
    for bit,i in enumerate(c.output_ids):raw+=v[i].astype(np.int64)<<bit
    raw-=((raw&(1<<18))!=0).astype(np.int64)<<19
    return raw
def score(raw,s):
    ref=s[:,0]*s[:,1]+s[:,2]*s[:,3]
    error=ref-np.floor(raw/128.+.5)*128
    return float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref)))
def main():
    deadline=clock()['deadline']
    if time.monotonic()>=deadline:print('deadline expired');return
    p=module(H/'parent.py');base=circuit(p,capture=True);cols=base.original
    workload=np.load(ROOT/'stimulus.npy',mmap_mode='r');small=np.asarray(workload[::128]);large=np.asarray(workload[::16]);original=vectors(base,small)
    keys=[(c,i) for c in range(11) for i,x in enumerate(cols[c]) if x not in (base._zero,base._one)]
    nodes={k:cols[k[0]][k[1]] for k in keys};bit=vectors(base,small,list(set(nodes.values())))
    ref=small[:,0]*small[:,1]+small[:,2]*small[:,3];err=original-ref
    weighted={k:bit[nodes[k]].astype(np.int64)*(1<<k[0]) for k in keys}
    rank=sorted(keys,key=lambda k:(np.mean((err-weighted[k])**2),-k[0],k[1]))
    rng=random.Random(271828)
    archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
    population=[r['objectives'] for r in archive['records']]
    for f in (ROOT/'generations').glob('*/candidate*.json'):
        try:
            v=json.loads(f.read_text()).get('objectives',[])
            if len(v)==3:population.append(v)
        except (ValueError,KeyError):pass
    manifest={'clock':clock(),'seed':271828,'parent':{'gate_cost':base.gatecost().total,'partial_product_count':base.partial_product_count,'small_evm':score(original,small),'full_evm':-57.61668813404249},'original_columns':{str(c):list(cols[c]) for c in range(11)},'population_objectives':population,'trials':[],'best':None}
    path=H/'manifest.json';path.write_text(json.dumps(manifest,indent=2)+'\n')
    plans=[]
    for size in (1,2,3,4,6,8,10,12,16,20,24):
        plans.append(tuple(rank[:size]))
        for low in range(4,9):
            row=[k for k in rank if low<=k[0]<=min(10,low+2)]
            if len(row)>=size:plans.append(tuple(row[:size]))
        if size>=4:
            plans.append(tuple(sorted(keys)[:size]))
            plans.append(tuple(sorted(keys,key=lambda k:abs(np.mean(weighted[k])))[:size]))
            plans.append(tuple(sorted(keys,key=lambda k:-list(nodes.values()).count(nodes[k]))[:size]))
    chosen=tuple(rank[:2])
    for t in range(160):
        if time.monotonic()>=deadline-90:break
        change=list(chosen)
        if change and rng.random()<.3:change.pop(rng.randrange(len(change)))
        else:
            k=rng.choice(rank[:min(len(rank),40+t//4)])
            if k not in change and len(change)<24:change.append(k)
        if not change:continue
        old=sum((weighted[k] for k in chosen),np.zeros(len(small),dtype=np.int64));new=sum((weighted[k] for k in change),np.zeros(len(small),dtype=np.int64))
        if np.mean((err-new)**2)-30*len(change)<np.mean((err-old)**2)-30*len(chosen) or rng.random()<.07:chosen=tuple(sorted(change))
        if t%5==0:plans.append(chosen)
    seen=set();plans=[tuple(sorted(x)) for x in plans if x and not (tuple(sorted(x)) in seen or seen.add(tuple(sorted(x))))]
    plans.sort(key=lambda x:(len(x)//4,np.mean((err-sum((weighted[k] for k in x),np.zeros(len(small),dtype=np.int64)))**2)-30*len(x)))
    for deletion in plans:
        if time.monotonic()>=deadline-75 or len(manifest['trials'])>=80:break
        deleted=set(deletion);model=original-sum((weighted[k] for k in deleted),np.zeros(len(small),dtype=np.int64));residual=ref-model
        ids=list(dict.fromkeys(nodes[k] for k in rank if k not in deleted and 4<=k[0]<=10))[:45]
        ids.sort(key=lambda i:-abs(float(np.dot(bit[i].astype(np.float64)-bit[i].mean(),residual))))
        atoms=[('ONE',1,0,np.ones(len(small),dtype=np.uint8))]+[('SIGNAL',i,0,bit[i]) for i in ids]+[('NOT',i,0,1-bit[i]) for i in ids[:14]]
        for index,x in enumerate(ids[:12]):
            for y in ids[index+1:12]:
                atoms.extend((op,x,y,z) for op,z in (('AND',bit[x]&bit[y]),('OR',bit[x]|bit[y]),('XOR',bit[x]^bit[y])))
        actions=[];proxy=np.array(model,copy=True)
        for step in range(min(8,max(1,len(deleted)//2))):
            if time.monotonic()>=deadline-75:break
            prior=np.mean((ref-np.floor(proxy/128.+.5)*128)**2)
            best=None
            for col in range(4,11):
                for op,x,y,z in atoms:
                    e=ref-np.floor((proxy+z.astype(np.int64)*(1<<col))/128.+.5)*128
                    v=float(np.mean(e*e))+(2 if op in ('ONE','SIGNAL') else 15)+5*len(actions)
                    if best is None or v<best[0]:best=(v,col,op,x,y,z)
            v,col,op,x,y,z=best
            if v>=prior-1:break
            actions.append((col,op,x,y));proxy+=z.astype(np.int64)*(1<<col)
        try:
            trial=circuit(p,deleted,actions)
            cost=trial.gatecost().total;evm=score(vectors(trial,small),small)
            record={'deletions':list(sorted(deleted)),'compensation':actions,'proxy_mse':float(np.mean((ref-np.floor(proxy/128.+.5)*128)**2)),'small_evm':evm,'gate_cost':cost,'partial_product_count':trial.partial_product_count,'seed':271828}
            nondominated=not any(all(a<=b+1e-8 for a,b in zip(q,[cost,evm,trial.partial_product_count])) and any(a<b-1e-8 for a,b in zip(q,[cost,evm,trial.partial_product_count])) for q in population)
            if evm<-57.58 and cost<960.2 and nondominated:
                record['large_evm']=score(vectors(trial,large),large)
                if record['large_evm']<-57.6 and (manifest['best'] is None or (cost,evm,trial.partial_product_count)<tuple(manifest['best'][key] for key in ('gate_cost','small_evm','partial_product_count'))):manifest['best']=record
            manifest['trials'].append(record)
        except Exception as ex:manifest['trials'].append({'deletions':list(sorted(deleted)),'compensation':actions,'failure':repr(ex)})
        path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('trials',len(manifest['trials']),'remaining',deadline-time.monotonic(),'best',manifest['best'])
if __name__=='__main__':main()
