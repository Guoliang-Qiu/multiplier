"""Deterministic fixed-workload wide partial-product search with persistent deadline."""
import importlib.util, json, math, pathlib, random, time
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/10/candidate_g0010_0001'
start_data=json.loads((EXP/'deadline.json').read_text()); start=start_data['start'];deadline=start_data['deadline'];seed=10010001
rng=random.Random(seed)
spec=importlib.util.spec_from_file_location('parent',EXP/'parent.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r');small=np.asarray(samples[::1024],dtype=np.int64);large=np.asarray(samples[511::64],dtype=np.int64)
front=[tuple(r['objectives']) for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]

def values(nodes,inputs):
    v=[]; n=len(inputs)
    for i,node in enumerate(nodes):
        k=node.kind; x=node.inputs
        if k=='ZERO': z=np.zeros(n,dtype=np.uint8)
        elif k=='ONE': z=np.ones(n,dtype=np.uint8)
        elif k.startswith('IN_'):z=((inputs[:,'ABCD'.index(k[-1])]>>((i-2)%9))&1).astype(np.uint8)
        elif k=='NOT':z=1-v[x[0]]
        elif k=='AND':z=v[x[0]]&v[x[1]]
        elif k=='OR':z=v[x[0]]|v[x[1]]
        elif k=='XOR':z=v[x[0]]^v[x[1]]
        elif k=='MUX_XOR':z=v[x[4]]^((v[x[0]]&v[x[1]])|(v[x[2]]&v[x[3]]))
        else:raise ValueError(k)
        v.append(z)
    return v

def raw(c,inp):
    v=values(c.nodes,inp); out=np.zeros(len(inp),dtype=np.int64)
    for bit,i in enumerate(c.output_ids):out+=v[i].astype(np.int64)<<bit
    return np.where(out&(1<<18),out-(1<<19),out)

def score(c,inp):
    r=raw(c,inp);ideal=(inp[:,0]*inp[:,1]+inp[:,2]*inp[:,3])/128.
    return float(20*np.log10(np.linalg.norm(ideal-np.floor(r/128+0.5))/np.linalg.norm(ideal)))

probe=mod.Candidate();buses=probe.setup();columns=probe._product_columns(*buses)
original=[(col,pos,node) for col,bucket in enumerate(columns[:11]) for pos,node in enumerate(bucket) if col>=4 and node not in (probe._zero,probe._one)]
keys=[(col,pos) for col,pos,node in original];node_by_key={(col,pos):node for col,pos,node in original}
pv=values(probe.nodes,small);base=raw(mod.Candidate()._build_circuit(),small)
ideal=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128.
frequency={n:sum(n==nn for _,_,nn in original) for n in set(node_by_key.values())}
info={k:{'bias':float(pv[n].mean()*(1<<k[0])),'variance':float(pv[n].var()*(1<<(2*k[0]))),'cone':1/frequency[n]} for k,n in node_by_key.items()}
observations=[k for k in keys if k[0] in (4,5,6,7,8,9) and k[1]<6][:30]

class Trial(mod.Candidate):
    deleted=();compensations=()
    def _product_columns(self,a,b,c,d,zero,one):
        """Remove original weighted slots and insert local observations before compression."""
        cols=super()._product_columns(a,b,c,d,zero,one);original_cols=[list(bucket) for bucket in cols]
        for col,pos in sorted(self.deleted,reverse=True):cols[col].pop(pos)
        for col,kind,obs in self.compensations:
            source=original_cols[obs[0]][obs[1]] if obs is not None else one
            cols[col].append(self._not(source) if kind=='NOT' else source)
        return cols

def proxy(deleted):
    bias=sum(info[k]['bias'] for k in deleted);var=sum(info[k]['variance'] for k in deleted)
    delta=sum((pv[node_by_key[k]].astype(np.int64)*(1<<k[0]) for k in deleted),np.zeros(len(small),dtype=np.int64))
    boundary=float(np.mean(np.floor((base-delta)/128+.5)!=np.floor(base/128+.5)))
    return .14*len(deleted)+.025*sum(info[k]['cone'] for k in deleted)-abs(bias)/128-.23*math.sqrt(var)/128-1.8*boundary

def compensate(deleted):
    """Greedy conditional rounded-error coordinate search on retained semantic nodes."""
    remaining=[k for k in observations if k not in deleted]
    delta=sum((pv[node_by_key[k]].astype(np.int64)*(1<<k[0]) for k in deleted),np.zeros(len(small),dtype=np.int64))
    r=base-delta;chosen=[]
    def merit(x,n):return float(np.mean((ideal-np.floor(x/128+.5))**2))+.00005*n
    current=merit(r,0)
    for iteration in range(3):
        if time.monotonic()>=deadline:break
        choices=[]
        for col in (4,5,6,7,8,9,10):
            for kind,obs in [('ONE',None)]+[('OBS',k) for k in remaining]+[('NOT',k) for k in remaining[:10]]:
                if (col,kind,obs) in chosen:continue
                val=np.ones(len(small),dtype=np.int64) if obs is None else pv[node_by_key[obs]].astype(np.int64)
                if kind=='NOT':val=1-val
                choices.append((merit(r+(val<<col),len(chosen)+1),col,kind,obs))
            if time.monotonic()>=deadline:break
        if not choices:break
        best=min(choices)
        if best[0]>=current-1e-5:break
        current,col,kind,obs=best;chosen.append((col,kind,obs))
        val=np.ones(len(small),dtype=np.int64) if obs is None else pv[node_by_key[obs]].astype(np.int64)
        if kind=='NOT':val=1-val
        r+=val<<col
    return chosen,current

manifest={'seed':seed,'start':start,'deadline':deadline,'stimulus':str(ROOT/'stimulus.npy'),'parent':{'gate_cost':1021.,'evm_db':-58.22801352282732,'partial_product_count':98},'original_columns':columns,'observations':observations,'trials':[],'finalists':[]}
def persist():(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
persist()
rank=sorted(keys,key=lambda k:proxy((k,)),reverse=True);patterns=[]
for size in (1,2,3,4,5,6,8,10,12,16,20,24):
    if time.monotonic()>=deadline:break
    for offset in (0,3,7):
        chosen=[];pool=rank[offset:]+rank[:offset]
        for j in range(size):
            if time.monotonic()>=deadline:break
            eligible=[k for k in pool[:min(24,len(pool))] if k not in chosen]
            if not eligible:break
            chosen.append(max(eligible,key=lambda k:proxy(chosen+[k])))
        patterns.append(tuple(sorted(chosen)))
    patterns.append(tuple(sorted([k for k in keys if k[0] in (4+size//5,5+size//5,6+size//5)][:size])))
    for restart in range(2):
        if time.monotonic()>=deadline:break
        x=tuple(sorted(rng.sample(keys,min(size,len(keys)))))
        for it in range(8):
            if time.monotonic()>=deadline:break
            y=tuple(sorted((set(x)-{rng.choice(x)})|{rng.choice(keys)}))
            if len(y)==len(x) and proxy(y)>proxy(x):x=y
        patterns.append(x)
seen=set();ordered=[]
for p in patterns:
    if p and p not in seen and len(p)<=24:seen.add(p);ordered.append(p)
ordered.sort(key=lambda p:(len(p)//4,-proxy(p)))
for deleted in ordered:
    if time.monotonic()+12>=deadline or len(manifest['trials'])>=80:break
    actions,comp_proxy=compensate(deleted)
    for comp in (actions,[]):
        if time.monotonic()+12>=deadline or len(manifest['trials'])>=80:break
        Trial.deleted=deleted;Trial.compensations=comp;t0=time.monotonic()
        try:
            c=Trial()._build_circuit();c.validate();cost=c.gatecost().total;slots=c.partial_product_count
            small_evm=score(c,small);large_evm=None
            if small_evm < -57.0 and (cost<1021 or slots<98 or small_evm<-58.3) and time.monotonic()+10<deadline:large_evm=score(c,large)
            record={'index':len(manifest['trials']),'deletions':deleted,'compensation':comp,'proxy':proxy(deleted),'compensation_proxy':comp_proxy,'gate_cost':cost,'slots':slots,'screen_evm':small_evm,'validation_evm':large_evm,'seconds':time.monotonic()-t0}
            manifest['trials'].append(record)
            objective=(cost,large_evm if large_evm is not None else small_evm,slots)
            if large_evm is not None and large_evm<-57.62 and not any(all(a<=b+1e-9 for a,b in zip(p,objective)) for p in front):manifest['finalists'].append(record)
            persist();print(json.dumps({k:v for k,v in record.items() if k not in ('deletions','compensation')}),flush=True)
        except Exception as exc:
            manifest['trials'].append({'index':len(manifest['trials']),'deletions':deleted,'compensation':comp,'error':repr(exc)})
            persist();print('ERROR',repr(exc),flush=True)
manifest['ended_monotonic']=time.monotonic();persist();print('DONE',len(manifest['trials']),'finalists',len(manifest['finalists']),'remaining',deadline-time.monotonic(),flush=True)
