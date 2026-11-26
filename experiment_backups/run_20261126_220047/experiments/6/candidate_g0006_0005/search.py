"""Deterministic wide partial-product deletion and compensation search."""
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/6/candidate_g0006_0005'
PARENT = EXP / 'parent.py'
STIM = ROOT / 'stimulus.npy'
SEED = 610005
rng = random.Random(SEED)
samples = np.load(STIM, mmap_mode='r')
screen = np.asarray(samples[::1024], dtype=np.int64)
valid = np.asarray(samples[::16], dtype=np.int64)
parent_source = PARENT.read_text()
anchor = '    def _product_columns(self, a, b, c, d, zero, one):\n'
assert parent_source.count(anchor) == 1
prefix = parent_source[:parent_source.index(anchor)]
suffix = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'

def module(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m

base = module(PARENT).Candidate()
a,b,c,d,z,o = base.setup()
columns = base._product_columns(a,b,c,d,z,o)
slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(columns[col])]
base._columns = [list(v) for v in columns]
base.partial_product_count = sum(map(len,columns))
base._compress_columns(); base._build_outputs(); base.validate()
parent_cost = base.gatecost().total
assert base.partial_product_count == 91

# Vectorized offline observation of the actual parent semantic nodes.
def values_for(rows):
    v = [None]*len(base.nodes)
    n=len(rows)
    v[z]=np.zeros(n,dtype=np.bool_); v[o]=np.ones(n,dtype=np.bool_)
    for bus in range(4):
        for bit,idx in enumerate(base.input_ids[bus*9:(bus+1)*9]):
            v[idx]=((rows[:,bus] >> bit)&1).astype(np.bool_)
    for i,node in enumerate(base.nodes):
        if v[i] is not None: continue
        ins=[v[j] for j in node.inputs]
        if node.kind=='NOT': v[i]=~ins[0]
        elif node.kind=='AND': v[i]=ins[0]&ins[1]
        elif node.kind=='OR': v[i]=ins[0]|ins[1]
        elif node.kind=='XOR': v[i]=ins[0]^ins[1]
        elif node.kind=='MUX_XOR': v[i]=ins[4]^((ins[0]&ins[1])|(ins[2]&ins[3]))
        else: raise ValueError(node.kind)
    raw=np.zeros(n,dtype=np.int64)
    for bit,node in enumerate(base.output_ids): raw += v[node].astype(np.int64)<<bit
    raw-=((raw>>18)&1)<<19
    return v,raw

sv,sraw=values_for(screen)
vv,vraw=values_for(valid)
reference=lambda rows:(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3]).astype(np.float64)/128
sref=reference(screen); vref=reference(valid)

def error(raw, ref):
    delta=ref-np.floor(raw/128+0.5)
    return float(np.sqrt(np.mean(delta*delta))),float(20*np.log10(np.linalg.norm(delta)/np.linalg.norm(ref)))

assert abs(parent_cost-965.2)<1.e-5
parent_screen=error(sraw,sref)
parent_valid=error(vraw,vref)
uses={}
for col,pos,node in slots: uses[node]=uses.get(node,0)+1
slot_vals={ (col,pos):sv[node].astype(np.int32)*(1<<col) for col,pos,node in slots }
slot_mean={k:float(x.mean()) for k,x in slot_vals.items()}
keys=[(col,pos) for col,pos,_ in slots]
slot_nodes={(col,pos):node for col,pos,node in slots}
obs = list(dict.fromkeys([n for col,pos,n in slots]+base.input_ids+[base._one]))
obs = [n for n in obs if n != z]

def comp_candidates(deleted, residual):
    removed_nodes={slot_nodes[k] for k in deleted}
    observations=[n for n in obs if n not in removed_nodes or any(n==slot_nodes[k] for k in keys if k not in deleted)]
    ranking=[]
    for n in observations:
        bit=sv[n].astype(np.float64)
        cov=float(np.mean((bit-bit.mean())*(residual-residual.mean())))
        ranking.append((abs(cov),n))
    signals=[n for _,n in sorted(ranking,reverse=True)[:18]]
    signals += [base.input_ids[i] for i in (0,1,2,9,10,11,18,19,27,28)]
    signals=list(dict.fromkeys(signals))
    predicates=[]
    for n in signals:predicates.extend([('id',n,None),('not',n,None)])
    for i,n in enumerate(signals[:10]):
        for m in signals[i+1:10]:
            predicates.extend([(op,n,m) for op in ('and','or','xor')])
    predicates.append(('one',o,None))
    return predicates

def predicate_vector(p,v):
    op,n,m=p
    if op=='id':return v[n]
    if op=='not':return ~v[n]
    if op=='one':return v[o]
    if op=='and':return v[n]&v[m]
    if op=='or':return v[n]|v[m]
    if op=='xor':return v[n]^v[m]
    raise ValueError(p)

def heuristic(deleted):
    loss=sum((slot_vals[k] for k in deleted),np.zeros(len(screen),dtype=np.int32))
    target=sraw-loss
    residual=(sref-np.floor(target/128+0.5))*128
    predicates=comp_candidates(deleted,residual)
    columns_to_try=sorted(set([4,5,6,7,8,9,10]+[min(13,k[0]+1) for k in deleted]))
    actions=[]
    for p in predicates:
        bit=predicate_vector(p,sv).astype(np.int32)
        if not np.any(bit):continue
        for col in columns_to_try:actions.append((p,col,bit*(1<<col)))
    chosen=[]; current=target.copy(); current_rmse,_=error(current,sref)
    for _ in range(min(8,max(1,(len(deleted)+2)//3))):
        if time.monotonic()>=deadline:break
        best=None
        for p,col,weighted in actions:
            if time.monotonic()>=deadline:break
            if sum(1 for q,c in chosen if q==p and c==col)>=2:continue
            rmse,_=error(current+weighted,sref)
            penalty=0.00025*(p[0] in ('and','or','xor'))+0.0001*(len(chosen)+1)
            if best is None or rmse+penalty < best[0]:best=(rmse+penalty,rmse,p,col,weighted)
        if best is None or best[0]>=current_rmse-0.00004:break
        _,current_rmse,p,col,w=best
        current+=w;chosen.append((p,col))
    for _ in range(2):
        if time.monotonic()>=deadline:break
        for p,col in chosen[:]:
            w=predicate_vector(p,sv).astype(np.int32)*(1<<col)
            if error(current-w,sref)[0]<=current_rmse+0.00005:
                current-=w;chosen.remove((p,col));current_rmse=error(current,sref)[0]
    rmse,evm=error(current,sref)
    shared=sum(1 for k in deleted if uses[slot_nodes[k]]>1)
    gain=len(deleted)*5.5-shared*1.5-len(chosen)*5
    return chosen,rmse,evm,gain

def render(deleted,chosen):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original slots and insert local weighted compensation."""',
           '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
           '        del columns[4][4]', '        del columns[4][3]', '        del columns[4][2]',
           '        g_0 = 230', '        columns[4].append(self._not(g_0))', '        columns[5].append(g_0)']
    for col,pos in sorted(deleted,reverse=True):
        lines.append(f'        del columns[{col}][{pos}]  # original slot ({col}, {pos})')
    for (op,n,m),col in chosen:
        if op=='id': expr=f'{n}'
        elif op=='one':expr='one'
        elif op=='not':expr=f'self._not({n})'
        else:expr=f'self._{op}({n}, {m})'
        lines.append(f'        columns[{col}].append({expr})  # local compensation')
    lines.append('        return columns')
    return prefix+'\n'.join(lines)+'\n'+suffix

manifest={'seed':SEED,'budget_seconds':1800,'start_monotonic':start,
 'fixed_stimulus':str(STIM),'parent':{'cost':parent_cost,'slots':base.partial_product_count,
 'full_evm_db':-57.65277192275167,'screen':parent_screen,'validation':parent_valid},
 'original_slots':[{ 'column':c,'position':p,'node':n,'mean_weighted':slot_mean[(c,p)],'repeated_uses':uses[n]} for c,p,n in slots],
 'trials':[]}
def persist(): (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
persist()
print('START',len(screen),len(valid),'slots',len(slots),'parent',parent_screen,parent_valid,flush=True)

ordered=sorted(keys,key=lambda k:(k[0],slot_mean[k]))
seeds=[]
for k in ordered:seeds.append((k,))
for c in range(4,10):
    group=[k for k in keys if k[0] in (c,c+1)]
    for size in (2,3,4,6,8,12,16,20,24):
        if size<=len(group):seeds.append(tuple(group[:size]))
for size in (2,3,4,6,8,12,16,20,24):
    for rep in range(12):
        if size<=len(keys):seeds.append(tuple(rng.sample(keys,size)))
seeds=list(dict.fromkeys(tuple(sorted(s)) for s in seeds))
cache={}; finalists=[]; seen=set()
def proxy(k):
    k=tuple(sorted(k))
    if k not in cache:cache[k]=heuristic(k)
    return cache[k]

beam=[(k,) for k in ordered[:12]]
for size in (2,3,4,6,8,12,16,20,24):
    if time.monotonic()>=deadline:break
    proposals=[]
    for bset in beam:
        for k in rng.sample(keys,min(len(keys),12)):
            if k not in bset:proposals.append(tuple(sorted((*bset,k))))
    scored=[]
    for k in proposals[:28]:
        if time.monotonic()>=deadline:break
        p=proxy(k)
        scored.append((p[1]-0.0004*p[3],k))
    scored.sort()
    beam=[k for _,k in scored[:6]]
    seeds+=beam[:3]
    if size%4==0:
        for k in beam[:2]:
            for drop in k:
                trimmed=tuple(x for x in k if x!=drop)
                if trimmed:seeds.append(trimmed)
for restart in range(8):
    if time.monotonic()>=deadline:break
    group=tuple(sorted(rng.sample(keys,rng.randint(2,18))))
    for iteration in range(6):
        if time.monotonic()>=deadline:break
        neighborhood=[]
        for _ in range(4):
            rem=rng.choice(group) if group and rng.random()<.5 else None
            add=rng.choice(keys)
            nxt=tuple(sorted((set(group)-({rem} if rem else set()))|{add}))
            if 1<=len(nxt)<=24:neighborhood.append(nxt)
        if neighborhood:group=min(neighborhood,key=lambda k:proxy(k)[1]-.0004*proxy(k)[3])
    seeds.append(group)
seeds=list(dict.fromkeys(tuple(sorted(s)) for s in seeds if 1<=len(s)<=24))
print('PROPOSALS',len(seeds),'proxy_cache',len(cache),'elapsed',time.monotonic()-start,flush=True)
buckets={}
for k in seeds:
    if time.monotonic()>=deadline:break
    p=proxy(k)
    buckets.setdefault(min(24,len(k)),[]).append((p[1]-.0004*p[3],k))
for bucket in buckets.values():bucket.sort()
queue=[]
for size in (1,2,3,4,5,6,8,10,12,16,20,24):queue += [k for _,k in buckets.get(size,[])[:3]]
queue+= [k for _,k in sorted((score,k) for bucket in buckets.values() for score,k in bucket)]
for deleted in queue:
    if len(seen)>=80 or time.monotonic()+7>=deadline:break
    if deleted in seen:continue
    seen.add(deleted)
    chosen,proxy_rmse,proxy_evm,gain=proxy(deleted)
    tid=len(manifest['trials'])
    folder=EXP/'trials'/f'{tid:03d}'
    folder.mkdir(parents=True,exist_ok=True)
    source=folder/'candidate.py'
    source.write_text(render(deleted,chosen))
    try:
        candidate=module(source).build_circuit()
        candidate.validate()
        cost=candidate.gatecost().total
        slots_count=candidate.partial_product_count
        sr=np.asarray(candidate.simulate_many(screen.tolist()),dtype=np.int64)
        se=error(sr,sref)
        record={'id':tid,'deleted':deleted,'observations':sorted(set(n for (op,n,m),col in chosen)|set(m for (op,n,m),col in chosen if m is not None)),
                'compensation':[{'operation':p[0],'inputs':p[1:],'column':col} for p,col in chosen],
                'proxy':{'rmse':proxy_rmse,'evm_db':proxy_evm,'estimated_savings':gain},
                'cost':cost,'slots':slots_count,'screen_evm_db':se[1],'screen_rmse':se[0]}
        if se[1]<-57.55 and (cost<parent_cost-0.5 or slots_count<91):
            if time.monotonic()+7<deadline:
                vr=np.asarray(candidate.simulate_many(valid.tolist()),dtype=np.int64)
                record['validation_evm_db']=error(vr,vref)[1]
                if record['validation_evm_db']<-57.59:finalists.append(record)
        manifest['trials'].append(record)
        (folder/'metrics.json').write_text(json.dumps(record,indent=2))
        if tid%5==0:print('TRIAL',tid,'deleted',len(deleted),'comp',len(chosen),'cost',cost,'slots',slots_count,'screen',se[1],'valid',record.get('validation_evm_db'),'elapsed',round(time.monotonic()-start),flush=True)
    except Exception as exc:
        manifest['trials'].append({'id':tid,'deleted':deleted,'failure':repr(exc)})
        print('TRIAL FAILURE',tid,repr(exc),flush=True)
    persist()
finalists.sort(key=lambda r:(r['cost']-parent_cost)*.01 + (r['slots']-91)*.02 + (r['validation_evm_db']+57.6)*30)
manifest['shortlist']=[r['id'] for r in finalists[:8]]
persist()
print('FINISHED',len(manifest['trials']),'elapsed',round(time.monotonic()-start),'shortlist',[(r['id'],r['cost'],r['slots'],r['validation_evm_db']) for r in finalists[:8]],flush=True)
