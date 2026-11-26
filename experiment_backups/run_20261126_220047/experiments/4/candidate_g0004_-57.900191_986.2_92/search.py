"""Deterministic wide partial-product search on the fixed configured stimulus."""
import json, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60
root=Path('/home/guoliang/multiplier'); here=root/'experiments/4/candidate_g0004_0007'
sys.path[:0]=[str(root.parent/'open_question_solver'),str(root)]
source=(here/'parent.py').read_text(); marker='        return columns\n\ndef build_circuit():'
assert source.count(marker)==1
ns={}; exec(compile(source,str(here/'parent.py'),'exec'),ns)
parent=ns['Candidate'](); a,b,c,d,z,o=parent.setup(); columns=parent._product_columns(a,b,c,d,z,o)
slots={(col,pos):node for col,bucket in enumerate(columns[:11]) for pos,node in enumerate(bucket) if col>=4 and node not in (z,o)}
seed=48007; rng=random.Random(seed)
samples=np.load(root/'stimulus.npy',mmap_mode='r'); ix=np.random.default_rng(seed).choice(len(samples),8192,replace=False)
s=np.asarray(samples[ix],dtype=np.int64); n=len(s)
v=[None]*len(parent.nodes); v[z]=np.zeros(n,dtype=np.uint8);v[o]=np.ones(n,dtype=np.uint8)
for bus in range(4):
 for bit,node in enumerate(parent.input_ids[bus*9:(bus+1)*9]):v[node]=((s[:,bus]>>bit)&1).astype(np.uint8)
for i,node in enumerate(parent.nodes):
 if v[i] is not None:continue
 q=[v[j] for j in node.inputs];kind=node.kind
 if kind=='AND':v[i]=q[0]&q[1]
 elif kind=='OR':v[i]=q[0]|q[1]
 elif kind=='NOT':v[i]=1-q[0]
 elif kind=='XOR':v[i]=q[0]^q[1]
 elif kind=='MUX_XOR':v[i]=q[4]^((q[0]&q[1])|(q[2]&q[3]))
 else:raise ValueError(kind)
signals={k:v[node].astype(np.int16) for k,node in slots.items()}; keys=list(slots)
base=ns['Candidate']()._build_circuit(); base_raw=np.asarray(base.simulate_many(s.tolist()),dtype=np.int64)
ref=(s[:,0]*s[:,1]+s[:,2]*s[:,3])/128; denominator=np.mean(ref*ref)
base_loss=np.mean((ref-np.floor(base_raw/128+.5))**2)
print('start',start,'deadline',deadline,'slots',sum(map(len,columns)),'eligible',len(keys),'subset_baseline',base_loss,flush=True)
def action_value(action):
 col,op,terms=action;x=signals[terms[0]]
 if op=='not':x=1-x
 elif op=='and':x=x&signals[terms[1]]
 elif op=='or':x=x|signals[terms[1]]
 elif op=='xor':x=x^signals[terms[1]]
 return (1<<col)*x
def proxy(ds,cs):
 delta=np.zeros(n,dtype=np.int32)
 for k in ds:delta-=(1<<k[0])*signals[k]
 for act in cs:delta+=action_value(act)
 loss=float(np.mean((ref-np.floor((base_raw+delta)/128+.5))**2))
 return loss-.00008*len(ds)+.00018*len(cs)+.00002*len({t for _,_,terms in cs for t in terms})
def compensate(ds):
 pool=list(dict.fromkeys(list(ds)+keys));pool.sort(key=lambda k:(abs(k[0]-6),abs(float(signals[k].mean())-.5)));pool=pool[:25]
 actions=[]
 for col in range(4,11):
  for k in pool:
   if abs(col-k[0])<=3:actions.append((col,'copy',(k,)));actions.append((col,'not',(k,)))
  for i,k in enumerate(pool[:12]):
   for l in pool[i+1:16]:
    if abs(k[0]-col)<=2 and abs(l[0]-col)<=2:
     actions.extend(((col,'and',(k,l)),(col,'or',(k,l))))
 cs=[];score=proxy(ds,cs)
 for step in range(5):
  if time.monotonic()>=deadline:break
  best=(score,None)
  for act in actions:
   if time.monotonic()>=deadline:break
   if act in cs:continue
   val=proxy(ds,cs+[act])
   if val<best[0]:best=(val,act)
  if best[1] is None:break
  cs.append(best[1]);score=best[0]
 for j in range(len(cs)-1,-1,-1):
  if time.monotonic()>=deadline:break
  new=cs[:j]+cs[j+1:]
  if proxy(ds,new)<=score:cs=new;score=proxy(ds,cs)
 return cs,score
def emit(ds,cs):
 obs=sorted({k for _,_,terms in cs for k in terms});names={k:f'obs_{i}' for i,k in enumerate(obs)}
 lines=['        # Original slot observations precede reverse-order deletions.']
 lines.extend(f'        {names[k]} = columns[{k[0]}][{k[1]}]' for k in obs)
 for col in sorted({k[0] for k in ds}):
  lines.extend(f'        del columns[{col}][{pos}]' for pos in sorted((p for c,p in ds if c==col),reverse=True))
 for col,op,terms in cs:
  expr=names[terms[0]]
  if op=='not':expr=f'self._not({expr})'
  elif op!='copy':expr=f'self._{op}({expr}, {names[terms[1]]})'
  lines.append(f'        columns[{col}].append({expr})')
 return source.replace(marker,'\n'.join(lines)+'\n'+marker)
# Greedy expansions, diverse contiguous/sparse/strided groups, repeated node uses,
# random restarts, and beam extensions. The proxy is only a scheduling hint.
order=sorted(keys,key=lambda k:(k[0],-float(signals[k].mean()),k[1]))
proposals=[]
for width in (1,2,3,4,6,8,10,12,16,20,24):
 for offset in (0,2,5,9):proposals.append(tuple(order[offset:offset+width]))
 for col in range(4,11):proposals.append(tuple(k for k in order if k[0]==col)[:width])
 for repeat in range(4):proposals.append(tuple(rng.sample(keys,min(width,len(keys)))))
 for stride in (2,3,4):proposals.append(tuple(order[::stride][:width]))
for node in set(slots.values()):
 repeats=tuple(k for k in keys if slots[k]==node)
 if len(repeats)>1:proposals.append(repeats[:24])
unique={tuple(sorted(set(q))) for q in proposals if q and len(q)<=24}
ranked=sorted(unique,key=lambda q:proxy(q,[])); short=[]
for width in (1,2,3,4,6,8,10,12,16,20,24):short.extend([q for q in ranked if len(q)==width][:4])
for q in short[:12]:
 if time.monotonic()>=deadline:break
 if len(q)<24:
  extensions=sorted(((proxy(q+(k,),[]),k) for k in keys if k not in q),key=lambda x:x[0])
  short.extend(tuple(sorted(q+(k,))) for _,k in extensions[:2])
archive=json.loads((root/'generations/pareto_archive/archive.json').read_text())
print('archive type',type(archive).__name__,flush=True)
manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':986.2,'evm_db':-57.90019115841574,'partial_product_count':92},'trials':[]}
(here/'trials').mkdir(exist_ok=True);best=[]
for ds in short:
 if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
 cs,score=compensate(ds)
 if time.monotonic()>=deadline:break
 path=here/'trials'/f'{len(manifest["trials"])+1:03d}';path.mkdir(exist_ok=True)
 candidate=path/'candidate.py';candidate.write_text(emit(ds,cs))
 record={'deletions':ds,'observations':sorted({k for _,_,t in cs for k in t}),'compensations':cs,'proxy':score,'path':str(candidate)}
 try:
  mod={};exec(compile(candidate.read_text(),str(candidate),'exec'),mod)
  circuit=mod['build_circuit']();circuit.validate();cost=circuit.gatecost().total;pp=circuit.partial_product_count
  record.update(gate_cost=cost,partial_product_count=pp)
  raw=np.asarray(circuit.simulate_many(s[:2048].tolist()));mse=float(np.mean((ref[:2048]-np.floor(raw/128+.5))**2));record['screen_mse']=mse
  if cost<1000 and pp<=93 and mse<base_loss*1.13:
   raw=np.asarray(circuit.simulate_many(s.tolist()));mse=float(np.mean((ref-np.floor(raw/128+.5))**2));record['validation_mse']=mse
   evm=float(10*np.log10(mse/denominator));record['validation_evm_db']=evm
   if evm< -57.65:best.append(record.copy())
 except Exception as error:record['error']=repr(error)
 manifest['trials'].append(record)
 if len(manifest['trials'])%5==0:
  print('trial',len(manifest['trials']),'best',sorted(best,key=lambda x:x['validation_evm_db'])[:1],'remaining',round(deadline-time.monotonic()),flush=True)
  (here/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['best_screened']=sorted(best,key=lambda x:(x['gate_cost'],x['validation_evm_db']))[:10]
manifest['elapsed_search_seconds']=time.monotonic()-start
(here/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('DONE',len(manifest['trials']),'elapsed',manifest['elapsed_search_seconds'],flush=True)
