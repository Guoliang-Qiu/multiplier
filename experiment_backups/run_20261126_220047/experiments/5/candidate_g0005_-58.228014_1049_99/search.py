"""Deterministic bounded wide-deletion search using fixed stimulus only."""
import importlib.util, json, os, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60
here=Path(__file__).resolve().parent; root=here.parents[2]; seed=501002
rng=random.Random(seed)
sys.path.insert(0,os.environ.get('OPEN_QUESTION_SOLVER_ROOT','/home/guoliang/open_question_solver'))
parent=here/'parent.py'; source=parent.read_text(); needle='        del columns[4][4]\n        return columns'
assert needle in source
spec=importlib.util.spec_from_file_location('parent',parent); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
work=np.load(root/'stimulus.npy',mmap_mode='r'); small=work[::256][:4096]; large=work[::32][:32768]
c=m.Candidate(); a,b,cc,d,z,o=c.setup(); cols=c._product_columns(a,b,cc,d,z,o)
slots=[(col,p,n) for col,bucket in enumerate(cols) if col<=10 for p,n in enumerate(bucket)]
def signals(samples):
 v=[None]*len(c.nodes)
 for bus in range(4):
  for bit,n in enumerate(c.input_ids[bus*9:bus*9+9]):v[n]=((samples[:,bus].astype(np.int64)>>bit)&1).astype(np.uint8)
 for i,node in enumerate(c.nodes):
  if v[i] is not None:continue
  k=node.kind; t=node.inputs
  if k=='ZERO':v[i]=np.zeros(len(samples),dtype=np.uint8)
  elif k=='ONE':v[i]=np.ones(len(samples),dtype=np.uint8)
  elif k=='NOT':v[i]=1-v[t[0]]
  elif k=='AND':v[i]=v[t[0]]&v[t[1]]
  elif k=='OR':v[i]=v[t[0]]|v[t[1]]
  elif k=='XOR':v[i]=v[t[0]]^v[t[1]]
  else:raise ValueError(k)
 return v
v=signals(small); weighted=np.array([v[n].astype(np.float32)*(1<<col) for col,p,n in slots],dtype=np.float32)
truth=small[:,0].astype(np.int64)*small[:,1]+small[:,2].astype(np.int64)*small[:,3]
base_raw=np.array(m.build_circuit().simulate_many(small.tolist()),dtype=np.float32)
ids=list(dict.fromkeys(n for _,_,n in slots if n not in (z,o)))
ids.sort(key=lambda n:(-sum(1 for col,p,nn in slots if nn==n and col<=8),n))
features=ids[:65]; actions=[('node',n,v[n].astype(np.float32)) for n in features]+[('const',o,v[o].astype(np.float32))]
actions.extend(('not',n,1-v[n].astype(np.float32)) for n in features[:12])
for index,i in enumerate(features[:10]):
 for j in features[index+1:10]:
  actions.append(('and',(i,j),(v[i]&v[j]).astype(np.float32)))
  actions.append(('or',(i,j),(v[i]|v[j]).astype(np.float32)))
mat=np.array([t[2] for t in actions],dtype=np.float32)
def proxy(s):
 delta=np.sum(weighted[list(s)],axis=0); error=np.floor((base_raw-delta)/128+.5)-truth/128
 return float(np.mean(error**2)-.001*len(s)+.000001*abs(np.mean(delta)))
ranked=sorted(range(len(slots)),key=lambda i:(slots[i][0],abs(float(np.mean(weighted[i])))))
seeds=[(i,) for i in ranked]
for col in range(2,11):
 group=[i for i in ranked if slots[i][0]==col]
 seeds.extend(tuple(group[:k]) for k in (2,3,5,8) if k<=len(group))
for n in ids:
 group=[i for i,(_,_,nn) in enumerate(slots) if nn==n]
 if len(group)>1:seeds.append(tuple(group[:8]))
for stride in (2,3,4):seeds.append(tuple(ranked[:min(80,len(ranked))][::stride][:12]))
seeds.extend(tuple(rng.sample(ranked[:min(80,len(ranked))],rng.randrange(2,12))) for _ in range(30))
pool={s:proxy(s) for s in set(tuple(sorted(s)) for s in seeds)}; beam=sorted(pool,key=pool.get)[:18]
for depth in range(2,25):
 if time.monotonic()>=deadline:break
 new={}
 for s in beam:
  if time.monotonic()>=deadline:break
  for j in rng.sample(range(len(slots)),min(20,len(slots)))+ranked[:10]:
   if j not in s and len(s)<24:
    t=tuple(sorted((*s,j)))
    if t not in pool and t not in new:new[t]=proxy(t)
  if len(s)>4:
   for j in rng.sample(s,min(2,len(s))):
    t=tuple(x for x in s if x!=j)
    if t not in pool and t not in new:new[t]:new[t]=proxy(t)
 pool.update(new);beam=sorted(new,key=new.get)[:18]
for restart in range(24):
 if time.monotonic()>=deadline:break
 s=tuple(sorted(rng.choice(seeds if restart%2 else beam)));score=proxy(s)
 for iteration in range(30):
  if time.monotonic()>=deadline:break
  j=rng.randrange(len(slots));t=tuple(x for x in s if x!=j) if j in s else tuple(sorted((*s,j)))
  if not t or len(t)>24:continue
  value=pool.setdefault(t,proxy(t))
  if value<score or rng.random()<.015:s,score=t,value
short=[]
for lo,hi in ((1,3),(4,6),(7,10),(11,15),(16,20),(21,24)):
 short.extend(sorted((s for s in pool if lo<=len(s)<=hi),key=pool.get)[:12])
short=list(dict.fromkeys(short))[:72]
def evm(raw,samples):
 x=np.asarray(samples,dtype=np.int64); exact=(x[:,0]*x[:,1]+x[:,2]*x[:,3])/128
 e=np.floor(np.asarray(raw)/128+.5)-exact
 return float(10*np.log10(np.mean(e*e)/np.mean(exact*exact)))
def compensate(s):
 delta=np.sum(weighted[list(s)],axis=0); current=base_raw-delta; terms=[]
 columns=list(range(3,min(12,max(slots[i][0] for i in s)+3)))
 for step in range(8):
  if time.monotonic()>=deadline:break
  residue=truth.astype(np.float32)-current; prospects=[]
  for col in columns:
   w=1<<col; signal=w*mat; gain=2*np.mean(signal*residue[None,:],axis=1)-np.mean(signal*signal,axis=1)
   prospects.extend((float(gain[j]),col,int(j)) for j in np.argsort(-gain)[:4])
  prospects.sort(reverse=True); baseline=np.mean((np.floor(current/128+.5)-truth/128)**2); best=None
  for gain,col,j in prospects[:24]:
   candidate=current+(1<<col)*mat[j]; loss=np.mean((np.floor(candidate/128+.5)-truth/128)**2)+.0002*(step+1)
   if best is None or loss<best[0]:best=(loss,col,j,candidate)
  if best is None or best[0]>=baseline:break
  _,col,j,current=best;terms.append((col,actions[j][0],actions[j][1]))
 return terms,evm(current,small)
with (here/'search_manifest.jsonl').open('w') as log:
 log.write(json.dumps({'event':'start','seed':seed,'budget_seconds':1800,'start_monotonic':start,'deadline':deadline,'parent_cost':1049,'parent_evm_db':-58.22801352282732,'parent_slots':sum(map(len,cols)),'original_columns':cols})+'\n');log.flush()
 best=None
 for number,s in enumerate(short):
  if number>=80 or time.monotonic()>=deadline-55:break
  comp,pred=compensate(s); deletion=[(slots[i][0],slots[i][1]) for i in s]
  lines=['        # Delete original weighted slots in reverse position order.']
  for col in sorted(set(c for c,p in deletion)):
   for pos in sorted((p for c,p in deletion if c==col),reverse=True):lines.append(f'        del columns[{col}][{pos}]')
  for col,kind,obs in comp:
   expression=str(obs) if kind in ('node','const') else f'self._not({obs})' if kind=='not' else f'self._{kind}({obs[0]}, {obs[1]})'
   lines.append(f'        columns[{col}].append({expression})')
  lines.append('        return columns')
  folder=here/'trials'/f'{number:03d}';folder.mkdir(parents=True,exist_ok=True);path=folder/'candidate.py';path.write_text(source.replace(needle,'\n'.join(lines)))
  record={'trial':number,'deletion':deletion,'compensation':comp,'proxy':pool[s],'proxy_evm':pred,'path':str(path)}
  try:
   spec=importlib.util.spec_from_file_location(f'trial_{number}',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
   circuit=module.build_circuit();circuit.validate();record['gate_cost']=circuit.gatecost().total;record['partial_product_count']=circuit.partial_product_count
   record['screen_evm']=evm(circuit.simulate_many(small.tolist()),small)
   if record['screen_evm']<-57.6 and time.monotonic()<deadline-100:record['validation_evm']=evm(circuit.simulate_many(large.tolist()),large)
   if record.get('validation_evm',0)<-57.64 and (best is None or (record['gate_cost'],record['validation_evm'],record['partial_product_count'])<best[0]):best=((record['gate_cost'],record['validation_evm'],record['partial_product_count']),path)
  except Exception as exc:record['failure']=str(exc)
  log.write(json.dumps(record)+'\n');log.flush()
  print(number,len(s),len(comp),record.get('gate_cost'),record.get('screen_evm'),record.get('validation_evm'),record.get('failure'),flush=True)
 log.write(json.dumps({'event':'stop','elapsed':time.monotonic()-start,'best':str(best[1]) if best else None,'best_validation':best[0] if best else None})+'\n');print('BEST',best,'elapsed',time.monotonic()-start,flush=True)
