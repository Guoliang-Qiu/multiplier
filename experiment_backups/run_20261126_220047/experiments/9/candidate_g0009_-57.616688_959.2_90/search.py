"""Deterministic bounded search on configured external stimulus; no deadline reset."""
import importlib.util,json,time,random
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier');D=R/'experiments/9/candidate_g0009_0003'
clock=json.loads((D/'deadline.json').read_text());start=clock['start'];deadline=clock['deadline'];seed=907003;rng=random.Random(seed)
spec=importlib.util.spec_from_file_location('parent',D/'parent.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
samples=np.load(R/'stimulus.npy',mmap_mode='r');ix=np.linspace(0,len(samples)-1,4096,dtype=np.int64);iv=np.linspace(0,len(samples)-1,16384,dtype=np.int64)
x=samples[ix].tolist();y=samples[iv].tolist();reference=lambda indices:(samples[indices,0].astype(np.int64)*samples[indices,1]+samples[indices,2].astype(np.int64)*samples[indices,3]).astype(float)/128
ref=reference(ix);refv=reference(iv)
base=m.Candidate();a,b,c,d,z,o=base.setup();original=base._product_columns(a,b,c,d,z,o)
slots={(i,j):node for i in range(4,11) for j,node in enumerate(original[i]) if node not in (z,o)}
# Evaluate original semantic nodes without replacing the configured workload.
values=[]
for index,node in enumerate(base.nodes):
 k=node.kind
 if k in ('ZERO','ONE'):v=np.full(len(ix),k=='ONE',dtype=np.int8)
 elif k.startswith('IN_'):
  lane='ABCD'.index(k[-1]);v=((samples[ix,lane].astype(np.int64)>>(index-base.input_ids[9*lane]))&1).astype(np.int8)
 else:
  t=[values[p] for p in node.inputs]
  if k=='AND':v=t[0]&t[1]
  elif k=='OR':v=t[0]|t[1]
  elif k=='XOR':v=t[0]^t[1]
  elif k=='NOT':v=1-t[0]
  elif k=='MUX_XOR':v=t[4]^((t[0]&t[1])|(t[2]&t[3]))
  else:raise ValueError(k)
 values.append(v)
base._columns=original;base.partial_product_count=sum(map(len,original));base._compress_columns();base._build_outputs()
raw=np.array(base.simulate_many(x),dtype=np.int64)
obs=list(dict.fromkeys(list(slots.values())+base.input_ids));obs=obs[:90]
def evm(r,truth):return float(20*np.log10(np.sqrt(np.mean((truth-np.floor(np.asarray(r)/128+.5))**2)/np.mean(truth**2))))
def proxy(ds,comp=()):
 change=np.zeros(len(ix),dtype=np.int32)
 for col,pos in ds:change-=values[slots[col,pos]].astype(np.int32)*(1<<col)
 for col,node,op,other in comp:
  v=values[node]
  if op=='NOT':v=1-v
  elif op=='AND':v=v&values[other]
  elif op=='OR':v=v|values[other]
  elif op=='XOR':v=v^values[other]
  change+=v.astype(np.int32)*(1<<col)
 return evm(raw+change,ref)
def compensate(ds):
 result=[];score=proxy(ds)
 for step in range(3):
  if time.monotonic()>deadline-90:break
  best=(score,None)
  for col in range(4,11):
   for node in obs:
    for op in ('DIRECT','NOT'):
     bit=(col,node,op,None);s=proxy(ds,result+[bit])
     if s<best[0]-.0003:best=(s,bit)
  if best[1] is None:break
  result.append(best[1]);score=best[0]
 return result,score
def render(ds,comp):
 text=(D/'parent.py').read_text();where=text.rfind('        return columns\n\ndef build_circuit()');assert where>0
 code='        # Wide mutation: delete indexed original slots in reverse order.\n'
 for col in sorted(set(i for i,j in ds)):
  for pos in sorted((j for i,j in ds if i==col),reverse=True):code+=f'        del columns[{col}][{pos}]\n'
 for col,node,op,other in comp:
  expr=str(node) if op=='DIRECT' else f'self._not({node})' if op=='NOT' else f'self._{op.lower()}({node}, {other})'
  code+=f'        columns[{col}].append({expr})  # retained signal compensation\n'
 return text[:where]+code+text[where:]
manifest={'seed':seed,'original_start':start,'deadline':deadline,'original_slots':[[i,j,node] for (i,j),node in slots.items()],'parent':[959.2,-57.61668813404249,90],'trials':[]}
def persist():(D/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
def trial(ds,comp,approx):
 if time.monotonic()>deadline-75 or len(manifest['trials'])>=80:return
 n=len(manifest['trials']);folder=D/f'trial_{n:03d}';folder.mkdir(exist_ok=True);path=folder/'candidate.py';path.write_text(render(ds,comp))
 spec=importlib.util.spec_from_file_location(f'trial{n}',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 rec={'index':n,'deletions':sorted([list(t) for t in ds]),'compensation':comp,'proxy_evm':approx,'path':str(path)}
 try:
  circuit=module.build_circuit();circuit.validate();rec['cost']=circuit.gatecost().total;rec['slots']=circuit.partial_product_count;rec['screen_evm']=evm(circuit.simulate_many(x),ref)
  if rec['screen_evm']< -57.54 and time.monotonic()<deadline-75:rec['validation_evm']=evm(circuit.simulate_many(y),refv)
 except Exception as exc:rec['error']=str(exc)
 manifest['trials'].append(rec);persist();print(json.dumps(rec),flush=True)
persist()
rank=sorted((proxy((s,)),s) for s in slots)
sets=[]
for _,seedslot in rank[:10]:
 ds=(seedslot,);sets.append(ds)
 for size in (2,3,4,5,7,9,12,16,20,24):
  if time.monotonic()>deadline-100:break
  while len(ds)<size:
   candidates=sorted((proxy(ds+(s,)),s) for s in slots if s not in ds)
   ds=tuple(sorted(ds+(candidates[0][1],)))
  sets.append(ds)
for col in range(4,9):sets.append(tuple(s for s in slots if col<=s[0]<=col+1)[:16])
for size in (5,9,16,24):
 for _ in range(5):sets.append(tuple(sorted(rng.sample(list(slots),size))))
for node in set(slots.values()):
 pair=tuple(s for s,n in slots.items() if n==node)
 if len(pair)>1:sets.append(pair)
ordered=sorted((proxy(s)-.018*len(s),s) for s in set(sets) if s)
print('ranked',len(ordered),'remaining',deadline-time.monotonic(),flush=True)
for _,ds in ordered[:65]:
 if time.monotonic()>deadline-90 or len(manifest['trials'])>=80:break
 bits,p=compensate(ds);trial(ds,bits,p)
 if len(ds)>5 and p< -57.5 and time.monotonic()<deadline-100:
  shorter=min((tuple(s for s in ds if s!=t) for t in ds),key=lambda s:proxy(s,bits))
  if proxy(shorter,bits)<p+.01:trial(shorter,bits,proxy(shorter,bits))
manifest['elapsed']=time.monotonic()-start;persist()
