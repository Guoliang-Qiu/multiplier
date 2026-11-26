"""Deterministic wide-slot heuristic search using only the fixed external stimulus.
The persisted monotonic deadline is never reset on restart. No background jobs.
"""
import importlib.util,json,random,sys,time
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier'); E=R/'experiments/12/candidate_g0012_0007'
sys.path[:0]=['/home/guoliang/open_question_solver',str(R)]
import eval as ev
D=json.loads((E/'deadline.json').read_text()); START=D['start']; DEADLINE=D['deadline']; rng=random.Random(120007)
def remaining():return DEADLINE-time.monotonic()
def load(path):
 s=importlib.util.spec_from_file_location('trial_wide',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
P=(E/'parent.py').read_text();prefix,tail=P.rsplit('        return columns\n\ndef build_circuit():',1)
assert prefix.endswith('        columns[5].append(g_5)\n')
parent=load(E/'parent.py').Candidate();a,b,c,d,z,o=parent.setup();cols=parent._product_columns(a,b,c,d,z,o)
assert sum(map(len,cols))==91
slots={(j,i):v for j,col in enumerate(cols) if j<=10 for i,v in enumerate(col)}
stim=np.load(R/'stimulus.npy',mmap_mode='r');ix=np.arange(0,len(stim),256);ix2=np.arange(0,len(stim),32)
s=np.asarray(stim[ix],dtype=np.int64);ref=(s[:,0]*s[:,1]+s[:,2]*s[:,3]).astype(float)/128
baseline=np.asarray(load(E/'parent.py').build_circuit().simulate_many(s.tolist()),dtype=np.int64)
parent.input_ids=a+b+c+d
def err(raw,reference=ref):return float(20*np.log10(np.linalg.norm(reference-np.floor(raw/128+.5))/np.linalg.norm(reference)))
def signal_values(c,s):
 v=[None]*len(c.nodes);inp={node:((s[:,i//9]>>(i%9))&1).astype(np.int8) for i,node in enumerate(c.input_ids)}
 for i,n in enumerate(c.nodes):
  k=n.kind;t=n.inputs
  if i in inp:v[i]=inp[i]
  elif k=='ZERO':v[i]=np.zeros(len(s),dtype=np.int8)
  elif k=='ONE':v[i]=np.ones(len(s),dtype=np.int8)
  elif k=='NOT':v[i]=1-v[t[0]]
  elif k=='AND':v[i]=v[t[0]]&v[t[1]]
  elif k=='OR':v[i]=v[t[0]]|v[t[1]]
  elif k=='XOR':v[i]=v[t[0]]^v[t[1]]
  elif k=='MUX_XOR':v[i]=v[t[4]]^((v[t[0]]&v[t[1]])|(v[t[2]]&v[t[3]]))
  else:raise ValueError(k)
 return v
values=signal_values(parent,s);bits={p:values[node].astype(np.int64) for p,node in slots.items()}
features=[p for p in slots if 4<=p[0]<=10 and slots[p] not in (z,o)]
def emit(deletions,comp):
 obs=set(deletions)
 for col,kind,ps in comp:obs.update(ps)
 lines=['        # Capture original (column, position) semantic bits before deletion.',
 '        original = {(j, i): columns[j][i] for j, i in '+repr(sorted(obs))+'}',
 '        # Reverse position order preserves original slot indices.',
 '        for j, i in '+repr(sorted(deletions,reverse=True))+':', '            del columns[j][i]']
 for col,kind,ps in comp:
  if kind=='one':expr='one'
  elif kind=='signal':expr='original['+repr(ps[0])+']'
  elif kind=='not':expr='self._not(original['+repr(ps[0])+'])'
  else:expr='self._'+kind+'(original['+repr(ps[0])+'], original['+repr(ps[1])+'])'
  lines.append(f'        columns[{col}].append({expr})')
 return prefix+'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():'+tail

def compensate(ds,maxbits=4):
 raw=baseline.copy()
 for p in ds:raw-=bits[p]*(1<<p[0])
 cs=[];score=err(raw);pool=features[:50]+[p for p in ds if p not in features[:50]]
 for step in range(maxbits):
  if remaining()<100:break
  options=[]
  for col in range(4,11):
   for p in pool:
    for kind,val in [('signal',bits[p]),('not',1-bits[p])]:
     sc=err(raw+val*(1<<col))+.003*(step+1)
     if sc<score:options.append((sc,col,kind,(p,),val))
   sc=err(raw+(1<<col))+.003*(step+1)
   if sc<score:options.append((sc,col,'one',(),1))
  if step==0:
   near=sorted(options,key=lambda x:x[0])[:12]
   pool2=list(dict.fromkeys([p for _,_,_,ps,_ in near for p in ps]+pool[:9]))[:13]
   for p in pool2:
    for q in pool2:
     if p>=q:continue
     for kind,val in [('and',bits[p]&bits[q]),('or',bits[p]|bits[q]),('xor',bits[p]^bits[q])]:
      for col in (5,6,7,8):
       sc=err(raw+val*(1<<col))+.006*(step+1)
       if sc<score:options.append((sc,col,kind,(p,q),val))
  if not options:break
  sc,col,kind,ps,val=min(options,key=lambda x:x[0]);cs.append((col,kind,ps));raw+=val*(1<<col);score=sc
 return cs,score
archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']
manifest={'seed':120007,'start':START,'deadline':DEADLINE,'original_columns':[[int(v) for v in col] for col in cols],
 'parent':{'gate_cost':970.2,'evm_db':-57.71198998619433,'partial_product_count':91},
 'population':[r['objectives'] for r in archive],'stimulus':str(R/'stimulus.npy'),
 'screen_stride':256,'validation_stride':32,'trials':[]}
(E/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
ordered=sorted(slots);ranked=sorted(slots,key=lambda p:(p[0] if p[0]>=6 else 6,abs(float(bits[p].mean())*(1<<p[0])),p))
seeds=[]
for col in range(4,11):
 row=[p for p in ordered if p[0]==col]
 for n in (1,2,3,4,6,8):
  if len(row)>=n:seeds.extend((row[:n],row[-n:]))
for n in (1,2,3,4,6,8,12,16,20,24):
 seeds.extend((ranked[:n],ordered[:n]))
 for offset in range(4):seeds.append(ranked[offset:offset+n])
groups={}
for p,v in slots.items():groups.setdefault(v,[]).append(p)
seeds += [group for group in groups.values() if len(group)>1]
for _ in range(35):seeds.append(rng.sample(ordered,min(rng.choice((4,8,12,16,20,24)),len(ordered))))
queue=[];seen=set()
def add(ds):
 ds=tuple(sorted(set(ds)))
 if not ds or len(ds)>24 or ds in seen or remaining()<100:return
 seen.add(ds);cs,score=compensate(ds);queue.append((score,ds,cs))
for seed in seeds:add(seed)
queue.sort(key=lambda x:x[0]);beam=queue[:14]
for depth in range(2):
 if remaining()<100:break
 start=len(queue)
 for _,ds,_ in beam:
  if remaining()<100:break
  for p in rng.sample(ordered,min(14,len(ordered))):
   if remaining()<100:break
   if p not in ds and len(ds)<24:add(ds+(p,))
  for p in ds:
   if remaining()<100:break
   add([x for x in ds if x!=p])
 beam=sorted(queue[start:],key=lambda x:x[0])[:10]
queue.sort(key=lambda x:x[0]);selected=[]
for n in (1,2,3,4,6,8,12,16,20,24):selected.extend([x for x in queue if n<=len(x[1])<n+3][:3])
selected+=queue[:75]
used=set()
for predicted,ds,cs in selected:
 if remaining()<85 or len(manifest['trials'])>=80:break
 if ds in used:continue
 used.add(ds);j=len(manifest['trials']);dr=E/f'trial_{j:03d}';dr.mkdir(exist_ok=True);path=dr/'candidate.py';path.write_text(emit(ds,cs))
 circuit=load(path).build_circuit();circuit.validate();cost=circuit.gatecost().total
 actual=err(np.asarray(circuit.simulate_many(s.tolist()),dtype=np.int64))
 entry={'trial':j,'deletions':ds,'observations':sorted({p for _,_,ps in cs for p in ps}),
 'compensation':cs,'proxy_evm_db':predicted,'gate_cost':cost,'partial_product_count':circuit.partial_product_count,'screen_evm_db':actual,'source':str(path)}
 if actual<-57.48 and cost<1010 and remaining()>55:
  large=np.asarray(stim[ix2],dtype=np.int64);truth=(large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(float)/128
  entry['validation_evm_db']=err(np.asarray(circuit.simulate_many(large.tolist()),dtype=np.int64),truth)
 manifest['trials'].append(entry);(dr/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
 (E/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('trial',j,'removed',len(ds),'cost',cost,'screen',round(actual,5),'comp',len(cs),flush=True)
manifest['search_stop_monotonic']=time.monotonic();manifest['stop_reason']='deadline' if remaining()<85 else 'cap_or_exhausted'
manifest['shortlist']=sorted([x for x in manifest['trials'] if x.get('validation_evm_db',0)<-57.55],key=lambda x:(x['gate_cost'],x['validation_evm_db']))[:10]
(E/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('search finished',len(manifest['trials']),'time',time.monotonic()-START,'shortlist',len(manifest['shortlist']),flush=True)
