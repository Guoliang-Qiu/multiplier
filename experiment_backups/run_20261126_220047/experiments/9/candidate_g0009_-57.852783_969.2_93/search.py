"""Deterministic wide partial-product deletion search, fixed workload and persisted deadline."""
import importlib.util, json, math, pathlib, random, sys, time
import numpy as np
from collections import Counter
ROOT=pathlib.Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/9/candidate_g0009_0005'
start,deadline=map(float,(HERE/'deadline.txt').read_text().split())
SEED=9052026; rng=random.Random(SEED)
source=(HERE/'parent.py').read_text(); marker='        return cols\n\n    def _compress_columns(self):';assert source.count(marker)==1
stim=np.load(ROOT/'stimulus.npy',mmap_mode='r'); N=len(stim)
small=np.arange(0,N,max(1,N//4096))[:4096]; large=np.arange(0,N,max(1,N//32768))[:32768]
def left():return deadline-time.monotonic()
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
mod=load(HERE/'parent.py','wide_parent')
class Inspect(mod.Candidate):
 def _product_columns(self,*args):
  cols=super()._product_columns(*args);self.original=[b.copy() for b in cols];return cols
parent=Inspect()._build_circuit()
slots=[(c,p,n) for c,b in enumerate(parent.original[:11]) for p,n in enumerate(b) if n not in (parent._zero,parent._one)]
def ancestors(n,needed):
 if n in needed:return
 needed.add(n)
 for i in parent.nodes[n].inputs:ancestors(i,needed)
needed=set()
for _,_,n in slots:ancestors(n,needed)
def signals(ids):
 rows=stim[ids].astype(np.int64);v={parent._zero:np.zeros(len(ids),dtype=np.int64),parent._one:np.ones(len(ids),dtype=np.int64)}
 for bus in range(4):
  for bit,n in enumerate(parent.input_ids[9*bus:9*bus+9]):v[n]=((rows[:,bus]>>bit)&1)
 for n,node in enumerate(parent.nodes):
  if n in v or n not in needed:continue
  a=[v[i] for i in node.inputs]
  if node.kind=='NOT':v[n]=1-a[0]
  elif node.kind=='AND':v[n]=a[0]&a[1]
  elif node.kind=='OR':v[n]=a[0]|a[1]
  elif node.kind=='XOR':v[n]=a[0]^a[1]
  elif node.kind=='MUX_XOR':v[n]=a[4]^((a[0]&a[1])|(a[2]&a[3]))
  else:raise ValueError(node.kind)
 return v
v=signals(small); x=stim[small].astype(np.int64);ref=(x[:,0]*x[:,1]+x[:,2]*x[:,3])/128.
raw=np.asarray(parent.simulate_many(x.tolist()),dtype=np.int64);baseerr=np.floor(raw/128+0.5)-ref
slotval={(c,p):v[n] for c,p,n in slots}; freq=Counter(n for c,p,n in slots)
rank=[]
for c,p,n in slots:
 err=np.floor((raw-(1<<c)*v[n])/128+0.5)-ref
 rank.append((float(np.mean(err*err-baseerr*baseerr))-.00005*(freq[n]==1)-.000001*(11-c),c,p))
rank.sort();ordered=[(c,p) for _,c,p in rank]
obs=[('input',i,v[n]) for i,n in enumerate(parent.input_ids)]+[('slot',(c,p),v[n]) for c,p,n in slots if 3<=c<=10]
def score(deletions,comp=()):
 residual=sum(((1<<c)*slotval[c,p] for c,p in deletions),np.zeros(len(small),dtype=np.int64))
 for col,kind,key in comp:
  if kind=='one':residual-=(1<<col)
  elif kind=='input':residual-=(1<<col)*v[parent.input_ids[key]]
  else:residual-=(1<<col)*slotval[tuple(key)]
 e=np.floor((raw-residual)/128+0.5)-ref
 return float(np.mean(e*e))
def compensate(deletions):
 options=[('one',0,np.ones(len(small),dtype=np.int64))]+[(k,key,val) for k,key,val in obs if k!='slot' or tuple(key) not in deletions]
 removed=sum(((1<<c)*slotval[c,p] for c,p in deletions),np.zeros(len(small),dtype=np.int64))
 chosen=[]; correction=np.zeros(len(small),dtype=np.int64);best=score(deletions)
 for iteration in range(4):
  if left()<80:break
  improvement=None
  for col in range(3,11):
   for kind,key,val in options:
    e=np.floor((raw-removed+correction+(1<<col)*val)/128+0.5)-ref
    s=float(np.mean(e*e))+.000015*(len(chosen)+1)+(.000003 if kind=='slot' else 0)
    if s<best-.000003:best=s;improvement=(col,kind,key,val)
  if improvement is None:break
  col,kind,key,val=improvement;chosen.append((col,kind,key));correction+=(1<<col)*val
 return tuple(chosen),best
def make(deletions,comp):
 lines=[]
 if any(k=='slot' for col,k,key in comp):lines.append('        original = [bucket.copy() for bucket in cols]  # Observe original retained semantic slots.')
 lines+=['        # Delete original slots in descending position order within each column.',f'        for col, pos in {tuple(sorted(deletions,key=lambda z:(z[0],-z[1])))!r}:','            del cols[col][pos]']
 for col,kind,key in comp:
  expr='one' if kind=='one' else f'self.input_ids[{key}]' if kind=='input' else f'original[{key[0]}][{key[1]}]'
  lines.append(f'        cols[{col}].append({expr})')
 return source.replace(marker,'\n'.join(lines)+'\n'+marker)
sets=[];seen=set()
def add(xs):
 t=tuple(sorted(set(xs)))
 if t and len(t)<=24 and t not in seen:seen.add(t);sets.append(t)
for size in (1,2,3,4,6,8,10,12,16,20,24):
 add(ordered[:size])
 for bound in (5,7,9,11):add([z for z in ordered if z[0]<bound][:size])
for lo,hi in ((0,3),(0,5),(2,6),(4,8),(6,10),(8,10)):
 group=[z for z in ordered if lo<=z[0]<=hi]
 for size in (4,8,12,20,24):add(group[:size])
for size in (5,8,12,16,20,24):
 for j in range(5):
  pool=ordered[:min(len(ordered),size*3+12)];add(rng.sample(pool,min(size,len(pool))))
beam=[tuple()]
for depth in range(1,25):
 if left()<100:break
 expanded=[]
 for state in beam:
  for item in ordered[:min(48,depth*3+10)]:
   if item not in state:
    cand=tuple(sorted(state+(item,)));expanded.append((score(cand)-.00008*len(cand),cand))
 expanded.sort(key=lambda a:a[0]);beam=list(dict.fromkeys(s for _,s in expanded[:32]))[:6]
 for state in beam[:3]:add(state)
for state in list(sets[-20:]):
 for item in state:add([x for x in state if x!=item])
for j in range(40):
 if left()<100:break
 state=set(rng.choice(sets))
 for k in range(12):
  if left()<100:break
  item=rng.choice(ordered[:min(60,len(ordered))]); nxt=set(state)
  if item in nxt:nxt.remove(item)
  elif len(nxt)<24:nxt.add(item)
  if nxt and score(nxt)-.00006*len(nxt)<score(state)-.00006*len(state):state=nxt
 add(state)
sets.sort(key=lambda d:(score(d)-.00010*len(d),-len(d)))
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text());pop=[tuple(x['objectives']) for x in archive['records']]
for generation in (7,8,9):
 for path in (ROOT/f'generations/{generation}').glob('candidate_*.json'):
  try:pop.append(tuple(json.loads(path.read_text())['objectives']))
  except (KeyError,ValueError):pass
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'stimulus':str(ROOT/'stimulus.npy'),'parent':{'gate_cost':969.2,'evm_db':-57.852783302448394,'partial_product_count':93},'original_column_lengths':[len(b) for b in parent.original],'original_slots':[{'column':c,'position':p,'node':n,'weighted_mean':float((1<<c)*v[n].mean()),'weighted_variance':float((1<<c)**2*v[n].var())} for c,p,n in slots],'population_objectives':pop,'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
def dominates(a,b):return all(x<=y+1e-9 for x,y in zip(a,b)) and any(x<y-1e-9 for x,y in zip(a,b))
for i,deletions in enumerate(sets[:80]):
 if left()<75:break
 comp,estimate=compensate(deletions)
 if left()<75:break
 folder=HERE/f'trial_{i:03d}';folder.mkdir(exist_ok=True);src=folder/'candidate.py';src.write_text(make(deletions,comp))
 info={'trial':i,'source':str(src),'deletions':deletions,'compensation':comp,'proxy_mse':estimate}
 try:
  circuit=load(src,f'wide_trial_{i}').build_circuit();circuit.validate();cost=circuit.gatecost().total;count=circuit.partial_product_count
  info.update(gate_cost=cost,partial_product_count=count)
  r=np.asarray(circuit.simulate_many(stim[small].tolist()),dtype=np.int64);e=np.floor(r/128+0.5)-ref;mse=float(np.mean(e*e));info['screen_mse']=mse
  if mse<.110 and cost<1020 and left()>70:
   rows=stim[large].astype(np.int64);r=np.asarray(circuit.simulate_many(rows.tolist()),dtype=np.int64);reference=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3])/128.
   e=np.floor(r/128+0.5)-reference;evm=20*math.log10(np.sqrt(np.mean(e*e))/np.sqrt(np.mean(reference**2)));info['validation_evm_db']=evm
   if evm < -57.62 and left()>65:
    rows=stim.astype(np.int64);r=np.asarray(circuit.simulate_many(rows.tolist()),dtype=np.int64);reference=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3])/128.
    e=np.floor(r/128+0.5)-reference;evm=20*math.log10(np.sqrt(np.mean(e*e))/np.sqrt(np.mean(reference**2)));info['full_evm_db']=evm
    obj=(cost,evm,count);info['objectives']=obj;info['nondominated']=evm<-57.6 and not any(dominates(p,obj) for p in pop)
 except Exception as exc:info['error']=repr(exc)
 (folder/'result.json').write_text(json.dumps(info,indent=2));manifest['trials'].append(info);manifest['remaining_seconds']=left();(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print('trial',i,'deleted',len(deletions),'comp',len(comp),'cost',info.get('gate_cost'),'val',info.get('validation_evm_db'),'full',info.get('full_evm_db'),'remaining',round(left()),flush=True)
manifest['search_complete']=True;manifest['remaining_seconds']=left();(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
