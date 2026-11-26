"""Deterministic bounded weighted deletion search using configured stimulus."""
import importlib.util, json, os, sys, time, random
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/9/candidate_g0009_0007'
D=json.loads((HERE/'deadline.json').read_text()); START=D['start']; END=D['deadline']; SEED=90817
os.environ['OPEN_QUESTION_SOLVER_ROOT']='/home/guoliang/open_question_solver'
sys.path[:0]=['/home/guoliang/open_question_solver',str(ROOT)]
from eval import load_stimulus
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit
samples=load_stimulus(ROOT/'stimulus.npy',num_inputs=4)
ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(float)/128
screen=np.arange(17,len(samples),193); validation=np.arange(23,len(samples),31)
parent_path=HERE/'parent.py'; source=parent_path.read_text()
head=source.split('        # Original partial-product slots; reverse-position deletion.\n')[0]
# Recreate the frozen parent's four prior deletions and two compensation bits
# before applying new original-coordinate mutations.
head += ('        del columns[10][10]\n        del columns[2][3]\n'
         '        del columns[2][1]\n        del columns[2][0]\n'
         '        columns[10].append(one)\n        columns[3].append(one)\n')
def load(path):
 spec=importlib.util.spec_from_file_location('isolated_trial',path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
mod=load(parent_path); old=mod.Candidate._compress_columns; snap={}
def capture(self):
 snap['cols']=[b[:] for b in self._columns];old(self)
mod.Candidate._compress_columns=capture; parent=mod.build_circuit(); cols=snap['cols']
assert sum(map(len,cols))==97
# All original slot signals are simulated on the fixed workload subset.
def simulate(c,indices,need_values=False):
 x=samples[indices]; v=[None]*len(c.nodes); z=np.zeros(len(indices),dtype=np.uint8)
 for bus in range(4):
  for bit,i in enumerate(c.input_ids[9*bus:9*(bus+1)]):v[i]=((x[:,bus]>>bit)&1).astype(np.uint8)
 for i,n in enumerate(c.nodes):
  if v[i] is not None:continue
  k=n.kind; ins=n.inputs
  if k=='ZERO':v[i]=z
  elif k=='ONE':v[i]=z+1
  elif k=='NOT':v[i]=1-v[ins[0]]
  elif k=='AND':v[i]=v[ins[0]]&v[ins[1]]
  elif k=='OR':v[i]=v[ins[0]]|v[ins[1]]
  elif k=='XOR':v[i]=v[ins[0]]^v[ins[1]]
  elif k=='MUX_XOR':v[i]=v[ins[4]]^((v[ins[0]]&v[ins[1]])|(v[ins[2]]&v[ins[3]]))
  else:raise ValueError(k)
 raw=np.zeros(len(indices),dtype=np.int64)
 for b,i in enumerate(c.output_ids):raw+=v[i].astype(np.int64)<<b
 raw=np.where(raw>=262144,raw-524288,raw)
 return raw,v if need_values else None
raw,signals=simulate(parent,screen,True); target=ref[screen]; rounded=np.floor(raw/128+.5)
slots=[(c,p) for c in range(2,11) for p in range(len(cols[c]))]
bit={s:signals[cols[s[0]][s[1]]].astype(np.int64) for s in slots}
observations=[s for s in slots if cols[s[0]][s[1]] not in (parent._zero,parent._one) and .05<bit[s].mean()<.95]
def proxy(ds,terms):
 delta=np.zeros(len(screen),dtype=np.int64)
 for c,p in ds:delta-=bit[c,p]<<c
 for c,f in terms:delta+=(1 if f is None else bit[f])<<c
 rr=(raw+delta+262144)%524288-262144; err=target-np.floor(rr/128+.5)
 return float(np.sqrt(np.mean(err*err))),float(np.mean(err)),int(np.count_nonzero(np.floor(rr/128+.5)!=rounded))
def compensate(ds):
 lost=sum((bit[s]<<s[0] for s in ds),np.zeros(len(screen),dtype=np.int64)); terms=[]
 ranked=sorted((s for s in observations if s not in ds),key=lambda s:-abs(float(np.mean((bit[s]-bit[s].mean())*(lost-lost.mean())))))[:12]
 possibilities=[(c,None) for c in range(2,11)]+[(c,s) for c in range(2,11) for s in ranked]
 for step in range(8):
  if time.monotonic()>=END:break
  prior=proxy(ds,terms)[0]; shortlist=[]
  for c,f in possibilities:
   b=1 if f is None else bit[f]; gain=2*float(np.mean(lost*b))*(1<<c)-float(np.mean(b))*(1<<(2*c))
   if gain>0:shortlist.append((gain,c,f))
  shortlist.sort(key=lambda q:-q[0]); best=(prior,None)
  for _,c,f in shortlist[:20]:
   val=proxy(ds,terms+[(c,f)])[0]+.0005*(step+1)+(.0002 if f else 0)
   if val<best[0]:best=(val,(c,f))
  if best[1] is None:break
  c,f=best[1];terms.append((c,f));lost-=(1 if f is None else bit[f])<<c
 return terms
manifest_path=HERE/'manifest.json'
manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {'start':START,'deadline':END,'seed':SEED,'baseline':{'cost':1020.2,'evm_db':-58.291617784559755,'slots':97},'original_columns':cols,'screen_size':len(screen),'validation_size':len(validation),'trials':[]}
seen={tuple(map(tuple,t['deletions'])) for t in manifest['trials']}; rng=random.Random(SEED)
def trial(ds):
 if time.monotonic()>=END or len(manifest['trials'])>=80:return False
 ds=tuple(sorted(set(ds)))
 if not ds or len(ds)>24 or ds in seen:return True
 seen.add(ds);terms=compensate(ds)
 if time.monotonic()>=END:return False
 number=len(manifest['trials']);directory=HERE/'trials'/f'{number:03d}';directory.mkdir(parents=True,exist_ok=True);path=directory/'candidate.py'
 lines=['        # Deletions use original pre-compression column coordinates.','        original = [bucket[:] for bucket in columns]']
 lines += [f'        del columns[{c}][{p}]' for c,p in sorted(ds,reverse=True)]
 lines += [f'        columns[{c}].append('+('one' if f is None else f'original[{f[0]}][{f[1]}]')+')' for c,f in terms]
 path.write_text(head+'        # Original partial-product slots; reverse-position deletion.\n'+'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():\n    return Candidate()._build_circuit()\n')
 try:
  circuit=load(path).build_circuit();circuit.validate(); actual,_=simulate(circuit,screen)
  err=target-np.floor(actual/128+.5);rmse=float(np.sqrt(np.mean(err*err)))
  cost=float(circuit.gatecost().total);count=int(circuit.partial_product_count);val=None
  if rmse<.33 and cost<1020.2 and count<97 and time.monotonic()+20<END:
   r,_=simulate(circuit,validation);e=ref[validation]-np.floor(r/128+.5);val=float(np.sqrt(np.mean(e*e)))
  pr=proxy(ds,terms)
  rec={'id':number,'deletions':ds,'observations':[f for _,f in terms if f is not None],'compensation':terms,'proxy_rmse':pr[0],'proxy_bias':pr[1],'proxy_boundary_crossings':pr[2],'screen_rmse':rmse,'validation_rmse':val,'gate_cost':cost,'partial_product_count':count,'source':str(path),'seed':SEED,'elapsed':time.monotonic()-START}
 except Exception as exc:rec={'id':number,'deletions':ds,'compensation':terms,'error':repr(exc),'source':str(path)}
 manifest['trials'].append(rec);manifest_path.write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(rec),flush=True);return True
if __name__=='__main__':
 weighted=sorted(slots,key=lambda s:(s[0],-bit[s].mean(),s[1]));bias=sorted(slots,key=lambda s:-(bit[s].mean()*(1<<s[0])))
 repeated={}
 for s in slots:repeated.setdefault(cols[s[0]][s[1]],[]).append(s)
 families=[]
 for order in (weighted,bias,list(reversed(bias))):
  for n in (2,4,6,8,10,12,16,20,24):families.append(order[:n])
 for g in repeated.values():
  if len(g)>1:families.append(g[:24])
 for startcol in range(2,9):
  g=[s for s in weighted if startcol<=s[0]<=min(10,startcol+2)]
  for n in (4,8,12,20,24):families.append(g[:n])
 for i in range(36):
  if time.monotonic()>=END:break
  families.append(rng.sample(weighted[:min(60,len(weighted))],rng.choice((5,8,12,16,20,24))))
 scored=[]
 for ds in families:
  if time.monotonic()>=END:break
  ds=tuple(sorted(set(ds)))
  if ds:scored.append((proxy(ds,compensate(ds))[0]-.0002*len(ds),ds))
 scored.sort();schedule=[ds for _,ds in scored[:35]]
 for _,ds in scored[:8]:
  for _ in range(3):
   if len(ds)>2:schedule.append(tuple(s for s in ds if s!=rng.choice(ds)))
   schedule.append(tuple(sorted(set(ds+(rng.choice(weighted[:60]),)))))
 for ds in schedule:
  if time.monotonic()>=END or len(manifest['trials'])>=80:break
  if not trial(ds):break
 print('complete trials',len(manifest['trials']),'remaining',END-time.monotonic(),flush=True)
