"""Deterministic bounded wide partial-product search; only fixed stimulus.npy."""
from __future__ import annotations
import importlib.util, json, os, pathlib, random, time, math, sys, subprocess
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/13/candidate_g0013_0007'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,'/home/guoliang/open_question_solver')
import eval as evaluation
SEED=130007; rng=random.Random(SEED)
TIMING=json.loads((HERE/'deadline.json').read_text()); start=TIMING['start']; deadline=TIMING['deadline']
PARENT=HERE/'parent.py'; SOURCE=PARENT.read_text()
assert SOURCE.count('        return columns\n')==1

def load(path):
 spec=importlib.util.spec_from_file_location('trial_candidate_'+str(time.monotonic_ns()),path)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
parent=load(PARENT)
class Inspector(parent.Candidate):
 def _compress_columns(self):
  self.original=[col[:] for col in self._columns]
  return super()._compress_columns()
base=Inspector()._build_circuit(); original=base.original
assert sum(map(len,original))==97
slots=[(c,p) for c in range(11) for p in range(len(original[c])) if original[c][p] not in (base._zero,base._one)]
samples=evaluation.load_stimulus(ROOT/'stimulus.npy',num_inputs=4)
small=samples[np.arange(0,len(samples),max(1,len(samples)//2048))[:2048]]
large=samples[np.arange(0,len(samples),max(1,len(samples)//16384))[:16384]]

def node_values(circuit, observations, inputs):
 # Vectorized semantic evaluation of already-built partial-product nodes;
 # never reconstructs, changes, or optimizes the circuit graph.
 n=len(inputs); v={}
 for i,node in enumerate(circuit.nodes):
  k=node.kind
  if k.startswith('IN_'):
   bus='ABCD'.index(k[-1]); bit=circuit.input_ids.index(i)%9
   v[i]=((inputs[:,bus] >> bit)&1).astype(np.uint8)
  elif k=='ZERO': v[i]=np.zeros(n,dtype=np.uint8)
  elif k=='ONE': v[i]=np.ones(n,dtype=np.uint8)
  else:
   x=[v[t] for t in node.inputs]
   if k=='NOT': val=1-x[0]
   elif k=='AND': val=x[0]&x[1]
   elif k=='OR':val=x[0]|x[1]
   elif k=='XOR':val=x[0]^x[1]
   elif k=='MUX_XOR':val=x[4]^((x[0]&x[1])|(x[2]&x[3]))
   else: raise ValueError(k)
   v[i]=val
 return {s:v[original[s[0]][s[1]]] for s in observations}
values=node_values(base,slots,small)
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128
baseraw=np.array(base.simulate_many(small.tolist()),dtype=np.int64)
baseerr=ref-np.floor(baseraw/128+0.5)
# Distinct original slots and their repeated uses each retain their own position.
slotinfo=[]
for s in slots:
 c,p=s;signal=values[s].astype(np.float64); v=(2**c)*signal
 # favor low weighted error; highly correlated repeated nodes give diversity
 benefit=2*np.mean(baseerr*v/128)-np.mean((v/128)**2)
 slotinfo.append((s,benefit,float(signal.mean())))
rank=[s for s,_,_ in sorted(slotinfo,key=lambda item:(-item[1],item[0]))]
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
pop=[r['objectives'] for r in archive]
parentobj=[1019.0,-58.291617784559755,97]
manifest={'seed':SEED,'start':start,'deadline':deadline,'parent':parentobj,'original_columns':[[int(x) for x in row] for row in original], 'slot_rank':[(list(s),b,m) for s,b,m in slotinfo], 'trials':[], 'population':pop}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

def dominated(obj):
 return any(all(a<=b+1e-9 for a,b in zip(other,obj)) and any(a<b-1e-9 for a,b in zip(other,obj)) for other in pop)

def make_source(deletions,compensations):
 lines=['        # Wide-stage original positions: these refer to the frozen parent layout.']
 for col,pos in sorted(deletions,reverse=True): lines.append(f'        del columns[{col}][{pos}]')
 for col,kind,feature in compensations:
  if kind=='one': expr='one'
  elif kind=='not': expr=f'self._not(original[{feature[0]}][{feature[1]}])'
  else: expr=f'original[{feature[0]}][{feature[1]}]'
  lines.append(f'        columns[{col}].append({expr})')
 # Capture pre-deletion observations without moving compression or output assembly.
 lines.insert(1,'        original = [bucket[:] for bucket in columns]')
 return SOURCE.replace('        return columns\n','\n'.join(lines)+'\n        return columns\n')

def approximate(dels,comps):
 delta=sum((values[s].astype(np.int32)<<s[0] for s in dels),np.zeros(len(small),dtype=np.int32))
 for col,kind,s in comps:
  if kind=='one':vv=np.ones(len(small),dtype=np.int32)
  else:
   vv=values[s].astype(np.int32)
   if kind=='not':vv=1-vv
  delta-=vv<<col
 pred=np.floor((baseraw-delta)/128+0.5)
 err=ref-pred
 return float(np.mean(err*err)),float(np.mean(err)),float(np.mean(delta))

# Candidate compensation: weighted constants and reused semantic observations,
# plus their inverted predicates; greedy coordinate descent optimizes rounded MSE.
observations=[s for s in rank if s[0]<=7][:24]
def compensate(dels):
 selected=[]; baseline=approximate(dels,selected)[0]
 for _ in range(3):
  if time.monotonic()>=deadline-90:break
  choices=[(col,'one',None) for col in range(3,11)]
  choices += [(col,k,s) for col in range(3,11) for s in observations if s not in dels for k in ('bit','not') if col>=s[0]]
  best=(baseline,None)
  for item in choices:
   if item in selected:continue
   score=approximate(dels,selected+[item])[0]+0.00004*(len(selected)+1)
   if score<best[0]-0.000001:best=(score,item)
  if best[1] is None:break
  selected.append(best[1]);baseline=best[0]
 return selected

seen=set(); candidates=[]
# progressively widen; contiguous, sparse, bias-ranked, same-node repeated,
# randomized restart and backward deletion provide deliberately diverse sets.
for width in (1,2,3,4,5,6,8,10,12,16,20,24):
 for variant in range(12):
  if variant<3: dels=tuple(s for s in slots if variant<=s[0]<=variant+3)[:width]
  elif variant<6: dels=tuple(rank[variant-3:variant-3+width])
  elif variant<9:
   ordered=sorted(slots,key=lambda s:(s[0]%3,(s[0]+s[1])%5,s[0],s[1]));dels=tuple(ordered[variant-6:variant-6+width])
  else:
   chosen=rng.sample(rank[:min(len(rank),max(20,width*3))],min(width,len(rank)));dels=tuple(chosen)
  if not dels:continue
  dels=tuple(sorted(set(dels)))
  if dels not in seen: seen.add(dels); candidates.append(dels)
# deterministic greedy beam: progressively add favorable slots, then drop weak slots.
beam=[tuple()]
for width in range(1,25):
 if time.monotonic()>=deadline-90:break
 expanded=[]
 for ds in beam:
  for s in rank[:36]:
   if s not in ds:
    new=tuple(sorted(ds+(s,)))
    score,bias,_=approximate(new,[])
    expanded.append((score-0.000025*len(new)+0.00001*abs(bias),new))
 expanded.sort(key=lambda t:(t[0],t[1])); beam=[]
 for _,ds in expanded:
  if ds not in beam:beam.append(ds)
  if len(beam)>=5:break
 for ds in beam:
  if ds not in seen: seen.add(ds);candidates.append(ds)
  for drop in ds:
   shrunk=tuple(s for s in ds if s!=drop)
   if shrunk and shrunk not in seen:seen.add(shrunk);candidates.append(shrunk)
# rank by approximate rounded-error proxy, savings and diversity.
candidates.sort(key=lambda ds:(approximate(ds,[])[0]-0.00012*len(ds),len(ds),ds))
# Preserve progressive sizes by interleaving widths; trial budget never exceeds 80.
bywidth={w:[] for w in range(1,25)}
for ds in candidates:bywidth[len(ds)].append(ds)
ordered=[]
for w in (1,2,3,4,5,6,8,10,12,16,20,24,7,9,11,13,14,15,17,18,19,21,22,23):
 ordered.extend(bywidth[w][:max(2,8 if w<=8 else 3)])

best=None
for number,ds in enumerate(ordered[:80]):
 if time.monotonic()>=deadline-90:break
 trialdir=HERE/f'trial_{number:03d}';trialdir.mkdir(exist_ok=True)
 comps=compensate(ds)
 source=trialdir/'candidate.py';source.write_text(make_source(ds,comps))
 proxy=approximate(ds,comps)
 record={'number':number,'deletions':ds,'compensations':comps,'proxy':proxy,'path':str(source)}
 try:
  circuit=load(source).build_circuit();circuit.validate()
  record['small_mse']=float(np.mean((ref-np.floor(np.asarray(circuit.simulate_many(small.tolist()))/128+0.5))**2))
  if record['small_mse']>float(np.mean(baseerr**2))*1.18:
   record['status']='small_reject'
  else:
   refbig=(large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64)/128
   rawbig=np.array(circuit.simulate_many(large.tolist()))
   record['large_mse']=float(np.mean((refbig-np.floor(rawbig/128+0.5))**2))
   cost=circuit.gatecost().total; count=circuit.partial_product_count
   record['screen_cost']=cost;record['slots']=count
   if record['large_mse']>float(np.mean(baseerr**2))*1.12 or cost>=1019 or count>=97:
    record['status']='large_reject'
   else:
    record['status']='full_pending'
    # Full standalone tool checks only for shortlisted promising configurations.
    env={**os.environ,'OPEN_QUESTION_SOLVER_ROOT':'/home/guoliang/open_question_solver'}
    gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(source)],capture_output=True,text=True,env=env,timeout=30,check=True)
    ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,env=env,timeout=max(45,min(75,deadline-time.monotonic()-10)),check=True)
    record['gate_cost_tool']=json.loads(gc.stdout);record['eval_tool']=json.loads(ev.stdout)
    obj=[record['gate_cost_tool']['gate_cost'],record['eval_tool']['evm_db'],record['gate_cost_tool']['partial_product_count']]
    record['objectives']=obj
    record['status']='eligible' if obj[1]<-57.6 and not dominated(obj) and all((obj[i]<=parentobj[i] for i in (0,2))) else 'full_reject'
    if record['status']=='eligible' and (best is None or (obj[0],obj[2],obj[1])<(best['objectives'][0],best['objectives'][2],best['objectives'][1])):best=record
 except Exception as e: record['status']='error';record['exception']=repr(e)
 (trialdir/'result.json').write_text(json.dumps(record,indent=2)+'\n')
 manifest['trials'].append(record);manifest['best']=best
 (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(number,record['status'],len(ds),round(record['small_mse'],5) if 'small_mse' in record else None,record.get('objectives'),flush=True)
print('search complete',len(manifest['trials']),'remaining',round(deadline-time.monotonic()),'best',best and best['objectives'],flush=True)
