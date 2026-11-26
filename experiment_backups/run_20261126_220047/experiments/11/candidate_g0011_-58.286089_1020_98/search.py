"""Bounded deterministic wide-slot mutation over the configured stimulus."""
import json, time, random, sys
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier'); D=R/'experiments/11/candidate_g0011_0003'
sys.path[:0]=[str(R.parent/'open_question_solver'),str(R)]
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
import eval as evaluator
clock=json.loads((D/'clock.json').read_text()); deadline=clock['deadline']; rng=random.Random(clock['seed'])
src=(D/'parent.py').read_text(); parent=evaluator.load_module(D/'parent.py')
probe=parent.Candidate(); a,b,c,d,z,o=probe.setup(); cols=probe._product_columns(a,b,c,d,z,o)
assert sum(map(len,cols))==100
stim=evaluator.load_stimulus(R/'stimulus.npy',num_inputs=4)
samples=stim[::256][:4096]; packed=[_simulate_packed_values(probe,[tuple(map(int,row)) for row in samples[i:i+64]],input_width=9) for i in range(0,len(samples),64)]
slots=[(c,p,n) for c in range(2,11) for p,n in enumerate(cols[c]) if n not in (z,o)]
feat={n:np.asarray([((v[n]>>j)&1) for k,v in enumerate(packed) for j in range(len(samples[k*64:k*64+64]))],dtype=np.int64) for _,_,n in slots}
base=np.asarray(parent.build_circuit().simulate_many(samples.tolist()),dtype=np.int64)
ref=samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]
def score(delta):
 rounded=np.floor((base-delta)/128+.5)*128
 return float(np.mean((rounded-ref)**2))
rank=sorted(slots,key=lambda t:abs(np.mean((base-ref)*feat[t[2]])*(1<<t[0])),reverse=True)
orders=[rank,sorted(slots,key=lambda t:(t[0],t[1])),sorted(slots,key=lambda t:(-t[0],t[1])),sorted(slots,key=lambda t:(t[1],t[0])),sorted(slots,key=lambda t:t[2])]
for _ in range(10):
 s=slots[:];rng.shuffle(s);orders.append(s)
sets={}
for order in orders:
 if time.monotonic()>=deadline:break
 chosen=[]; pool=order[:];delta=np.zeros(len(samples),dtype=np.int64)
 for i in range(24):
  if time.monotonic()>=deadline or not pool:break
  candidates=pool[:min(len(pool),24)]
  x=min(candidates,key=lambda t:score(delta+(feat[t[2]]<<t[0]))-.00002*t[0])
  chosen.append((x[0],x[1]));pool.remove(x);delta+=feat[x[2]]<<x[0]
  if len(chosen) in (2,4,6,8,10,12,16,20,24):sets[tuple(sorted(chosen))]=score(delta)
 # backward-pruned large sets
 for n in (12,16,20,24):
  cur=chosen[:n]
  for _ in range(3):
   if len(cur)<4 or time.monotonic()>=deadline:break
   x=min(cur,key=lambda v:score(sum((feat[cols[c][p]]<<c for c,p in cur if (c,p)!=v),np.zeros(len(samples),dtype=np.int64))))
   cur.remove(x);sets[tuple(sorted(cur))]=score(sum((feat[cols[c][p]]<<c for c,p in cur),np.zeros(len(samples),dtype=np.int64)))
archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())
pop=[r['objectives'] for r in archive['records']]
def dominated(v):return any(all(p[i]<=v[i]+1e-8 for i in range(3)) and any(p[i]<v[i]-1e-8 for i in range(3)) for p in pop)
def options(deleted):
 delta=sum((feat[cols[c][p]]<<c for c,p in deleted),np.zeros(len(samples),dtype=np.int64))
 # Conditional-mean-like greedy weighted action, with retained observations reused.
 available=[(c,p,n) for c,p,n in rank if (c,p) not in deleted and c>=3][:12]
 out=[()]
 for initial in ((),((7,'one',None),),((8,'one',None),)):
  actions=list(initial)
  for _ in range(3):
   if time.monotonic()>=deadline:break
   existing=sum(((feat[n] if typ=='node' else 1)<<c for c,typ,n in actions),np.zeros(len(samples),dtype=np.int64))
   trials=[]
   for col in range(3,11):
    for typ,node in [('one',None)]+[('node',n) for _,_,n in available]:
     if (col,typ,node) in actions:continue
     addition=(feat[node] if typ=='node' else 1)<<col
     v=np.floor((base-delta+existing+addition)/128+.5)*128
     trials.append((float(np.mean((v-ref)**2))+.0001*(typ=='node'),col,typ,node))
   if not trials:break
   _,col,typ,node=min(trials);actions.append((col,typ,node));out.append(tuple(actions))
 return list(dict.fromkeys(out))
def generate(deleted,actions):
 text='        # Original slot indices; reverse-order deletion preserves positions.\n'
 text+='        retained = [bucket[:] for bucket in all_columns]\n'
 text+=f'        for col, pos in sorted({tuple(deleted)!r}, reverse=True):\n            all_columns[col].pop(pos)\n'
 for col,typ,node in actions:
  if typ=='one':text+=f'        all_columns[{col}].append(one)\n'
  else:
   k,p=next((k,p) for k,p,n in available_global if n==node and (k,p) not in deleted)
   text+=f'        all_columns[{col}].append(retained[{k}][{p}])\n'
 return src.replace('        return all_columns\n',text+'        return all_columns\n',1)
available_global=slots
queue=[]
for size in (2,4,6,8,10,12,16,20,24,5,7,9,11,15,19,23):
 queue.extend(k for v,k in sorted((v,k) for k,v in sets.items() if len(k)==size)[:2])
queue+= [k for v,k in sorted((v,k) for k,v in sets.items())[:12]]
queue=list(dict.fromkeys(queue))
manifest={'clock':clock,'parent':{'gate_cost':1038,'evm_db':-58.34955620145295,'partial_product_count':100},'original_columns':cols,'population_objectives':pop,'trials':[],'best':None}
mfile=D/'manifest.json'; mfile.write_text(json.dumps(manifest,indent=2)+'\n')
for deleted in queue:
 if time.monotonic()>deadline-85 or len(manifest['trials'])>=80:break
 for actions in options(deleted):
  if time.monotonic()>deadline-85 or len(manifest['trials'])>=80:break
  idx=len(manifest['trials']);td=D/'trials'/f'{idx:03d}';td.mkdir(parents=True,exist_ok=True);path=td/'candidate.py';path.write_text(generate(deleted,actions))
  trial={'index':idx,'deletions':deleted,'observations':[n for c,t,n in actions if t=='node'],'compensation':actions,'proxy':sets.get(deleted),'source':str(path),'seed':clock['seed']}
  try:
   mod=evaluator.load_module(path);circ=mod.build_circuit(); cost=circ.gatecost().total;count=circ.partial_product_count;trial.update(gate_cost=cost,partial_product_count=count)
   for name,sub,threshold in [('screen',stim[::256][:4096],-56.8),('validation',stim[::32][:32768],-57.45)]:
    if time.monotonic()>deadline-60:break
    raw=np.asarray(circ.simulate_many(sub.tolist()),dtype=np.float64)
    truth=(sub[:,0]*sub[:,1]+sub[:,2]*sub[:,3])/128
    evm=float(20*np.log10(np.linalg.norm(np.floor(raw/128+.5)-truth)/np.linalg.norm(truth)))
    trial[name+'_evm_db']=evm
    if evm>=threshold:break
   if trial.get('validation_evm_db',0)<-57.45 and time.monotonic()<deadline-48:
    full=evaluator.evaluate(mod,R/'stimulus.npy');trial['full']=full
    vec=(cost,full['evm_db'],count);trial['eligible']=full['evm_db']<-57.6 and not dominated(vec)
    if trial['eligible']:
     trial['selection_score']=cost+5*count+120*max(0,full['evm_db']+58)
     if manifest['best'] is None or trial['selection_score']<manifest['best']['selection_score']:manifest['best']=dict(trial)
  except Exception as exc:trial['exception']=repr(exc)
  manifest['trials'].append(trial);mfile.write_text(json.dumps(manifest,indent=2)+'\n')
  print(json.dumps({k:trial.get(k) for k in ('index','gate_cost','partial_product_count','screen_evm_db','validation_evm_db','eligible','exception')}),flush=True)
manifest['finished_monotonic']=time.monotonic();mfile.write_text(json.dumps(manifest,indent=2)+'\n')
print('SEARCH_DONE',len(manifest['trials']),'best',None if manifest['best'] is None else manifest['best']['index'],flush=True)
