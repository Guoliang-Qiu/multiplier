"""Deterministic timed wide-deletion screening on fixed evaluator workload."""
import importlib.util,json,random,sys,time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+1800
root=Path('/home/guoliang/multiplier'); home=root/'experiments/1/candidate_g0001_0004'
sys.path[:0]=[str(root),'/home/guoliang/open_question_solver']
import eval as ev
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
seed=7719; rng=random.Random(seed)
source=(home/'parent.py').read_text();anchor='        return columns\n\ndef build_circuit():'
assert source.count(anchor)==1

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def emit(deleted,additions):
 lines=['        # Delete original column positions in reverse order.']
 for c in sorted(set(c for c,p in deleted)):
  lines += [f'        del columns[{c}][{p}]' for p in sorted((p for col,p in deleted if col==c),reverse=True)]
 lines += [f'        columns[{c}].append({expr})' for c,expr in additions]
 return source.replace(anchor,'\n'.join(lines)+'\n'+anchor)

parent=load(home/'parent.py','wide_parent').Candidate(); a,b,c,d,z,o=parent.setup()
columns=parent._product_columns(a,b,c,d,z,o)
original=[[int(n) for n in row] for row in columns]
slots=[(c,p,n) for c in range(4,11) for p,n in enumerate(columns[c]) if n!=z]
parent._columns=columns;parent.partial_product_count=sum(map(len,columns));parent._compress_columns();parent._build_outputs();parent.validate()
data=ev.load_stimulus(root/'stimulus.npy',num_inputs=4);small=data[::256];large=data[::32]
base=np.asarray(parent.simulate_many(small.tolist()),dtype=np.int64)
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
nodes=sorted(set(n for c,p,n in slots));signals={n:np.zeros(len(small),dtype=np.uint8) for n in nodes}
for k in range(0,len(small),64):
 packed=_simulate_packed_values(parent,small[k:k+64].tolist(),input_width=9)
 for n in nodes:signals[n][k:k+64]=np.fromiter(((packed[n]>>j)&1 for j in range(min(64,len(small)-k))),dtype=np.uint8)
features=[]
for c,p,n in slots:
 v=signals[n].astype(float)*(1<<c)
 crossing=np.mean(np.floor((base-v)/128+.5)!=np.floor(base/128+.5))
 features.append({'column':c,'position':p,'node':n,'mean':float(v.mean()),'variance':float(v.var()),'crossing':float(crossing)})
(home/'original_columns.json').write_text(json.dumps({'columns':original,'slots':features,'parent_slot_count':parent.partial_product_count},indent=2))
keys=[(c,p) for c,p,n in slots];nodes_at={(c,p):n for c,p,n in slots}
def proxy(g):
 lost=sum((signals[nodes_at[k]].astype(np.int64)*(1<<k[0]) for k in g),np.zeros(len(small),dtype=np.int64))
 rounded=np.floor((base-lost)/128+.5);mse=np.mean((ref-rounded)**2)
 crossing=np.mean(rounded!=np.floor(base/128+.5));reuse=len(g)-len({nodes_at[k] for k in g})
 return float(100*mse+.07*abs(lost.mean())/128+.04*lost.std()/128+.12*crossing-.06*len(g)-.08*reuse)
rank=sorted(keys,key=lambda k:(next(f['crossing']*20+f['variance']**.5/128+abs(f['mean'])/128 for f in features if (f['column'],f['position'])==k),k))
groups=set()
def put(g):
 g=tuple(sorted(set(g)))
 if 0<len(g)<=24:groups.add(g)
for size in (1,2,3,4,6,8,10,12,16,20,24):put(rank[:size])
for c in range(4,11):
 local=[k for k in rank if k[0]==c]
 for size in (1,2,3,4,6,8):put(local[:size])
for c in range(4,10):
 for width in (2,3,4):put([k for k in rank if c<=k[0]<c+width][:min(24,width*4)])
for n in nodes:
 repeated=[k for k in keys if nodes_at[k]==n]
 if len(repeated)>1:put(repeated)
for i in range(75):put(rng.sample(keys,min(len(keys),rng.choice((4,6,8,12,16,20,24)))))
for restart in range(25):
 g=set(rng.choice(tuple(sorted(groups))))
 for iteration in range(8):
  if time.monotonic()>=deadline:break
  pool=rng.sample(keys,min(24,len(keys)))
  proposals=[g|{k} for k in pool if k not in g and len(g)<24]+[g-{k} for k in g if len(g)>1]
  if not proposals:break
  trial=min(proposals,key=proxy);put(trial)
  if proxy(trial)<proxy(g):g=set(trial)
  else:break
ordered=sorted(groups,key=proxy);short=[]
for g in ordered:
 if len(short)>=75:break
 if sum(len(set(g)&set(h))/len(set(g)|set(h))>.75 for h in short)>=3:continue
 short.append(g)
manifest={'seed':seed,'budget_seconds':1800,'start_monotonic':start,'deadline_monotonic':deadline,'stimulus':str(root/'stimulus.npy'),'parent':{'gate_cost':parent.gatecost().total,'evm_db':-57.61668813404249,'partial_product_count':parent.partial_product_count},'trial_count':0,'trials':[],'best':None}
def mse(circuit,samples):
 raw=np.asarray(circuit.simulate_many(samples.tolist()),dtype=np.int64)
 exact=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
 return float(np.mean((exact-np.floor(raw/128+.5))**2))
for group in short:
 if time.monotonic()+60>=deadline or manifest['trial_count']>=80:break
 lost=sum((signals[nodes_at[k]].astype(np.int64)*(1<<k[0]) for k in group),np.zeros(len(small),dtype=np.int64))
 retained={n for c,p,n in slots if (c,p) not in group and c<=8}
 options=[]
 for col in range(4,11):
  for n in sorted(retained):
   v=signals[n].astype(np.int64)*(1<<col);options.append((float(np.mean((lost-v)**2)),col,str(n),n))
  options.append((float(np.mean((lost-(1<<col))**2)),col,'one',None))
 options.sort()
 for choice in (None,options[0]):
  if time.monotonic()+60>=deadline or manifest['trial_count']>=80:break
  idx=manifest['trial_count'];path=home/f'trial_{idx:03d}';path.mkdir(exist_ok=True)
  adds=[] if choice is None else [(choice[1],choice[2])]
  candidate=path/'candidate.py';candidate.write_text(emit(group,adds))
  record={'id':idx,'deleted_original_slots':group,'compensation':adds,'observations':[] if choice is None or choice[3] is None else [choice[3]],'proxy':proxy(group),'source':str(candidate)}
  manifest['trial_count']+=1
  try:
   module=load(candidate,'trial_'+str(idx));circuit=module.build_circuit();circuit.validate()
   record['gate_cost']=circuit.gatecost().total;record['partial_product_count']=circuit.partial_product_count
   record['screen_mse']=mse(circuit,small)
   if record['screen_mse']<.112 and time.monotonic()+45<deadline:
    record['validation_mse']=mse(circuit,large)
    if record['validation_mse']<.106 and record['gate_cost']<=970 and time.monotonic()+100<deadline:
     metrics=ev.evaluate(module,root/'stimulus.npy');record['complete_metrics']=metrics
     record['eligible']=metrics['evm_db']< -57.6 and (record['gate_cost']<963.2 or record['partial_product_count']<90)
     if record['eligible'] and (manifest['best'] is None or (record['gate_cost'],metrics['evm_db'],record['partial_product_count'])<(manifest['best']['gate_cost'],manifest['best']['complete_metrics']['evm_db'],manifest['best']['partial_product_count'])):manifest['best']=record.copy()
  except Exception as exc:record['failure']=repr(exc)
  manifest['trials'].append(record);(path/'metrics.json').write_text(json.dumps(record,indent=2));(home/'manifest.json').write_text(json.dumps(manifest,indent=2))
  print(json.dumps({k:record.get(k) for k in ('id','gate_cost','partial_product_count','screen_mse','validation_mse','eligible','failure')}),flush=True)
manifest['end_monotonic']=time.monotonic();manifest['stop_reason']='deadline' if time.monotonic()+60>=deadline else 'trial_cap_or_exhaustion'
(home/'manifest.json').write_text(json.dumps(manifest,indent=2));print('SEARCH_COMPLETE',json.dumps({'trials':manifest['trial_count'],'best':manifest['best'],'elapsed':time.monotonic()-start}),flush=True)
