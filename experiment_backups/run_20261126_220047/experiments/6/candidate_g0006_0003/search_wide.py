"""Deterministic wide deletion heuristic using the fixed stimulus and immutable parent."""
import importlib.util, json, random, sys, time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60
ROOT=Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/6/candidate_g0006_0003'
SEED=60003;rng=random.Random(SEED);sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
PARENT=HERE/'parent.py'
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'budget_seconds':1800,'trial_cap':80,'parent':{'gate_cost':972.2,'evm_db':-58.026732013627964,'partial_product_count':93},'trials':[],'finalists':[],'chosen':None}
def save(): (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
save()
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
mod=load(PARENT,'wide_parent_60003');base=mod.Candidate();a,b,c,d,z,o=base.setup();original=base._product_columns(a,b,c,d,z,o)
slots=[(col,pos) for col in range(4,11) for pos,node in enumerate(original[col]) if node not in (z,o)]
(HERE/'original_columns.json').write_text(json.dumps({str(i):[{'position':j,'node':n,'kind':base.nodes[n].kind} for j,n in enumerate(row)] for i,row in enumerate(original)},indent=2))
source=PARENT.read_text();needle='        cols[4][1] = self._or(selected, two)\n        return cols';assert source.count(needle)==1
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r');small=np.asarray(samples[::256],dtype=np.int64);large=np.asarray(samples[::32],dtype=np.int64)
small_inputs=small.tolist();large_inputs=large.tolist()
ref_small=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128;ref_large=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128
norm_small=float(np.dot(ref_small,ref_small));norm_large=float(np.dot(ref_large,ref_large))
values={s:np.zeros(len(small),dtype=np.float64) for s in slots}
for i in range(0,len(small_inputs),64):
 if time.monotonic()>=deadline:break
 packed=_simulate_packed_values(base,small_inputs[i:i+64],input_width=9)
 for s in slots:
  bits=packed[original[s[0]][s[1]]];values[s][i:i+64]=[(bits>>k)&1 for k in range(min(64,len(small)-i))]
parent_raw=np.asarray(mod.build_circuit().simulate_many(small_inputs),dtype=np.float64)
weighted={s:values[s]*(1<<s[0]) for s in slots}
usage={}
for row in original:
 for n in row:usage[n]=usage.get(n,0)+1
cone={s:(1 if usage[original[s[0]][s[1]]]==1 else .12)*(1+len(base.nodes[original[s[0]][s[1]]].inputs)) for s in slots}
def proxy(rem,comp=()):
 delta=sum((weighted[s] for s in rem),np.zeros(len(small)))
 for col,obs,neg in comp:delta-=(1-values[obs] if neg else values[obs])*(1<<col) if obs else (1<<col)
 raw=parent_raw-delta;err=ref_small-np.floor(raw/128+.5)
 return float(np.mean(err*err)+.004*abs(np.mean(err))+.008*np.mean(np.floor(parent_raw/128+.5)!=np.floor(raw/128+.5))-.00042*sum(cone[s] for s in rem)+.00045*len(comp)+.00012*len({obs for _,obs,_ in comp if obs}))
def fit_comp(rem):
 best=();score=proxy(rem);retained=[s for s in slots if s not in rem and s[0]<=8]
 residual=ref_small-np.floor(parent_raw/128+.5)+sum((weighted[s] for s in rem),np.zeros(len(small)))/128
 ranked=sorted(retained,key=lambda s:-abs(float(np.dot(values[s]-.5,residual))))[:9]
 options=[(col,None,False) for col in (5,6,7,8,9)]+[(col,s,neg) for s in ranked for col in (5,6,7,8,9) for neg in (False,True)]
 for _ in range(3):
  if time.monotonic()>=deadline:break
  candidates=sorted(((proxy(rem,best+(x,)),x) for x in options if x not in best),key=lambda v:v[0])
  if candidates and candidates[0][0]<score-.00002:score,x=candidates[0];best+=(x,)
  else:break
 return best
def make_source(rem,comp):
 assert len(rem)<=24 and len(comp)<=8 and all(s in slots for s in rem)
 observed=tuple(sorted({s for _,s,_ in comp if s is not None}))
 code='        # Original pre-compression (column, position) deletions.\n'
 code+=f'        observations = {{(col, pos): cols[col][pos] for col, pos in {observed!r}}}\n'
 code+=f'        for col, pos in {tuple(sorted(rem,reverse=True))!r}:\n            cols[col].pop(pos)\n'
 for col,obs,neg in comp:
  bit='one' if obs is None else f'observations[{obs!r}]'
  if neg:bit=f'self._not({bit})'
  code+=f'        cols[{col}].append({bit})\n'
 return source.replace(needle,needle.replace('        return cols',code+'        return cols'))
def screen(circuit,inputs,ref,norm):
 raw=np.asarray(circuit.simulate_many(inputs),dtype=np.float64);err=ref-np.floor(raw/128+.5)
 return {'evm_db':float(10*np.log10(np.dot(err,err)/norm)),'mse':float(np.mean(err*err)),'bias':float(np.mean(err))}
def trial(rem,comp,tag):
 if time.monotonic()+20>=deadline or len(manifest['trials'])>=80:return
 idx=len(manifest['trials']);path=HERE/'trials'/f'trial_{idx:03}_{tag}.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(make_source(rem,comp))
 record={'source':str(path.relative_to(ROOT)),'deletions':sorted(rem),'observations':sorted({s for _,s,_ in comp if s is not None}),'compensation':[{'column':col,'observation':obs,'negated':neg} for col,obs,neg in comp],'proxy_score':proxy(rem,comp),'seed':SEED}
 try:
  circuit=load(path,'wide_trial_60003_'+str(idx)).build_circuit();circuit.validate();record['gate_cost']=circuit.gatecost().total;record['partial_product_count']=circuit.partial_product_count
  record['small']=screen(circuit,small_inputs,ref_small,norm_small)
  if record['small']['evm_db'] < -57.72 and time.monotonic()+25<deadline:record['large']=screen(circuit,large_inputs,ref_large,norm_large)
 except Exception as exc:record['error']=repr(exc)
 manifest['trials'].append(record);save()
ordered=sorted(slots);bias_rank=sorted(slots,key=lambda s:abs(float(np.mean(weighted[s]))));cone_rank=sorted(slots,key=lambda s:-cone[s]);sparse=sorted(slots,key=lambda s:(s[0]%3,s[0],s[1]));seen=set();proposals=[]
def offer(rem):
 key=tuple(sorted(set(rem)))
 if key and len(key)<=24 and key not in seen:seen.add(key);proposals.append((proxy(key),key))
for size in (1,2,3,4,5,6,8,10,12,16,20,24):
 if time.monotonic()>=deadline:break
 for order in (ordered,bias_rank,cone_rank,sparse,ordered[::-1]):offer(order[:size])
 for offset in (0,3,7,11,17,23):offer(ordered[offset:offset+size])
beam=[()]
for depth in range(1,25):
 if time.monotonic()>=deadline:break
 expansions=[]
 for item in beam:
  pool=[s for s in slots if s not in item]
  if len(pool)>24:pool=rng.sample(pool,24)
  for s in pool:expansions.append((proxy(item+(s,)),tuple(sorted(item+(s,)))))
 expansions.sort();beam=list(dict.fromkeys(x for _,x in expansions[:14]))
 if depth in (1,2,3,4,6,8,10,12,16,20,24):
  for x in beam[:4]:offer(x)
for restart in range(12):
 if time.monotonic()>=deadline:break
 x=tuple(rng.sample(slots,rng.randint(8,24)))
 for step in range(25):
  if time.monotonic()>=deadline:break
  variants=[x]
  for _ in range(12):
   y=list(x)
   if y:y.pop(rng.randrange(len(y)))
   if not y:y.append(rng.choice(slots))
   if rng.random()<.65 and len(y)<24:y.append(rng.choice([s for s in slots if s not in y]))
   variants.append(tuple(sorted(y)))
  x=min(variants,key=proxy)
 offer(x)
proposals.sort();chosen=[]
for width in (1,2,3,4,5,6,8,10,12,16,20,24):chosen.extend([x for _,x in proposals if len(x)==width][:5])
chosen.extend([x for _,x in proposals[:35]]);chosen=list(dict.fromkeys(chosen))[:80]
manifest['proposal_count']=len(proposals);manifest['scheduled_count']=len(chosen);save()
for rem in chosen:
 if time.monotonic()+25>=deadline or len(manifest['trials'])>=80:break
 comp=fit_comp(rem);trial(rem,comp,'comp' if comp else 'plain')
 if comp and len(manifest['trials'])<80 and time.monotonic()+25<deadline:
  if manifest['trials'][-1].get('small',{}).get('evm_db',0)>-57.7:trial(rem,(),'plain')
manifest['search_elapsed_seconds']=time.monotonic()-start;manifest['search_stopped_at_deadline']=time.monotonic()>=deadline;save()
print(json.dumps({'trials':len(manifest['trials']),'elapsed':manifest['search_elapsed_seconds'],'best_small':sorted([{'source':x['source'],'evm_db':x['small']['evm_db'],'cost':x['gate_cost'],'slots':x['partial_product_count']} for x in manifest['trials'] if 'small' in x],key=lambda x:x['evm_db'])[:12]},indent=2))
