"""Deterministic wide deletion search, exclusively using the fixed workload."""
import json,time,random,importlib.util,pathlib,sys
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier');EXP=ROOT/'experiments/8/candidate_g0008_0004'
sys.path[:0]=['/home/guoliang/open_question_solver',str(ROOT)]
import eval as evaluator
clock=json.loads((EXP/'deadline.json').read_text());start=clock['start_monotonic'];deadline=clock['deadline_monotonic']
def available(seconds=0):return time.monotonic()+seconds<deadline
SEED=801004;rng=random.Random(SEED);source=(EXP/'parent.py').read_text();samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
pop=[tuple(r['objectives']) for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
for p in (ROOT/'generations').glob('*/candidate*.json'):
 try:
  v=json.loads(p.read_text()).get('objectives')
  if v and len(v)==3:pop.append(tuple(v))
 except (ValueError,KeyError):pass
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
parent=load(EXP/'parent.py','frozen_parent').Candidate();a,b,c,d,z,o=parent.setup();basecols=parent._product_columns(a,b,c,d,z,o)
slots=[(k,i,node) for k,bucket in enumerate(basecols[:11]) for i,node in enumerate(bucket)]
(EXP/'columns.json').write_text(json.dumps({'parent_slots':sum(map(len,basecols)),'columns':[[{'position':i,'node':node,'kind':parent.nodes[node].kind} for i,node in enumerate(bucket)] for bucket in basecols]},indent=2)+'\n')
small=np.asarray(samples[::max(1,len(samples)//4096)][:4096]);medium=np.asarray(samples[::max(1,len(samples)//16384)][:16384])
def node_values(circuit,inp,wanted):
 vals=[None]*len(circuit.nodes);zeros=np.zeros(len(inp),dtype=np.uint8)
 for bus in range(4):
  for k,node in enumerate(circuit.input_ids[bus*9:bus*9+9]):vals[node]=((inp[:,bus]>>k)&1).astype(np.uint8)
 for i,n in enumerate(circuit.nodes):
  if vals[i] is not None:continue
  kind=n.kind;q=n.inputs
  if kind=='ZERO':v=zeros
  elif kind=='ONE':v=zeros+1
  elif kind=='NOT':v=1-vals[q[0]]
  elif kind=='AND':v=vals[q[0]]&vals[q[1]]
  elif kind=='OR':v=vals[q[0]]|vals[q[1]]
  elif kind=='XOR':v=vals[q[0]]^vals[q[1]]
  elif kind=='MUX_XOR':v=vals[q[4]]^((vals[q[0]]&vals[q[1]])|(vals[q[2]]&vals[q[3]]))
  else:raise ValueError(kind)
  vals[i]=v
 return {n:vals[n] for n in wanted}
def raws(circuit,inp):return np.asarray(circuit.simulate_many(inp.tolist()),dtype=np.int64)
def evm(inp,raw):
 ref=(inp[:,0]*inp[:,1]+inp[:,2]*inp[:,3])/128.;err=ref-np.floor(raw/128+.5)
 return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))
base_raw=raws(load(EXP/'parent.py','parent_complete').build_circuit(),small);reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128.
values=node_values(parent,small,{n for _,_,n in slots});slotvec={(k,i):values[node].astype(np.int32)*(1<<k) for k,i,node in slots}
def pred(delta):
 error=reference-np.floor((base_raw+delta)/128+.5);return float(np.mean(error*error))
rank=sorted((pred(-slotvec[k,i])-pred(0),k,i,node,float(np.mean(slotvec[k,i])),float(np.var(slotvec[k,i]))) for k,i,node in slots if k>=2)
(EXP/'slot_rank.json').write_text(json.dumps([{'proxy_mse_delta':r[0],'column':r[1],'position':r[2],'node':r[3],'weighted_mean':r[4],'weighted_variance':r[5]} for r in rank],indent=2)+'\n')
obs=sorted([(k,i,n) for k,i,n in slots if n not in (z,o)],key=lambda q:(abs(q[0]-7),q[0],q[1]))
def compensate(deletes,maxbits=4):
 residual=-sum((slotvec[q] for q in deletes),np.zeros(len(small),np.int32));retained=[(k,i,n) for k,i,n in obs if (k,i) not in deletes]
 features=[('one',None,np.ones(len(small),np.int32))];seen=set()
 for k,i,n in retained:
  if n in seen:continue
  seen.add(n);features.append(('node',(k,i),values[n].astype(np.int32)))
  if len(features)>=24:break
 actions=[];best=pred(residual)
 for iteration in range(maxbits):
  if not available():break
  choice=None
  for col in range(2,12):
   for typ,key,vec in features:
    score=pred(residual+(1<<col)*vec)+0.00001*(iteration+1)
    if score<best-1e-7 and (choice is None or score<choice[0]):choice=(score,col,typ,key,vec)
  if choice is None:break
  best,col,typ,key,vec=choice;actions.append((col,typ,key));residual=residual+(1<<col)*vec
 return actions,best
def make_source(deletes,actions):
 lines=['        # Original partial-product slots; reverse-position deletion.','        original = [bucket[:] for bucket in columns]']
 for k,i in sorted(deletes,reverse=True):lines.append(f'        del columns[{k}][{i}]')
 for col,typ,key in actions:lines.append(f"        columns[{col}].append({'one' if typ=='one' else f'original[{key[0]}][{key[1]}]'})")
 needle='        return columns\n\ndef build_circuit():';assert source.count(needle)==1
 return source.replace(needle,'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():')
manifest={'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':1020.2,'evm_db':-58.291617784559755,'partial_product_count':99},'population_objectives':pop,'trials':[],'finalists':[]}
def persist():(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
persist();keys=[(k,i) for _,k,i,_,_,_ in rank];groups={}
for _,k,i,n,_,_ in rank:groups.setdefault(n,[]).append((k,i))
patterns=[]
for n in (1,2,3,4,6,8,10,12,16,20,24):
 patterns.extend([keys[:n],[q for q in keys if q[0]<=6][:n]])
 for lo in (2,3,4,5):patterns.append([q for q in keys if lo<=q[0]<=lo+3][:n])
 for stride in (2,3,5):patterns.append(keys[::stride][:n])
 for group in sorted(groups.values(),key=lambda x:-len(x))[:3]:patterns.append((group+keys)[:n])
 for _ in range(2):
  pool=keys[:min(len(keys),max(15,n*4))];patterns.append(rng.sample(pool,min(n,len(pool))))
ranked=[]
for initial in patterns:
 if not available():break
 deletes=tuple(sorted(set(initial)))
 if len(deletes)>24 or not deletes:continue
 actions,score=compensate(deletes)
 if len(deletes)>=6:
  for _ in range(2):
   if not available():break
   neighbor=tuple(sorted((set(deletes)-{rng.choice(deletes)})|{rng.choice(keys[:45])}))
   if 0<len(neighbor)<=24:
    aa,ss=compensate(neighbor)
    if ss<score:deletes,actions,score=neighbor,aa,ss
 ranked.append((score-0.00012*len(deletes)-0.00005*len(actions),deletes,actions,score))
ranked.sort(key=lambda v:v[0]);queue=[]
for low,high in ((1,3),(4,6),(7,9),(10,12),(13,16),(17,24)):queue.extend([v for v in ranked if low<=len(v[1])<=high][:8])
queue.extend(ranked[:12]);seen=set();best=None;num=0
for quality,deletes,actions,score in queue:
 if not available(55) or num>=80:break
 signature=(deletes,tuple(actions))
 if signature in seen:continue
 seen.add(signature);num+=1;trial=EXP/'trials'/f'{num:03d}';trial.mkdir(parents=True,exist_ok=True)
 path=trial/'candidate.py';path.write_text(make_source(deletes,actions))
 rec={'number':num,'deletions':[list(x) for x in deletes],'compensation':[{'column':col,'type':typ,'observation':key} for col,typ,key in actions],'proxy_mse':score,'rank_quality':quality}
 try:
  module=load(path,f'trial_{num}');circuit=module.build_circuit();circuit.validate();gc=circuit.gatecost().total;pp=circuit.partial_product_count
  rec.update(gate_cost=gc,partial_product_count=pp);es=evm(small,raws(circuit,small));rec['screen_evm_db']=es
  if es < -57.35 and available(40):
   med=evm(medium,raws(circuit,medium));rec['validation_evm_db']=med
   if med < -57.45 and available(48):
    full=evaluator.evaluate(module,ROOT/'stimulus.npy');rec['full']=full;obj=(gc,full['evm_db'],pp)
    rec['non_dominated']=full['evm_db'] < -57.6 and not any(all(p[i]<=obj[i]+1e-8 for i in range(3)) for p in pop)
    if rec['non_dominated']:
     manifest['finalists'].append(rec)
     if best is None or (gc+pp*4,full['evm_db'])<(best['gate_cost']+best['partial_product_count']*4,best['full']['evm_db']):best=rec
  print('trial',num,'removed',len(deletes),'comp',len(actions),'cost',gc,'slots',pp,'screen',es,'full',rec.get('full',{}).get('evm_db'),'remaining',int(deadline-time.monotonic()),flush=True)
 except Exception as e:rec['error']=repr(e);print('trial failed',num,repr(e),flush=True)
 manifest['trials'].append(rec);persist()
manifest['best_trial']=best['number'] if best else None;manifest['search_stop_monotonic']=time.monotonic();persist()
print('SEARCH ENDED best',manifest['best_trial'],'trials',num,'remaining',deadline-time.monotonic(),flush=True)
