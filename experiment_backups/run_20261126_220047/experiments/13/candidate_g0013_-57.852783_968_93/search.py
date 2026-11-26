"""Bounded deterministic search over original pre-compression slots; only stimulus.npy."""
import os,sys,time,json,pathlib,random,subprocess,shutil,math
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); H=R/'experiments/13/candidate_g0013_0003'
S='/home/guoliang/open_question_solver'; sys.path[:0]=[S,str(R)]
import eval as E
D=json.loads((H/'deadline.json').read_text()); deadline=D['deadline']; seed=130003
rng=random.Random(seed); parent=(H/'parent.py').read_text(); P=E.load_module(H/'parent.py')
x=P.Candidate(); compress=x._compress_columns
def capture():
 x.original=[list(bucket) for bucket in x._columns];compress()
x._compress_columns=capture; circuit=x._build_circuit(); columns=x.original
X=np.load(R/'stimulus.npy',mmap_mode='r'); idx=np.random.default_rng(seed).permutation(len(X))[:18000]
small=X[idx[:2048]].astype(np.int64); large=X[idx[:12000]].astype(np.int64)
ins1=[tuple(map(int,row)) for row in small]; ins2=[tuple(map(int,row)) for row in large]
base=np.asarray(circuit.simulate_many(ins1),dtype=np.int64)
ref=lambda v:(v[:,0]*v[:,1]+v[:,2]*v[:,3])/128
r1=ref(small); r2=ref(large)
def evm(raw,reference):
 error=np.floor(np.asarray(raw)/128+0.5)-reference
 return float(10*np.log10(np.dot(error,error)/np.dot(reference,reference)))
# Vectorize all precompression gate values over actual configured workload subset.
V=[None]*len(circuit.nodes)
for i,node in enumerate(circuit.nodes):
 k=node.kind; src=[V[j] for j in node.inputs]
 if k=='ZERO': v=np.zeros(len(small),dtype=np.uint8)
 elif k=='ONE': v=np.ones(len(small),dtype=np.uint8)
 elif k.startswith('IN_'): v=((small[:, 'ABCD'.index(k[-1])]>>(circuit.input_ids.index(i)%9))&1).astype(np.uint8)
 elif k=='AND':v=src[0]&src[1]
 elif k=='OR':v=src[0]|src[1]
 elif k=='NOT':v=1^src[0]
 elif k=='XOR':v=src[0]^src[1]
 elif k=='MUX_XOR':v=src[4]^((src[0]&src[1])|(src[2]&src[3]))
 else:raise ValueError(k)
 V[i]=v
slots=[(c,p,n) for c in range(4,11) for p,n in enumerate(columns[c]) if circuit.nodes[n].kind not in ('ONE','ZERO')]
count=sum(map(len,columns)); observations=[('input',j,circuit.input_ids[j]) for j in range(36)]
observations += [('slot',(c,p),n) for c,p,n in slots if c<=7]
archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']; front=[tuple(z['objectives']) for z in archive]
for path in (R/'generations').glob('*/candidate*.json'):
 try:
  a=json.loads(path.read_text()).get('objectives')
  if a and len(a)==3:front.append(tuple(a))
 except (ValueError,TypeError):pass
front.append((968.,-57.852783302448394,93))
def eligible(cost,ev,count):
 return ev < -57.6 and not any(a<=cost+1e-8 and b<=ev+1e-8 and c<=count and (a<cost-1e-8 or b<ev-1e-8 or c<count) for a,b,c in front)
def source(deleted,actions):
 insert='        # Explicit WIDE original-slot deletion and local precompression compensation.\n'
 if any(k=='slot' for c,k,j,neg in actions):insert+='        _original = [list(bucket) for bucket in cols]\n'
 for c in sorted(set(z[0] for z in deleted)):
  for _,p,n in sorted((z for z in deleted if z[0]==c),key=lambda z:-z[1]): insert+=f'        del cols[{c}][{p}]\n'
 for c,k,j,neg in actions:
  expr=('one' if k=='const' else f'(a + b + c + d)[{j}]' if k=='input' else f'_original[{j[0]}][{j[1]}]')
  if neg:expr=f'self._not({expr})'
  insert+=f'        cols[{c}].append({expr})\n'
 assert '        return cols\n\n    def _compress_columns' in parent
 return parent.replace('        return cols\n\n    def _compress_columns',insert+'        return cols\n\n    def _compress_columns',1)
def compensate(deleted):
 delta=sum((V[n].astype(np.int64)<<c for c,p,n in deleted),np.zeros(len(small),dtype=np.int64)); correction=np.zeros(len(small),dtype=np.int64)
 actions=[]; pred=evm(base-delta,r1)
 for step in range(min(8,max(1,math.ceil(len(deleted)/2)))):
  if time.monotonic()>=deadline-85:break
  best=(pred,None,None)
  for c in range(4,11):
   for k,j,n in observations+[('const',0,circuit._one)]:
    if k=='slot' and any((z[0],z[1])==j for z in deleted):continue
    for neg in (0,1) if k!='const' else (0,):
     v=(1-V[n] if neg else V[n]).astype(np.int64)<<c
     score=evm(base-delta+correction+v,r1)+0.001*(step+1)
     if score<best[0]-0.0001:best=(score,(c,k,j,neg),v)
  if best[1] is None:break
  pred=best[0]; actions.append(best[1]);correction+=best[2]
 return pred,actions,float(np.mean(delta)),float(np.var(delta))
manifest={'seed':seed,'budget_seconds':1800,'start':D['start'],'deadline':deadline,'parent':{'gate_cost':968.,'evm_db':-57.852783302448394,'partial_product_count':count},'original_slots':[(c,p,n) for c,p,n in slots],'population_size':len(front),'trials':[],'finalists':[]}
(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
rank=sorted(slots,key=lambda z:(float(np.mean(V[z[2]]))*(1<<z[0])**2,z[0],z[1]))
seeds=[(s,) for s in slots]
# Exhaust all individual columns before explicitly diverse groups and wide restarts.
for size in (2,4,6,8,12,16,20,24):
 seeds.extend([tuple(rank[:size]),tuple(sorted(slots,key=lambda z:(z[0],-z[1]))[:size]),tuple(rng.sample(slots,min(size,len(slots))))])
# Repeated-node deletion uses are explicitly represented as separate original slots.
for n in sorted(set(s[2] for s in slots)):
 repeated=tuple(s for s in slots if s[2]==n)
 if len(repeated)>1:seeds.append(repeated[:24])
seen=set(); shortlist=[]
for q in seeds:
 q=tuple(sorted(set(q)))
 if q not in seen: seen.add(q);shortlist.append(q)
shortlist=shortlist[:80]
print('original slots',count,'candidate slots',len(slots),'seeds',len(shortlist),'remaining',deadline-time.monotonic(),flush=True)
best=None
for number,deleted in enumerate(shortlist):
 if number>=80 or time.monotonic()>=deadline-85:break
 pred,actions,bias,variance=compensate(deleted)
 if pred>-56.8 and len(deleted)>2:continue
 trial=H/f'trial_{number:03d}';trial.mkdir(exist_ok=True); file=trial/'candidate.py';file.write_text(source(deleted,actions))
 record={'id':number,'deletions':[(c,p) for c,p,n in deleted],'observations_and_compensation':actions,'proxy_evm_db':pred,'proxy_bias':bias,'proxy_variance':variance,'directory':str(trial)}
 try:
  mod=E.load_module(file); obj=mod.build_circuit();obj.validate();cost=obj.gatecost().total; cnt=obj.partial_product_count
  record.update(gate_cost=cost,partial_product_count=cnt)
  if cost<968 or cnt<93:
   e1=evm(obj.simulate_many(ins1),r1);record['screen_evm_db']=e1
   if e1 < -57.40 and time.monotonic()<deadline-70:
    e2=evm(obj.simulate_many(ins2),r2);record['validation_evm_db']=e2
    if e2 < -57.52 and time.monotonic()<deadline-60:
     env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=S,PYTHONPATH=S)
     result=subprocess.run(['python',str(R/'eval.py'),str(file),'--stimulus-file',str(R/'stimulus.npy')],capture_output=True,text=True,timeout=min(65,max(1,deadline-time.monotonic()-5)),env=env)
     if result.returncode:raise RuntimeError(result.stderr)
     record['complete_eval']=json.loads(result.stdout)
     if eligible(cost,record['complete_eval']['evm_db'],cnt):
      manifest['finalists'].append(record);metric=cost+cnt*2+max(0,record['complete_eval']['evm_db']+58)*100
      if best is None or metric<best[0]:best=(metric,file,record)
 except Exception as ex:record['failure']=repr(ex)
 manifest['trials'].append(record);(trial/'metrics.json').write_text(json.dumps(record,indent=2)+'\n');(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('trial',number,'remaining',round(deadline-time.monotonic()),'size',len(deleted),'cost',record.get('gate_cost'),'screen',record.get('screen_evm_db'),'validation',record.get('validation_evm_db'),'full',record.get('complete_eval',{}).get('evm_db'),flush=True)
# Finalization is outside heuristic deadline; only complete-evaluated candidates may win.
chosen=best[1] if best else H/'parent.py'; target=R/'generations/13/candidate_g0013_0003.py'
assert target.resolve()==(R/'generations/13/candidate_g0013_0003.py').resolve()
shutil.copyfile(chosen,target);manifest['selected']=str(chosen);manifest['search_finished_monotonic']=time.monotonic()
for script,key,extra in [('gate_cost.py','verified_cost',[]),('eval.py','verified_evaluation',['--stimulus-file',str(R/'stimulus.npy')])]:
 proc=subprocess.run(['python',str(R/script),str(target),*extra],capture_output=True,text=True,timeout=125,env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=S,PYTHONPATH=S))
 if proc.returncode:raise RuntimeError(proc.stderr)
 manifest[key]=json.loads(proc.stdout)
text=target.read_text()
for forbidden in ('def _optimize_boolean_graph','self.nodes =','self.input_ids =','self.output_ids = other','Circuit()'):
 assert forbidden not in text,forbidden
assert manifest['verified_evaluation']['evm_db'] < -57.6
assert best is None or eligible(manifest['verified_cost']['gate_cost'],manifest['verified_evaluation']['evm_db'],manifest['verified_cost']['partial_product_count'])
(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(H/'partial_product.complete').write_text('complete\n')
print('DELIVERED',chosen,manifest['verified_cost'],manifest['verified_evaluation']['evm_db'],flush=True)
