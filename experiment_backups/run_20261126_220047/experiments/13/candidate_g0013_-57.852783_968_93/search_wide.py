"""Second synchronous WIDE screen; continues original deadline and 80-trial cap."""
import pathlib,json,time,sys,subprocess,os,random,shutil
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier'); H=R/'experiments/13/candidate_g0013_0003';S='/home/guoliang/open_question_solver'
sys.path[:0]=[S,str(R)]
import eval as E
m=json.loads((H/'manifest.json').read_text()); deadline=json.loads((H/'deadline.json').read_text())['deadline']
existing={tuple(tuple(z) for z in record['deletions']) for record in m['trials']}
allslots=[(c,p) for c,p,n in m['original_slots']]
# Greedy contiguous, sparse weighted, repeated-node and seeded diverse sets.
rank=sorted(m['original_slots'],key=lambda z:(z[0],z[1])); rng=random.Random(130003)
sets=[]
for size in (8,12,16,20,24):
 sets += [tuple((c,p) for c,p,n in rank[:size]),tuple((c,p) for c,p,n in rank[-size:]),tuple((c,p) for c,p,n in rng.sample(rank,size))]
# Force output-boundary-adjacent sparse columns as further WIDE patterns.
sets += [tuple((c,p) for c,p,n in rank if c in (4,6,8,10))[:24],tuple((c,p) for c,p,n in rank if c in (5,7,9))[:24]]
P=(H/'parent.py').read_text(); assert '        return cols\n\n    def _compress_columns' in P
X=np.load(R/'stimulus.npy',mmap_mode='r'); idx=np.random.default_rng(130003).permutation(len(X))[:16000]; samples=X[idx[:2048]]; larger=X[idx[:12000]]
def evm(c,data):
 a=np.asarray(data,dtype=np.int64); ref=(a[:,0]*a[:,1]+a[:,2]*a[:,3])/128
 raw=c.simulate_many([tuple(map(int,row)) for row in a]); err=np.floor(np.asarray(raw)/128+0.5)-ref
 return float(10*np.log10(np.dot(err,err)/np.dot(ref,ref)))
archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())['records'];front=[z['objectives'] for z in archive]
def eligible(cost,error,count):
 return error< -57.6 and not any(a<=cost+1e-8 and b<=error+1e-8 and c<=count and (a<cost-1e-8 or b<error-1e-8 or c<count) for a,b,c in front)
for pattern in sets:
 if time.monotonic()>=deadline-90 or len(m['trials'])>=80:break
 pattern=tuple(sorted(set(pattern)))
 if pattern in existing:continue
 existing.add(pattern)
 number=100+len(m['trials']); trial=H/f'trial_{number:03d}';trial.mkdir(exist_ok=True)
 text='        # WIDE original (column,position) partial-product deletions.\n'
 for c in sorted(set(z[0] for z in pattern)):
  for _,p in sorted((z for z in pattern if z[0]==c),reverse=True):text+=f'        del cols[{c}][{p}]\n'
 # Local unconditional compensation: weight 2^7 (Q4.7 boundary), one slot.
 text+='        cols[7].append(one)\n'
 file=trial/'candidate.py';file.write_text(P.replace('        return cols\n\n    def _compress_columns',text+'        return cols\n\n    def _compress_columns',1))
 record={'id':number,'deletions':pattern,'compensation':[(7,'ONE')],'directory':str(trial),'heuristic_seed':130003}
 try:
  obj=E.load_module(file).build_circuit();obj.validate();cost=obj.gatecost().total;count=obj.partial_product_count
  record.update(gate_cost=cost,partial_product_count=count)
  if cost<968 or count<93:
   screen=evm(obj,samples);record['screen_evm_db']=screen
   if screen< -57.42 and time.monotonic()<deadline-75:
    validation=evm(obj,larger);record['validation_evm_db']=validation
    if validation< -57.55 and time.monotonic()<deadline-60:
     proc=subprocess.run(['python',str(R/'eval.py'),str(file),'--stimulus-file',str(R/'stimulus.npy')],capture_output=True,text=True,timeout=min(70,deadline-time.monotonic()-5),env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=S,PYTHONPATH=S))
     if proc.returncode:raise RuntimeError(proc.stderr)
     record['complete_eval']=json.loads(proc.stdout)
     if eligible(cost,record['complete_eval']['evm_db'],count):m['finalists'].append(record)
 except Exception as ex:record['failure']=repr(ex)
 m['trials'].append(record);(trial/'metrics.json').write_text(json.dumps(record,indent=2)+'\n');(H/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print('wide',number,'deleted',len(pattern),'remaining',round(deadline-time.monotonic()),'cost',record.get('gate_cost'),'screen',record.get('screen_evm_db'),flush=True)
# Restore the verified parent unless the new complete finalist is actually better.
if m['finalists']:
 new=min(m['finalists'],key=lambda rec:(rec['gate_cost']+2*rec['partial_product_count']+100*max(0,rec['complete_eval']['evm_db']+58)))
 chosen=pathlib.Path(new['directory'])/'candidate.py'
else:chosen=H/'parent.py'
target=R/'generations/13/candidate_g0013_0003.py';assert target.resolve()==(R/'generations/13/candidate_g0013_0003.py').resolve()
shutil.copyfile(chosen,target);m['selected']=str(chosen);m['search_finished_monotonic']=time.monotonic()
for script,key,extra in [('gate_cost.py','verified_cost',[]),('eval.py','verified_evaluation',['--stimulus-file',str(R/'stimulus.npy')])]:
 proc=subprocess.run(['python',str(R/script),str(target),*extra],capture_output=True,text=True,timeout=120,env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=S,PYTHONPATH=S))
 if proc.returncode:raise RuntimeError(proc.stderr)
 m[key]=json.loads(proc.stdout)
src=target.read_text()
for forbidden in ('def _optimize_boolean_graph','self.nodes =','self.input_ids =','self.output_ids = other','Circuit()'):assert forbidden not in src
assert m['verified_evaluation']['evm_db']< -57.6
(H/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');(H/'partial_product.complete').write_text('complete\n')
print('FINAL',m['selected'],m['verified_cost'],m['verified_evaluation']['evm_db'],flush=True)
