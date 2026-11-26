"""Targeted exact-circuit screen of original low slots and constant bias removal.
Continuation uses unchanged persisted deadline and prior trial count.
"""
from pathlib import Path
import json,time,sys,os,subprocess,importlib.util
import numpy as np
HERE=Path('/home/guoliang/multiplier/experiments/15/candidate_g0015_0004')
ROOT=HERE.parents[2]
ns={'__name__':'search_library'}
exec((HERE/'search.py').read_text().split('# Seeded greedy, beam, backward removal')[0],ns)
g=ns
manifest=HERE/'manifest.json'; log=json.loads(manifest.read_text())
clock=json.loads((HERE/'search_clock.json').read_text());deadline=clock['deadline']
small=g['small'];large=g['large'];ref=g['ref'];parent=g['PARENT'];slots=g['slots'];o=g['o'];cols=g['cols']
def remain():return deadline-time.monotonic()
def load(path):return g['load'](path)
def generate(delete,action=None):return g['source'](delete,action or [])
archive=log['archive_objectives']
def eligible(x):return x[1]<-57.6 and not any(all(y<=z+1e-8 for z,y in zip(x,r)) for r in archive)
# Prioritize upper-half low-weight rows, constants, and two-column bias cancellation.
options=[]
for col in (4,5,6,7,8,9,10):
 for pos,node in enumerate(cols[col]):
  if col==4 and pos==3:continue
  options.append(((col,pos),))
options=sorted(options,key=lambda x:(x[0][0],x[0][1]))
# Original constant ONE at (4,4), (10,10) are direct tunable bias.
options=[((4,4),),((10,10),),((4,3),),((5,0),),((5,1),),((5,2),),((5,3),),((5,4),),((5,5),),((5,6),),((4,0),),((4,1),),((4,2),),((4,4),(5,0)),((4,4),(5,1)),((4,4),(5,2)),((4,4),(5,3)),((4,4),(5,4)),((4,4),(5,5)),((4,4),(5,6)),((4,4),(10,10)),((4,0),(4,4)),((4,2),(4,4)),((5,0),(5,1)),((5,2),(5,3))]
# First evaluate tiny low group then let the cost/EVM criterion choose full verification.
for deletions in options:
 if len(log['trials'])>=80 or remain()<110:break
 tid=len(log['trials']); td=HERE/'trials'/f'{tid:03d}';td.mkdir(parents=True,exist_ok=True);path=td/'candidate.py'
 path.write_text(generate(deletions))
 row={'id':tid,'deletions':[list(x) for x in deletions],'observations':[],'path':str(path),'continuation':True}
 try:
  c=load(path).build_circuit();c.validate();row['gate_cost']=c.gatecost().total;row['partial_product_count']=c.partial_product_count
  raw=np.array(c.simulate_many(small.tolist()),dtype=np.int64);err=ref/128-np.floor(raw/128+.5)
  row['screen_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref/128)))
  if row['screen_evm_db']<-57.4 and remain()>100:
   raw=np.array(c.simulate_many(large.tolist()),dtype=np.int64)
   truth=(large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64)/128
   err=truth-np.floor(raw/128+.5)
   row['validation_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(truth)))
   if row['validation_evm_db']<-57.5 and remain()>95:
    env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
    gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,env=env,check=True,timeout=20)
    ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,env=env,check=True,timeout=65)
    metrics={**json.loads(gc.stdout),**json.loads(ev.stdout)};row['full_metrics']=metrics
    obj=[metrics['gate_cost'],metrics['evm_db'],metrics['partial_product_count']]
    row['eligible']=eligible(obj)
    if row['eligible']:
     best=log.get('best');
     if best is None or obj[2]<best['partial_product_count'] or (obj[0]<best['gate_cost'] and obj[1]<=best['evm_db']):log['best']={**metrics,'path':str(path),'deletions':row['deletions'],'observations':[],'id':tid}
 except Exception as e:row['error']=repr(e)
 log['trials'].append(row);manifest.write_text(json.dumps(log,indent=2)+'\n')
 print('trial',tid,deletions,row.get('gate_cost'),row.get('screen_evm_db'),row.get('validation_evm_db'),row.get('full_metrics',{}).get('evm_db'),'remaining',round(remain()),flush=True)
log['continuation_stopped_at']=time.monotonic();manifest.write_text(json.dumps(log,indent=2)+'\n')
print('BEST',log.get('best'),'trial count',len(log['trials']),flush=True)
