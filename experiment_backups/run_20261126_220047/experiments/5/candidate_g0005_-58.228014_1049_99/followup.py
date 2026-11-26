"""Follow-up actual-circuit deletion screen using only configured workload."""
import importlib.util,json,os,sys,time
from pathlib import Path
import numpy as np
start=time.monotonic(); deadline=start+30*60
here=Path(__file__).resolve().parent; root=here.parents[2]
sys.path.insert(0,os.environ.get('OPEN_QUESTION_SOLVER_ROOT','/home/guoliang/open_question_solver'))
parent=here/'parent.py';src=parent.read_text();needle='        del columns[4][4]\n        return columns'
assert needle in src
spec=importlib.util.spec_from_file_location('frozen',parent);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
c=m.Candidate();a,b,cc,d,z,o=c.setup();cols=c._product_columns(a,b,cc,d,z,o)
samples=np.load(root/'stimulus.npy',mmap_mode='r');small=samples[::256][:4096];large=samples[::32][:32768]
def evm(raw,rows):
 x=np.asarray(rows,dtype=np.int64);ref=(x[:,0]*x[:,1]+x[:,2]*x[:,3])/128
 e=np.floor(np.asarray(raw)/128+.5)-ref
 return float(10*np.log10(np.mean(e*e)/np.mean(ref*ref)))
slots=[(col,pos) for col in range(4,11) for pos in range(len(cols[col])) if cols[col][pos] not in (z,o)]
patterns=[(x,) for x in slots]
patterns.extend(((4,p),(5,q)) for p in range(min(5,len(cols[4]))) for q in range(min(3,len(cols[5]))))
patterns=patterns[:32]
with (here/'followup_manifest.jsonl').open('w') as f:
 f.write(json.dumps({'event':'start','seed':501002,'start_monotonic':start,'deadline':deadline,'prior_trials':48,'parent_slots':sum(map(len,cols))})+'\n');f.flush()
 for k,deletion in enumerate(patterns):
  if time.monotonic()>=deadline-80:break
  lines=['        # Original precompression slots removed in descending order.']
  for col,pos in sorted(deletion,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
  lines.append('        return columns')
  folder=here/'trials'/f'{k+48:03d}';folder.mkdir(parents=True,exist_ok=True)
  path=folder/'candidate.py';path.write_text(src.replace(needle,'\n'.join(lines)))
  record={'trial':k+48,'deletion':deletion,'compensation':[],'source':str(path)}
  try:
   spec=importlib.util.spec_from_file_location(f'followup_{k}',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
   circuit=mod.build_circuit();circuit.validate()
   record['gate_cost']=circuit.gatecost().total;record['partial_product_count']=circuit.partial_product_count
   record['screen_evm']=evm(circuit.simulate_many(small.tolist()),small)
   if record['screen_evm']<-57.45 and time.monotonic()<deadline-100:record['validation_evm']=evm(circuit.simulate_many(large.tolist()),large)
  except Exception as exc:record['failure']=str(exc)
  f.write(json.dumps(record)+'\n');f.flush()
  print(k+48,deletion,record.get('gate_cost'),record.get('screen_evm'),record.get('validation_evm'),record.get('failure'),flush=True)
 f.write(json.dumps({'event':'stop','elapsed':time.monotonic()-start})+'\n')
