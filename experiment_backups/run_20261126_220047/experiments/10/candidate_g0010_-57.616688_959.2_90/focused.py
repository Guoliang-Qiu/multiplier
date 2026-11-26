"""Focused continuation of the original clock and shared 80-trial allowance."""
import importlib.util,json,pathlib,sys,time,subprocess
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier');H=R/'experiments/10/candidate_g0010_0007';sys.path[:0]=[str(R),'/home/guoliang/open_question_solver']
M=json.loads((H/'search_manifest.json').read_text());deadline=M['deadline'];src=(H/'parent.py').read_text();anchor='        return columns\n\ndef build_circuit():'
assert src.count(anchor)==1
stim=np.load(R/'stimulus.npy',allow_pickle=False);small=stim[np.linspace(0,len(stim)-1,4096,dtype=int)];large=stim[np.linspace(0,len(stim)-1,32768,dtype=int)]
def evm(c,data):
 raw=np.asarray(c.simulate_many(data.tolist()));reference=(data[:,0]*data[:,1]+data[:,2]*data[:,3]).astype(float)/128
 return float(20*np.log10(np.linalg.norm(reference-np.floor(raw/128+.5))/np.linalg.norm(reference)))
def load(p,name):
 spec=importlib.util.spec_from_file_location(name,p);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
population=[r['objectives'] for r in json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']]
def dominates(x,y):return all(a<=b for a,b in zip(x,y)) and any(a<b for a,b in zip(x,y))
sets=[[(10,9)],[(9,4)],[(9,9)],[(10,8)],[(10,4)],[(9,4),(9,9)],[(10,9),(9,9)],[(10,9),(9,4)],[(10,9),(10,4)],[(10,9),(9,4),(9,9)]]
for removed in sets:
 if time.monotonic()>=deadline or len(M['trials'])>=80:break
 ix=len(M['trials']);td=H/f'trial_{ix:03d}';td.mkdir(exist_ok=True);path=td/'candidate.py';by={}
 for c,p in removed:by.setdefault(c,[]).append(p)
 logic='        # Frozen original partial-product slots, descending per column.\n'
 for c,positions in sorted(by.items()):
  for p in sorted(positions,reverse=True):logic+=f'        del columns[{c}][{p}]\n'
 path.write_text(src.replace(anchor,logic+anchor));record={'trial':ix,'removed':removed,'compensation':[],'observations':[],'source':str(path),'seed':1007}
 try:
  c=load(path,f'focused_{ix}').build_circuit();c.validate();record['gate_cost']=c.gatecost().total;record['partial_product_count']=c.partial_product_count
  record['screen_evm']=evm(c,small)
  if record['screen_evm'] < -57.55 and deadline-time.monotonic()>105:
   record['validation_evm']=evm(c,large)
   if record['validation_evm'] < -57.55 and deadline-time.monotonic()>80:
    cost=subprocess.run([sys.executable,str(R/'gate_cost.py'),str(path)],capture_output=True,text=True,timeout=15)
    if cost.returncode:raise RuntimeError(cost.stderr)
    record['complete_gate_cost']=json.loads(cost.stdout)
    result=subprocess.run([sys.executable,str(R/'eval.py'),str(path),'--stimulus-file',str(R/'stimulus.npy')],capture_output=True,text=True,timeout=min(100,deadline-time.monotonic()-5))
    if result.returncode:raise RuntimeError(result.stderr)
    record['complete_metrics']=json.loads(result.stdout);obj=[record['gate_cost'],record['complete_metrics']['evm_db'],record['partial_product_count']];record['objectives']=obj
    record['eligible']=obj[1]<-57.6 and not any(dominates(x,obj) or x==obj for x in population)
    if record['eligible'] and (not M.get('best') or obj[0]<M['best']['objectives'][0]):M['best']=record
  print('FOCUSED',ix,removed,record['gate_cost'],record.get('objectives',record.get('validation_evm',record['screen_evm'])),'time',deadline-time.monotonic(),flush=True)
 except Exception as ex:record['failure']=repr(ex);print('FAILED',ix,ex,flush=True)
 M['trials'].append(record);(H/'search_manifest.json').write_text(json.dumps(M,indent=2))
print('DONE',len(M['trials']),'best',M.get('best'),flush=True)
