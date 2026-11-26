"""Compare full configured stimulus raw bus and reachable gate cones."""
import importlib.util,sys,numpy as np,json
from pathlib import Path
sys.path.insert(0,'/home/guoliang/open_question_solver')
root=Path('/home/guoliang/multiplier')
here=root/'experiments/1/candidate_g0001_0000/deep_optimization'
def build(name):
 p=here/(name+'.py');s=importlib.util.spec_from_file_location('verify_'+name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 c=m.build_circuit();c.validate();return c
circuits=[build('baseline'),build('factor')]
def reach(c):
 seen=set(c.output_ids);todo=list(seen)
 while todo:
  for n in c.nodes[todo.pop()].inputs:
   if n not in seen:seen.add(n);todo.append(n)
 return seen
for name,c in zip(('baseline','factor'),circuits):
 used=reach(c);counts={kind:sum(c.nodes[n].kind==kind for n in used) for kind in ('AND','OR','NOT','XOR','MUX_XOR')}
 print(name,'reachable',len(used),'gate_cost',c.gatecost().total,'partial_product_count',c.partial_product_count,'kinds',counts,flush=True)
a=np.load(root/'stimulus.npy',mmap_mode='r'); differences=0;first=None
for start in range(0,len(a),8192):
 data=a[start:start+8192];results=[]
 for c in circuits:
  values=[None]*len(c.nodes)
  for bus in range(4):
   for bit,nid in enumerate(c.input_ids[bus*9:(bus+1)*9]):values[nid]=((data[:,bus]>>bit)&1).astype(np.uint8)
  zero=np.zeros(len(data),dtype=np.uint8);one=np.ones(len(data),dtype=np.uint8)
  for i,node in enumerate(c.nodes):
   if values[i] is not None:continue
   kind=node.kind;t=node.inputs
   if kind=='ZERO':v=zero
   elif kind=='ONE':v=one
   elif kind=='NOT':v=1-values[t[0]]
   elif kind=='AND':v=values[t[0]]&values[t[1]]
   elif kind=='OR':v=values[t[0]]|values[t[1]]
   elif kind=='XOR':v=values[t[0]]^values[t[1]]
   elif kind=='MUX_XOR':v=values[t[4]]^((values[t[0]]&values[t[1]])|(values[t[2]]&values[t[3]]))
   else:raise ValueError(kind)
   values[i]=v
  raw=np.zeros(len(data),dtype=np.int64)
  for bit,nid in enumerate(c.output_ids):raw+=values[nid].astype(np.int64)<<bit
  raw-=((raw>>18)&1)<<19
  results.append(raw)
 bad=np.flatnonzero(results[0]!=results[1]);differences+=len(bad)
 if len(bad) and first is None:first=(start+int(bad[0]),int(results[0][bad[0]]),int(results[1][bad[0]]))
print('full_stimulus_raw_output_comparison',json.dumps({'cases':len(a),'differences':differences,'first':first}),flush=True)
assert differences==0
