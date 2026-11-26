"""Find low-cost semantic observation substitutes before last three full trials."""
import importlib.util,json,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
spec=importlib.util.spec_from_file_location('frozen',HERE/'parent.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Probe(mod.Candidate):
 def _compress_columns(self):
  self.columns=[c.copy() for c in self._columns];super()._compress_columns()
p=Probe()._build_circuit();data=np.asarray(np.load(ROOT/'stimulus.npy',mmap_mode='r')[::128],dtype=np.int64)
values=[None]*len(p.nodes)
for i,node in enumerate(p.nodes):
 k=node.kind
 if k=='ZERO':v=np.zeros(len(data),dtype=np.uint8)
 elif k=='ONE':v=np.ones(len(data),dtype=np.uint8)
 elif k.startswith('IN_'):v=((data[:,'ABCD'.index(k[-1])]>>(p.input_ids.index(i)%9))&1).astype(np.uint8)
 elif k=='NOT':v=1-values[node.inputs[0]]
 elif k=='AND':v=values[node.inputs[0]]&values[node.inputs[1]]
 elif k=='OR':v=values[node.inputs[0]]|values[node.inputs[1]]
 elif k=='XOR':v=values[node.inputs[0]]^values[node.inputs[1]]
 elif k=='MUX_XOR':
  a,b,c,d,e=(values[j] for j in node.inputs);v=e^((a&b)|(c&d))
 else:raise ValueError(k)
 values[i]=v
nodes=set(p.input_ids)|set(n for c in p.columns for n in c)
# Need retained cone node candidate must not depend on deleted node unless already retained.
results=[]
for col in range(4,11):
 for pos,target in enumerate(p.columns[col]):
  if target in (p._zero,p._one):continue
  alternatives=[n for n in nodes if n!=target and n not in p.columns[col] and n not in (p._zero,p._one)]
  matches=sorted((float(np.mean(values[n]!=values[target])),n) for n in alternatives)[:5]
  results.extend((mismatch,col,pos,target,n) for mismatch,n in matches)
results.sort()
print('best substitutions',results[:45]);(HERE/'substitution_rank.json').write_text(json.dumps(results[:200],indent=2)+'\n')
