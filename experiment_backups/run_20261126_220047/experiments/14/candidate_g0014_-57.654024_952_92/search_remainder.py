"""Ten remaining trials, correcting the initial strided-subset bias.

Counts continue the persisted original manifest; no deadline reset.
"""
import importlib.util,json,time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); WORK=ROOT/'experiments/14/candidate_g0014_0008'
clock=json.loads((WORK/'search_clock.json').read_text());deadline=clock['deadline_monotonic'];rng=np.random.default_rng(clock['seed'])
manifest=json.loads((WORK/'manifest.json').read_text());assert len(manifest['trials'])==70
spec=importlib.util.spec_from_file_location('parent_frozen',WORK/'parent.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
all_inputs=np.load(ROOT/'stimulus.npy',mmap_mode='r'); selection=rng.permutation(len(all_inputs));screen=np.asarray(all_inputs[selection[:6000]]);validation=np.asarray(all_inputs[selection[:26000]])

def metric(circ,samples):
 raw=np.asarray(circ.simulate_many(samples.tolist()));ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
 return float(20*np.log10(np.linalg.norm(ref-np.floor(raw/128+.5))/np.linalg.norm(ref)))
base=mod.build_circuit();baseline=metric(base,screen);print('unbiased parent',baseline,flush=True)
# Stop assuming raw arithmetic subtraction predicts the actual approximate compressor.
# Each candidate instead uses complete packed circuit simulation of the same
# fixed external stimulus. Bias/cost proxy orders the compensation alternatives.
sets=[((4,1),(4,4)),((4,1),(4,3)),((4,0),(4,1)),((4,1),(4,2)),((4,1),(5,0)),((4,1),(5,2)),((4,1),(5,4)),((4,1),(6,2)),((4,1),(7,3)),((4,1),(4,4),(5,0))]
compensations=[((4,'one'),(5,'one')),((4,'one'),(4,'one')),((4,'one'),(4,'one')),((4,'one'),(4,'one')),((4,'one'),(5,'one')),((4,'one'),(5,'one')),((4,'one'),(5,'one')),((4,'one'),(6,'one')),((4,'one'),(7,'one')),((4,'one'),(5,'one'))]
for dels,comp in zip(sets,compensations):
 if len(manifest['trials'])>=80 or time.monotonic()+55>=deadline:break
 class Trial(mod.Candidate):
  def _product_columns(self,a,b,c,d,zero,one):
   cols=self._product_columns_before_compensation(a,b,c,d,zero,one)
   for col,pos in sorted(dels,reverse=True):del cols[col][pos]
   for col,kind in comp:cols[col].append(one)
   return cols
 rec={'trial':len(manifest['trials']),'deletions':dels,'compensation':comp,'selection_seed':clock['seed'],'screen_cases':len(screen),'validation_cases':len(validation),'start':time.monotonic()}
 try:
  c=Trial()._build_circuit();rec.update(gate_cost=c.gatecost().total,partial_product_count=c.partial_product_count,screen_evm_db=metric(c,screen))
  if rec['screen_evm_db'] < min(-57.35,baseline+0.12) and time.monotonic()+48<deadline:
   rec['validation_evm_db']=metric(c,validation)
   if rec['validation_evm_db'] < -57.60:
    (WORK/'shortlist.json').write_text(json.dumps(rec,indent=2))
  print(rec,flush=True)
 except Exception as e:rec['error']=repr(e);print(rec,flush=True)
 manifest['trials'].append(rec);(WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['search_finished_monotonic']=time.monotonic();(WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))
