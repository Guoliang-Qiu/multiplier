"""Compare raw Q4.14 outputs on the external configured stimulus."""
import importlib.util
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier')
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.build_circuit()
a=load(root/'experiments/4/candidate_g0004_0009/trial_b_only_col4.py','fused')
b=load(root/'experiments/4/candidate_g0004_0009/trial_structural.py','structural')
inputs=np.load(root/'stimulus.npy')
print('stimulus shape',inputs.shape,flush=True)
for start in range(0,len(inputs),4096):
 batch=inputs[start:start+4096].tolist()
 out_a=a.simulate_many(batch);out_b=b.simulate_many(batch)
 for index,(x,y) in enumerate(zip(out_a,out_b)):
  if x!=y:
   raise AssertionError(f'raw mismatch at {start+index}: {x} != {y}')
print('Raw-output equivalence on configured stimulus:',len(inputs),'cases',flush=True)
