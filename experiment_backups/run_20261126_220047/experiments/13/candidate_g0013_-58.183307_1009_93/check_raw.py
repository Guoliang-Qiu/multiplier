import importlib.util
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, '/home/guoliang/open_question_solver')
root=Path('/home/guoliang/multiplier')
files=[root/'generations/13/candidate_g0013_-58.183307_1010.6_93.py',root/'experiments/13/candidate_g0013_0009/clean_fused.py']
work=np.load(root/'stimulus.npy',allow_pickle=False)
circuits=[]
for i,path in enumerate(files):
 spec=importlib.util.spec_from_file_location(f'candidate_{i}',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 circuits.append(module.build_circuit())
diffs=0
for start in range(0,len(work),4096):
 chunk=work[start:start+4096].tolist()
 a,b=(c.simulate_many(chunk) for c in circuits)
 diffs+=sum(x!=y for x,y in zip(a,b))
print('RAW_OUTPUT_DIFFERENCES',diffs,'TOTAL',len(work),flush=True)
