"""Check raw-output bitwise equality for exact local G carry factoring."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
sys.path.insert(0,'/home/guoliang/multiplier')
from eval import load_module
root=Path('/home/guoliang/multiplier')
x=load_module(root/'experiments/4/candidate_g0004_0010/fused_cd_ab.py').build_circuit()
y=load_module(root/'generations/4/candidate_g0004_0010.py').build_circuit()
samples=np.load(root/'stimulus.npy',allow_pickle=False)
for start in range(0,len(samples),8192):
 batch=[tuple(map(int,row)) for row in samples[start:start+8192]]
 xa=x.simulate_many(batch)
 ya=y.simulate_many(batch)
 if xa!=ya:
  raise AssertionError(f'raw mismatch at index {start+next(i for i,(a,b) in enumerate(zip(xa,ya)) if a!=b)}')
print(f'Raw outputs identical on all {len(samples)} configured stimulus rows; sample-based, not formal proof.')
