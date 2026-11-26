import importlib.util,sys,numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
from pathlib import Path
r=Path('/home/guoliang/multiplier')
def load(path):
 s=importlib.util.spec_from_file_location('candidate_'+path.stem,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.build_circuit()
x=load(r/'generations/9/candidate_g0009_-57.652772_965.2_91.py')
y=load(r/'experiments/9/candidate_g0009_0009/trial_expansion_native.py')
samples=np.load(r/'stimulus.npy',mmap_mode='r')
for offset in [0,500000,1000000]:
 s=samples[offset:offset+64].tolist(); p=x.simulate_many(s); q=y.simulate_many(s)
 print(offset,[(s[i],p[i],q[i],p[i]-q[i]) for i in range(len(s)) if p[i]!=q[i]][:10])
