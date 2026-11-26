"""Sample-based 19-bit raw equality on the configured external stimulus."""
import importlib.util
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier');D=R/'experiments/4/candidate_g0004_0006/deep_optimization'
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module.build_circuit()
samples=np.load(R/'stimulus.npy',allow_pickle=False)
parent=load(R/'experiments/4/candidate_g0004_0006/parent.py','raw_parent')
trial=load(D/'carry_sop.py','raw_trial')
n=0;mismatch=0
for off in range(0,len(samples),4096):
 block=samples[off:off+4096].tolist()
 p=parent.simulate_many(block); t=trial.simulate_many(block)
 mismatch+=sum(a!=b for a,b in zip(p,t));n+=len(block)
print(f'cases={n} raw_19bit_mismatches={mismatch} (sample-based, not formal)',flush=True)
