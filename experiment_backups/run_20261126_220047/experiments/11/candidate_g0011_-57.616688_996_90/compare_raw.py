import importlib.util
import numpy as np
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
def load(p):
 spec=importlib.util.spec_from_file_location(p.stem,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.build_circuit()
x=load(r/'fusion_step0.py');y=load(r/'primitive_direct.py')
samples=np.load('/home/guoliang/multiplier/stimulus.npy',mmap_mode='r')
for start in range(0,len(samples),4096):
 b=samples[start:start+4096].tolist()
 xx=x.simulate_many(b);yy=y.simulate_many(b)
 if xx!=yy:
  j=next(i for i,(a,c) in enumerate(zip(xx,yy)) if a!=c)
  print('MISMATCH',start+j,b[j],xx[j],yy[j]);raise SystemExit(1)
print('SAMPLE_RAW_EQUAL',len(samples),'cases; no formal proof')
