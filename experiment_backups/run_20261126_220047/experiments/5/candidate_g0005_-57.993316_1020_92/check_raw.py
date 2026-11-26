"""Check bitwise equality over configured stimulus for selected local rewrites."""
import sys
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier')
sys.path.insert(0,str(root))
import eval as evaluator
p=root/'experiments/5/candidate_g0005_0009'
stim=evaluator.load_stimulus(root/'stimulus.npy',num_inputs=4)
paths=[root/'generations/5/candidate_g0005_-57.993316_996.8_92.py',p/'a_expand.py',p/'a_special0.py',p/'a_special0_cheap.py']
cs=[evaluator.load_module(path).build_circuit() for path in paths]
baseline=cs[0].simulate_many(stim.tolist())
for path,c in zip(paths[1:],cs[1:]):
    raw=c.simulate_many(stim.tolist())
    print(path.name,'bitwise_equal',raw==baseline,'count',len(raw),flush=True)
