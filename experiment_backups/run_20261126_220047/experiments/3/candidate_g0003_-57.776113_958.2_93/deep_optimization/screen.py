"""Screen output-cone alternatives on deterministic external-stimulus subset."""
import json, sys
from pathlib import Path
sys.path[:0]=['/home/guoliang/multiplier','/home/guoliang/open_question_solver']
import numpy as np
import eval as evaluator
root=Path('/home/guoliang/multiplier')
target=root/'experiments/3/candidate_g0003_0002/deep_optimization'
samples=np.load(root/'stimulus.npy',mmap_mode='r')
subset=np.asarray(samples[np.linspace(0,len(samples)-1,8192,dtype=np.int64)])
truth=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3])/128
records=[]
parent=evaluator.load_module(root/'experiments/3/candidate_g0003_0002/parent.py').build_circuit()
parent_raw=np.asarray(parent.simulate_many(subset.tolist()),dtype=np.int64)
for name,path in [('parent',None),('handoff',root/'generations/3/candidate_g0003_0002.py')]+[(p.stem,p) for p in sorted(target.glob('*trial.py'))]+[(p.stem,p) for p in sorted(target.glob('round_*.py'))]+[(p.stem,p) for p in sorted(target.glob('bit7_*.py'))]:
    circuit=parent if path is None else evaluator.load_module(path).build_circuit()
    raw=np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.int64)
    err=truth-np.floor(raw/128+0.5)
    records.append(dict(name=name,cost=circuit.gatecost().total,slots=circuit.partial_product_count,screen_evm_db=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(truth))),screen_rmse=float(np.sqrt(np.mean(err*err))),raw_equal_parent=bool(np.array_equal(raw,parent_raw))))
(target/'screen.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
