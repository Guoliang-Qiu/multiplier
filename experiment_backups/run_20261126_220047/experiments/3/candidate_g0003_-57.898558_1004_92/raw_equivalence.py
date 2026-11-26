"""Compare raw outputs on the required stimulus, not just EVM."""
import importlib.util
import numpy as np
from pathlib import Path
root=Path('/home/guoliang/multiplier')
paths=(root/'generations/3/candidate_g0003_-57.898558_992.8_92.py',root/'experiments/3/candidate_g0003_0008/optimized_clean.py')
def build(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    circuit=module.build_circuit();circuit.validate()
    return circuit
old,new=map(build,paths)
rows=np.load(root/'stimulus.npy',mmap_mode='r')
mismatch=0
for k in range(0,len(rows),4096):
    chunk=rows[k:k+4096].tolist()
    mismatch+=sum(a!=b for a,b in zip(old.simulate_many(chunk),new.simulate_many(chunk)))
print('rows',len(rows),'raw_mismatch',mismatch,'old_cost',old.gatecost().total,'new_cost',new.gatecost().total,'old_slots',old.partial_product_count,'new_slots',new.partial_product_count)
