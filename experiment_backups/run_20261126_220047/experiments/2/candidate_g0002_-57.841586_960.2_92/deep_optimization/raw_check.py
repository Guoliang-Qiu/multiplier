"""Check raw bitwise stimulus equality for the exact local transfer."""
import importlib.util
import json
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier')
def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    circuit=mod.build_circuit()
    circuit.validate()
    return circuit
old=load(root/'experiments/2/candidate_g0002_0000/parent.py','old')
new=load(root/'experiments/2/candidate_g0002_0000/deep_optimization/factor_or.py','new')
stim=np.load(root/'stimulus.npy',allow_pickle=False)
mismatches=0
for start in range(0,len(stim),8192):
    inputs=[tuple(map(int,row)) for row in stim[start:start+8192]]
    x=old.simulate_many(inputs)
    y=new.simulate_many(inputs)
    mismatches+=sum(a!=b for a,b in zip(x,y))
print(json.dumps({'total_cases':len(stim),'raw_19_bit_mismatches':mismatches,
 'old_cost':old.gatecost().total,'new_cost':new.gatecost().total,
 'old_slots':old.partial_product_count,'new_slots':new.partial_product_count}))
