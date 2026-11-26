"""Sample-based full raw 19-bit equivalence on mandatory external stimulus."""
import sys, importlib.util, numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
base='/home/guoliang/multiplier/experiments/1/candidate_g0001_0003/'
def build(rel, label):
 spec=importlib.util.spec_from_file_location(label,base+rel)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.build_circuit()
parent=build('parent.py','frozen_parent')
trial=build('deep_optimization/exact_carry_only/candidate.py','carry_only_trial')
inputs=np.load('/home/guoliang/multiplier/stimulus.npy',allow_pickle=False)
fail=0
for offset in range(0,len(inputs),8192):
 chunk=inputs[offset:offset+8192].tolist()
 a=parent.simulate_many(chunk);b=trial.simulate_many(chunk)
 fail+=sum(x!=y for x,y in zip(a,b))
print({'cases':len(inputs),'raw_output_mismatches':fail, 'parent_cost':parent.gatecost().total,'trial_cost':trial.gatecost().total,'parent_slots':parent.partial_product_count,'trial_slots':trial.partial_product_count},flush=True)
assert fail==0
