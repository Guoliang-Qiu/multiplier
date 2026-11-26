"""Local exact-trial graph, stage, and output equivalence checks."""
import importlib.util
from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0002')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Candidate()._build_circuit()
p=load(root/'parent.py','parent_original')
for filename in ('trial_exact_shared_carry.py','trial_dead_low_sum.py'):
    c=load(root/'deep_optimization'/filename,filename.removesuffix('.py'))
    print(filename, 'nodes_identical',p.nodes==c.nodes,'input_ids_identical',p.input_ids==c.input_ids,'output_ids_identical',p.output_ids==c.output_ids,'weighted_cost',c.gatecost().total,'slots',c.partial_product_count)
    assert p.nodes==c.nodes and p.input_ids==c.input_ids and p.output_ids==c.output_ids
