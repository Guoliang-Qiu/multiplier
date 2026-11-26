"""Compare eligible local motifs on deterministic configured-stimulus subset."""
import importlib.util
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier')
p=root/'experiments/3/candidate_g0003_0003/deep_optimization'
samples=np.load(root/'stimulus.npy',mmap_mode='r')[::256]
inputs=samples.tolist()
def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_circuit()
base=load(root/'experiments/3/candidate_g0003_0003/parent.py')
ref=np.array(base.simulate_many(inputs),dtype=np.int64)
for name in ('guard','output_carry','guard_output_carry','half_adder_6','guard_half_adder_6','order_6','order_10','order_16'):
    circuit=load(p/f'{name}.py')
    actual=np.array(circuit.simulate_many(inputs),dtype=np.int64)
    print(name,'mismatches',np.count_nonzero(actual!=ref),'cost',circuit.gatecost().total,'slots',circuit.partial_product_count,flush=True)
