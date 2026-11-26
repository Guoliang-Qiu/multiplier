"""Screen locally emitted variants for gate cost and exact agreement."""
import importlib.util
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
SAMPLES = np.load(OUT.parents[3]/'stimulus.npy', mmap_mode='r')[::211][:5000].tolist()
def load(path):
    spec=importlib.util.spec_from_file_location('candidate_scan',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()
base=load(OUT.parents[3]/'generations/3/candidate_g0003_-57.898558_992.8_92.py')
expected=base.simulate_many(SAMPLES)
records=[]
for path in sorted(OUT.glob('*_*_*.py')):
    if path.name in ('generate.py','scan.py'): continue
    try:
        c=load(path)
        c.validate()
        assert all(n.kind in ('IN_A','IN_B','IN_C','IN_D','ZERO','ONE','AND','OR','XOR','NOT') for n in c.nodes), set(n.kind for n in c.nodes)
        equal=c.simulate_many(SAMPLES)==expected
        record={'name':path.name,'gate_cost':c.gatecost().total,'partial_product_count':c.partial_product_count,'exact_5k':equal,'counts':c.gatecost().counts}
    except Exception as exc:
        record={'name':path.name,'exception':repr(exc)}
    records.append(record)
    print(json.dumps(record),flush=True)
(OUT/'scan_results.json').write_text(json.dumps(records,indent=2))
