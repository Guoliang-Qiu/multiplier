"""Inspect the frozen parent's construction-time low-column arithmetic boundary."""
import importlib.util
from pathlib import Path
P=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0000/parent.py')
spec=importlib.util.spec_from_file_location('frozen_parent',P); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
class Probe(mod.Candidate):
    def _compress_columns(self):
        self.before=[list(x) for x in self._columns]
        self.ops=[]
        super()._compress_columns()
        self.after=[list(x) for x in self._columns]
c=Probe()._build_circuit(); reachable=set(c.output_ids)
for i in reversed(range(len(c.nodes))):
    if i in reachable: reachable.update(c.nodes[i].inputs)
consumers={i:[] for i in range(len(c.nodes))}
for i,n in enumerate(c.nodes):
    for inp in n.inputs:
        if i in reachable: consumers[inp].append(i)
print('columns',[(i,len(c.before[i]),len(c.after[i])) for i in range(10)])
print('low compressed bucket kinds',[[c.nodes[n].kind for n in col] for col in c.after[:9]])
print('outputs',[(i,c.nodes[n].kind,n in reachable) for i,n in enumerate(c.output_ids[:10])])
print('boundary fanouts',[(i,c.nodes[j].kind,len(consumers[j]),[c.nodes[k].kind for k in consumers[j]]) for i in range(4,9) for j in c.after[i]])
print('cost',c.gatecost().total,'slots',c.partial_product_count)
