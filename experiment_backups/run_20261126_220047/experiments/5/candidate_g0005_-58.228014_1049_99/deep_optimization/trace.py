"""Offline semantic trace: inspect stage interface, never rewrite circuit."""
import importlib.util
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0002/parent.py')
spec=importlib.util.spec_from_file_location('frozen_parent',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Trace(m.Candidate):
    def _compress_columns(self):
        self.before=[tuple(c) for c in self._columns]
        super()._compress_columns()
        self.after=[tuple(c) for c in self._columns]
    def _build_outputs(self):
        super()._build_outputs()
t=Trace()._build_circuit()
from collections import defaultdict
fans=defaultdict(list)
for i,n in enumerate(t.nodes):
    for k in n.inputs: fans[k].append(i)
print('slots',t.partial_product_count,'cost',t.gatecost().total)
for col in range(9):
    print('COL',col,'before',[(i,t.nodes[i].kind, t.nodes[i].inputs) for i in t.before[col]],'after',[(i,t.nodes[i].kind,t.nodes[i].inputs) for i in t.after[col]],'output',t.output_ids[col])
for col in (2,3,4,5,6,7):
    for i in t.after[col]:
        print('BOUNDARY',col,i,'fanouts',fans[i], 'output_indices',[j for j,x in enumerate(t.output_ids) if x==i])
