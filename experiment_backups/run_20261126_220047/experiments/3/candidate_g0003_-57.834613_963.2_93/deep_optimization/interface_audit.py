"""Offline parent interface audit; no candidate modifications."""
import importlib.util
from collections import defaultdict
p='/home/guoliang/multiplier/experiments/3/candidate_g0003_0001/parent.py'
s=importlib.util.spec_from_file_location('freeze_parent',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Trace(m.Candidate):
 def _compress_columns(self):
  self.pre=[v[:] for v in self._columns]
  super()._compress_columns()
  self.post=[v[:] for v in self._columns]
x=Trace()._build_circuit(); children=defaultdict(list)
for i,node in enumerate(x.nodes):
 for v in node.inputs: children[v].append(i)
seen=set()
def walk(n):
 if n in seen:return
 seen.add(n)
 for v in x.nodes[n].inputs:walk(v)
for n in x.output_ids[6:]:walk(n)
print('cost-weighted reachable',sum({'AND':1,'OR':1,'XOR':3,'NOT':0,'MUX_XOR':4.8}.get(x.nodes[n].kind,0) for n in seen))
print('slots',x.partial_product_count)
for col in range(10):
 print('column',col,'pre',[(n,x.nodes[n].kind) for n in x.pre[col]],'post',[(n,x.nodes[n].kind) for n in x.post[col]])
for col in (5,6,7):
 for n in x.post[col]:print('boundary',col,n,'fanout',[(v,x.nodes[v].kind,v in seen) for v in children[n]])
print('bit6 expression', x.nodes[x.output_ids[6]])
print('bit7 expression', x.nodes[x.output_ids[7]])
print('output6/7', x.output_ids[6:8])
print('low post columns fanout to outputs',[(i, [n for n in x.post[i] if n in seen]) for i in range(8)])
