"""Inspect reachable column layout at stage boundaries."""
import importlib.util
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0006/parent.py')
s=importlib.util.spec_from_file_location('parent',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Inspect(m.Candidate):
 def _compress_columns(self):
  print('before',[(i,len(b),sum(n in (self._zero,self._one) for n in b)) for i,b in enumerate(self._columns)])
  super()._compress_columns()
  print('after',[(i,len(b),[self.nodes[n].kind for n in b]) for i,b in enumerate(self._columns)])
x=Inspect()._build_circuit()
print('cost',x.gatecost().total,'slots',x.partial_product_count)
