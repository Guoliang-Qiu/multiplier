"""Inspect only local compensation observations and column slots."""
from pathlib import Path
import sys
sys.path.insert(0,'/home/guoliang/multiplier')
import gate_cost
base=gate_cost.load_module(Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0001/parent.py'))
class Inspection(base.Candidate):
 def _product_columns(self,*args):
  cols=super()._product_columns(*args)
  for c in (4,5,6):
   print('final column',c,[(i,v,self.nodes[v].inputs) for i,v in enumerate(cols[c]) if self.nodes[v].kind=='OR' and self._zero in self.nodes[v].inputs])
  return cols
Inspection()._build_circuit()
