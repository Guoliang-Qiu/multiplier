"""Inspect output compressor column shapes without modifying candidate."""
import importlib.util
from pathlib import Path
p=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('candidate',p/'a_special0_cheap.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class C(m.Candidate):
 def _build_outputs(self):
  for col,b in enumerate(self._columns):
   print(col,len(b),[self.nodes[n].kind for n in b],flush=True)
  super()._build_outputs()
c=C()._build_circuit();print('cost',c.gatecost().total)
