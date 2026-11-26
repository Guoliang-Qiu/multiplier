import sys
sys.path.insert(0, '/home/guoliang/open_question_solver')
import importlib.util
p='/home/guoliang/multiplier/experiments/1/candidate_g0001_0003/parent.py'
s=importlib.util.spec_from_file_location('parent',p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Probe(m.Candidate):
 def _compress_columns(self):
  print('before',[(i,len(x),[self.nodes[n].kind for n in x]) for i,x in enumerate(self._columns[:9])])
  super()._compress_columns()
  print('after',[(i,len(x),[self.nodes[n].kind for n in x]) for i,x in enumerate(self._columns[:9])])
 def _build_outputs(self):
  super()._build_outputs()
  print('output6',self.nodes[self.output_ids[6]])
p=Probe();p._build_circuit();print('cost',p.gatecost().total,'slots',p.partial_product_count)
