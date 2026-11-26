import importlib.util,sys
sys.path.insert(0,'/home/guoliang/open_question_solver')
p='/home/guoliang/multiplier/experiments/4/candidate_g0004_0001/parent.py'
s=importlib.util.spec_from_file_location('p',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Inspect(m.Candidate):
 def _compress_columns(self):
  self.pre=[x[:] for x in self._columns]
  super()._compress_columns()
  self.post=[x[:] for x in self._columns]
 def _build_outputs(self):
  for col in list(range(9))+[16,17,18]:
   print('column',col,'pre',self.pre[col],'post',self.post[col])
  super()._build_outputs()
c=Inspect()._build_circuit()
for i in range(4,9):print('output',i,c.output_ids[i])
