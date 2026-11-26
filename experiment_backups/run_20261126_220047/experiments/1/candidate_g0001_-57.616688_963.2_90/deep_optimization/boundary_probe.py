import importlib.util, sys
sys.path.insert(0,'/home/guoliang')
p='experiments/1/candidate_g0001_0004/parent.py'
s=importlib.util.spec_from_file_location('p',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Inspection(m.Candidate):
 def _compress_columns(self):
  print('input slots', [(i,len(x)) for i,x in enumerate(self._columns)])
  for i in range(4,8):
   print('column',i,'slots',[(j,self.nodes[n].kind,n) for j,n in enumerate(self._columns[i])])
  super()._compress_columns()
  for i in range(4,9):
   print('compressed column',i,[(self.nodes[n].kind,n) for n in self._columns[i]])
c=Inspection()._build_circuit();print('cost',c.gatecost().total)
