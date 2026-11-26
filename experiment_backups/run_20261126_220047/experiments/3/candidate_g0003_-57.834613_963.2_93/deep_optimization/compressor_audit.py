"""Trace all low-column compressor invocations and their live sum/carry fanout."""
import importlib.util
from collections import defaultdict
p='experiments/3/candidate_g0003_0001/parent.py';s=importlib.util.spec_from_file_location('p',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Trace(m.Candidate):
 def _add3(self,*args):
  sum_,carry=super()._add3(*args)
  if self._trace_col<10:self.steps.append((self._trace_col,self._trace_index,args,sum_,carry))
  return sum_,carry
 def _compress_columns(self):
  self.steps=[]
  # invoke original compressor via tracing _columns proxy not needed: detect col through _gate call stack? copy stage with tracing only offline
  import inspect
  original=self._add3
  for col in range(m.OUT_TOTAL):
   self._columns[col].sort(key=lambda n:(self.nodes[n].kind,n)) if 4<=col<10 else None
   compressor_index=0
   while len(self._columns[col])>=3:
    x0,x1,x2=(self._columns[col].pop(),self._columns[col].pop(),self._columns[col].pop())
    self._trace_col=col;self._trace_index=compressor_index
    if col in self.MAJ_COLS and all(n not in (self._zero,self._one) for n in (x0,x1,x2)):
     ac=self._and(x0,x2); carry=self._and(self._or(x1,ac),self._or(x0,x2));total=None
     self.steps.append((col,compressor_index,(x0,x1,x2),total,carry))
     compressor_index+=1
     if col+1<m.OUT_TOTAL:self._columns[col+1].append(carry)
     continue
    if col==3 and compressor_index<=1:
     ac=self._and(x0,x2);bo=self._or(x1,ac);ao=self._or(x0,x2);carry=self._and(bo,ao);total=self._xor(bo,ao)
     self.steps.append((col,compressor_index,(x0,x1,x2),total,carry))
    else:total,carry=self._add3(x0,x1,x2)
    compressor_index+=1;self._columns[col].append(total)
    if col+1<m.OUT_TOTAL:self._columns[col+1].append(carry)
x=Trace()._build_circuit();reachable=set()
def visit(n):
 if n in reachable:return
 reachable.add(n)
 for a in x.nodes[n].inputs:visit(a)
for n in x.output_ids:visit(n)
for col,index,args,total,carry in x.steps:
 if col<9:print(col,index,'args',','.join(x.nodes[n].kind for n in args),'sum',total, total in reachable if total is not None else None,'carry',carry,carry in reachable)
