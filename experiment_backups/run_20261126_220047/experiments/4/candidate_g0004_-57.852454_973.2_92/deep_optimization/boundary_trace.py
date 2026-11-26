"""Inspect semantic column buckets and active compression operations without source mutation."""
import importlib.util
p='/home/guoliang/multiplier/experiments/4/candidate_g0004_0000/parent.py'
s=importlib.util.spec_from_file_location('parent',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
c=m.Candidate(); original=c._compress_columns
def inspect():
 for k in range(4,9):
  print('pre',k,len(c._columns[k]),[(i,c.nodes[i].kind) for i in c._columns[k]])
 original()
 for k in range(4,9):
  print('post',k,len(c._columns[k]),[(i,c.nodes[i].kind) for i in c._columns[k]])
c._compress_columns=inspect;c._build_circuit()
for k in (6,7,8):
 n=c.output_ids[k]; print('output',k,n,c.nodes[n]); print('inputs',[(i,c.nodes[i]) for i in c.nodes[n].inputs]);
