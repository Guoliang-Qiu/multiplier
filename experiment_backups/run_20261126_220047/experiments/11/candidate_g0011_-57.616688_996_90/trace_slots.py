import importlib.util
from pathlib import Path
p=Path('/home/guoliang/multiplier/generations/11/candidate_g0011_-57.616688_959.2_90.py')
s=importlib.util.spec_from_file_location('parent',p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
for phase in ('_product_columns_before_compensation','_product_columns_before_compensation_previous','_product_columns_before_compensation_previous_previous'):
 y=m.Candidate(); aa,bb,cc,dd,zz,oo=y.setup(); cols=getattr(y,phase)(aa,bb,cc,dd,zz,oo)
 print('\n',phase,'node count',len(y.nodes),'slots',sum(map(len,cols)))
 for ci in range(4,7):print('COL',ci,[(ix,n,y.nodes[n].kind,y.nodes[n].inputs) for ix,n in enumerate(cols[ci])])
 for n in (94,230,414,415,416,689,722):
  if n<len(y.nodes):
   node=y.nodes[n];print('TARGET',n,node.kind,node.inputs,[(ci,ix) for ci,col in enumerate(cols) for ix,v in enumerate(col) if v==n])
