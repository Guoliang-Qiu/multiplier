import importlib.util
from pathlib import Path
root=Path('/home/guoliang/multiplier')
p=root/'generations/13/candidate_g0013_-58.361045_1040_98.py'
s=importlib.util.spec_from_file_location('parent',p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
x=m.Candidate();a,b,c,d,z,o=x.setup();cols=x._product_columns(a,b,c,d,z,o)
for j in range(8):
 print(j,len(cols[j]),[(i,x.nodes[i].kind,x.nodes[i].inputs) for i in cols[j]])
