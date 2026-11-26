import importlib.util,sys
sys.path.insert(0,'/home/guoliang/open_question_solver')
p='/home/guoliang/multiplier/generations/9/candidate_g0009_-57.652772_965.2_91.py'
s=importlib.util.spec_from_file_location('parent',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
x=m.Candidate();x._build_circuit()
for i in [230,414,415]:
 print(i,x.nodes[i], 'inputs:',[(j,x.nodes[j]) for j in x.nodes[i].inputs])
print('output',len(x.nodes),x.partial_product_count)
for i in [179,177,178,368,376,378,379,380,367,374,375]:print(i,x.nodes[i])
y=m.Candidate();a,b,c,d,z,o=y.setup();cols=y._product_columns_before_compensation(a,b,c,d,z,o)
for k in [4,5]:print('column',k,[(n,y.nodes[n]) for n in cols[k]])
