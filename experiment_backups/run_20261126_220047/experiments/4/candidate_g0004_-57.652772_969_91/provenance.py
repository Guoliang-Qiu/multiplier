"""Inspect selected B compensation nodes and their semantic column provenance."""
from pathlib import Path
import sys
sys.path.insert(0,'/home/guoliang/open_question_solver')
sys.path.insert(0,'/home/guoliang/multiplier/experiments/4/candidate_g0004_0009')
from trial_b_only_col4 import Candidate
c=Candidate(); a,b,d,e,z,o=c.setup(); cols=c._product_columns(a,b,d,e,z,o)
for n in (94,230,414,415,416,689,722):
    node=c.nodes[n]; print('NODE',n,node.kind,node.inputs)
    for col,column in enumerate(cols):
        for index,v in enumerate(column):
            if n==v: print(' OUTPUT',col,index)
for k in (4,5,6):
    print('COLUMN',k,[(n,c.nodes[n].kind,c.nodes[n].inputs) for n in cols[k]])
