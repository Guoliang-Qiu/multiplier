"""Inspect the weighted column-four interface, without changing candidates."""
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0, '/home/guoliang/open_question_solver')
ROOT = Path('/home/guoliang/multiplier/generations/15')
for filename in ('candidate_g0015_-57.711990_970.2_91.py', 'candidate_g0015_-57.675340_950_93.py'):
    spec = importlib.util.spec_from_file_location('parent', ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    candidate = mod.Candidate()
    a,b,c,d,zero,one = candidate.setup()
    col = candidate._product_columns(a,b,c,d,zero,one)
    print(filename, 'slots', sum(map(len,col)))
    print('weighted column lengths', [len(x) for x in col])
    for i,n in enumerate(col[4]):
        node = candidate.nodes[n]
        print(i,n,node.kind,node.inputs)
