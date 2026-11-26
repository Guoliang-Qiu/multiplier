import importlib.util, json
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0002/parent.py')
s=importlib.util.spec_from_file_location('parent',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
class Trace(m.Candidate):
    def _compress_columns(self):
        self.pre=[list(x) for x in self._columns]
        super()._compress_columns()
        self.post=[list(x) for x in self._columns]
    def _build_outputs(self):
        super()._build_outputs()
c=Trace()._build_circuit()
reach=set(); fanout={}
def trace(n):
    if n in reach:return
    reach.add(n)
    for x in c.nodes[n].inputs:trace(x)
for n in c.output_ids:trace(n)
for n in reach:
    for x in c.nodes[n].inputs:fanout.setdefault(x,[]).append(n)
def desc(n):
    x=c.nodes[n];return {'id':n,'kind':x.kind,'inputs':list(x.inputs),'reachable':n in reach,'consumers':fanout.get(n,[])}
print(json.dumps({'pre':[[desc(n) for n in bucket] for bucket in c.pre[:9]],'post':[[desc(n) for n in bucket] for bucket in c.post[:9]],'outputs':[desc(n) for n in c.output_ids[6:10]],'cost':c.gatecost().total,'slots':c.partial_product_count},indent=2))
