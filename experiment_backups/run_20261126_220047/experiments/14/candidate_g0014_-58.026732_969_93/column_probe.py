import sys
from pathlib import Path
sys.path.insert(0, '/home/guoliang/multiplier')
import gate_cost
p=Path('/home/guoliang/multiplier/generations/14/candidate_g0014_0000.py')
Parent=gate_cost.load_module(p).Candidate
class Inspect(Parent):
    def _compress_columns(self):
        self.original=[bucket[:] for bucket in self._columns]
        super()._compress_columns()
c=Inspect()._build_circuit()
for k,b in enumerate(c.original):
    if k<=11:
        print(k, len(b), [(j,n,c.nodes[n].kind) for j,n in enumerate(b)])
print('cost',c.gatecost().total,'slots',c.partial_product_count)
