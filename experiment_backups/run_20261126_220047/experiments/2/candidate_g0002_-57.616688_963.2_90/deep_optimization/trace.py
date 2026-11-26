import importlib.util
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0004/parent.py')
s=importlib.util.spec_from_file_location('frozen_parent',p); m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Trace(m.Candidate):
    def _product_columns(self,a,b,c,d,zero,one):
        cols=super()._product_columns(a,b,c,d,zero,one)
        print('pre-compression low columns',[(i,[(j,self.describe(n)) for j,n in enumerate(cols[i])]) for i in range(4,8)])
        return cols
    def describe(self,n):
        node=self.nodes[n]
        if node.kind.startswith('IN_'): return node.kind+'['+str((n-2)%9)+']'
        return str(n)+':'+node.kind+'('+','.join(map(str,node.inputs))+')'
    def _build_outputs(self):
        print('post-compression low columns',[(i,[self.describe(n) for n in self._columns[i]]) for i in range(4,9)])
        super()._build_outputs()
c=Trace()._build_circuit(); print('observed outputs',[(i,c.describe(c.output_ids[i])) for i in range(6,10)]);print('slots',c.partial_product_count,'cost',c.gatecost().total)
