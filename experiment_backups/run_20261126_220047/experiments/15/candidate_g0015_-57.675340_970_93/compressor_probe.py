"""Instrument local compressor coincidences and output cone without graph rewrites."""
import importlib.util, sys, collections
sys.path.insert(0, '/home/guoliang/open_question_solver')
p='/home/guoliang/multiplier/experiments/15/candidate_g0015_0009/b_nomux.py'
spec=importlib.util.spec_from_file_location('candidate',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Probe(m.Candidate):
    def __init__(self):
        super().__init__();self.hits=collections.Counter();self.col=-1
    def _add3(self,x,y,z):
        for a,b in ((x,y),(x,z),(y,z)):
            if a==b:self.hits[(self.col,'identical')]+=1
            if self.nodes[a].kind=='NOT' and self.nodes[a].inputs[0]==b:self.hits[(self.col,'opposite')]+=1
            if self.nodes[b].kind=='NOT' and self.nodes[b].inputs[0]==a:self.hits[(self.col,'opposite')]+=1
        return super()._add3(x,y,z)
    def _compress_columns(self):
        for col in range(m.OUT_TOTAL):
            self.col=col
            while len(self._columns[col])>=3:
                x,y,z=(self._columns[col].pop(),self._columns[col].pop(),self._columns[col].pop())
                if col in self.MAJ_COLS and all(t not in (self._zero,self._one) for t in (x,y,z)):
                    ac=self._and(x,z);bc=self._or(y,ac);ad=self._or(x,z);carry=self._and(bc,ad)
                    self._columns[col+1].append(carry)
                    continue
                if col==3:
                    raise AssertionError('Unexpected col3')
                total,carry=self._add3(x,y,z)
                self._columns[col].append(total)
                if col+1<m.OUT_TOTAL:self._columns[col+1].append(carry)
    def _build_outputs(self):
        self.col=-2;super()._build_outputs()
c=Probe()._build_circuit();print(c.hits)
