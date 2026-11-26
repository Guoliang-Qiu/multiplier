"""Test alternate exact XOR realization for local Booth recode cones."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
old='''        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))'''
new='''        return self._or(self._and(a, self._not(b)), self._and(self._not(a), b))'''
assert old in s
(folder/'fused_xor_sop.py').write_text(s.replace(old,new))
new2='''        return self._and(self._or(a, b), self._or(self._not(a), self._not(b)))'''
(folder/'fused_xor_pos.py').write_text(s.replace(old,new2))
old3='''        for col, bucket in enumerate(all_columns):'''
(folder/'fused_18_cols.py').write_text(s.replace(old3,'''        for col, bucket in enumerate(all_columns[:18]):'''))
