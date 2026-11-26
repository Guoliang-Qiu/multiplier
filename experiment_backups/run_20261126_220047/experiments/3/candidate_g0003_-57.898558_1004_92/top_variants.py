"""Optimize the exact top-row sign selector, preserving its truth table."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'top_xorsop.py').read_text()
old='''                    val = self._and(self._or(one, negative), self._not(self._xor(low, mk)))'''
assert old in s
# one=~q8 & q7, negative=q8 & ~q7, hence active=q8 XOR q7,
# and active & ~(q7 XOR mk) is an exact identity for every input.
variants={
 'top_active_xor': '                    val = self._and(self._xor(m, low), self._not(self._xor(low, mk)))',
 'top_orxor': '                    val = self._and(self._or(one, negative), self._not(self._xor(low, mk)))',
 'top_mux': '                    val = self._or(self._and(one, mk), self._and(negative, self._not(mk)))',
}
for name,new in variants.items():
    (p/(name+'.py')).write_text(s.replace(old,new))
