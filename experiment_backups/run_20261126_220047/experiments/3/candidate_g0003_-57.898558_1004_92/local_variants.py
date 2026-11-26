"""Local structural optimization variations without graph postprocessing."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'shared_xor_k2.py').read_text()
# Parent two observed top-row equivalence under the active Booth digit.
old='''                    val = self._or(self._and(one, mk), self._and(negative, self._not(mk)))'''
new='''                    val = self._and(self._or(one, negative), self._not(self._xor(low, mk)))'''
# This identity is NOT true for arbitrary top-row digit: test separately rather than treating as equivalence.
assert old in s
# Replace only top-row with original branch if k>=3; test full EVM independently.
(p/'top_rewrite.py').write_text(s.replace(old,new))
old2='''                    carry = self._or(self._and(x, y),
                                     self._and(z, self._or(x, y)))'''
new2='''                    carry = self._and(self._or(y, self._and(x, z)),
                                      self._or(x, z))'''
assert old2 in s
(p/'majority_factored.py').write_text(s.replace(old2,new2))
# Optimize local NOT distribution of k=2 observation (no equivalent primitive op reimplementation).
old3='''                a = self._or(self._and(one, get_xor(2)), self._and(two, p))'''
new3='''                a = self._or(self._and(one, self._xor(q_bits[2 * step + 1], m_bits[2])),
                             self._and(two, p))'''
assert old3 in s
(p/'carry_and_top.py').write_text(s.replace(old2,new2).replace(old,new))
