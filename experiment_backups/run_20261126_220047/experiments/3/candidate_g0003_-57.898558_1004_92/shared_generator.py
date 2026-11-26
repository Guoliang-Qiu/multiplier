"""Test sharing across adjacent Booth partial-product bits."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'primitive_base.py').read_text()
old='''                a = self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),
                              self._and(one, q_bits[2 * step + 1]))'''
new='''                # k=2 also shares the sign XOR with k=3.
                a = self._or(self._and(one, get_xor(2)), self._and(two, p))'''
assert old in s
branch='''                    if step in (0, 1, 2, 3) and 3 <= k <= 8 and k < q_bits_of_step - 1:
                        # For every non-top row, mutually exclusive Booth digits
                        # expose (one & bit[k]) | (two & bit[k-1]); sign
                        # correction toggles precisely the selected digit.
                        cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))
                        # Shared kit port order: (a, b, c, d, e).
                        val = self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),
                                                  self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)
                    elif k == q_bits_of_step - 1 and step < 4:'''
assert branch in s
s=s.replace(branch,'''                    if k == q_bits_of_step - 1 and step < 4:''')
(p/'shared_xor.py').write_text(s)
(p/'shared_xor_k2.py').write_text(s.replace(old,new))
