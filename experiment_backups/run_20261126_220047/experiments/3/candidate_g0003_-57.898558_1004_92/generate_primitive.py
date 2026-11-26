"""Generate primitive-only staged fusion trials from the eligible parent."""
from pathlib import Path
root=Path('/home/guoliang/multiplier')
exp=root/'experiments/3/candidate_g0003_0008'
src=(root/'generations/3/candidate_g0003_-57.898558_992.8_92.py').read_text()
src=src.replace('self._mux_xor(one, m_bits[2], two, p,\n                                  self._and(one, q_bits[2 * step + 1]))', 'self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),\n                              self._and(one, q_bits[2 * step + 1]))')
src=src.replace('self._mux_xor(one, self._bit(m_bits, k, zero),\n                                            two, self._bit(m_bits, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),\n                                                  self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)')
src=src.replace('self._mux_xor(d[1], d[0], d[1], self._not(c[2]),\n                            self._and(d[0], c[3]))', 'self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),\n                            self._and(d[0], c[3]))')
src=src.replace('self._mux_xor(b[0], a[4], first, a[3], b[1])', 'self._xor(self._or(self._and(b[0], a[4]), self._and(first, a[3])), b[1])')
src=src.replace('        # The kit hash-conses this MUX_XOR with its existing partial product.','        # Reuse the early Booth observation through local primitive gates.')
src=src.replace('        # MUX_XOR uses (a,b,c,d,e) with e XOR ((a&b)|(c&d)).','        # The correction is an XOR of factored input predicates.')
(exp/'primitive_base.py').write_text(src)
print('wrote',exp/'primitive_base.py')
