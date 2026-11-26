"""Generate focused gate-level variants of the permitted-gate A backbone."""
from pathlib import Path
p = Path(__file__).resolve().parent
base = (p/'a_expand.py').read_text()
cheap = (p/'a_xor.py').read_text()
variants = {}
variants['a_no_mux_rows'] = base.replace('val = self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),\n                                                  self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)', 'val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))')
variants['a_no_mux_all'] = variants['a_no_mux_rows'].replace('a = self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),\n                              self._and(one, q_bits[2 * step + 1]))', 'a = self._or(self._and(one, get_xor(2)), self._and(two, p))')
variants['a_special0'] = variants['a_no_mux_all'].replace('val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))\n                    elif', 'val = self._or(self._and(one, get_xor(k)),\n                                       self._and(two, self._not(m_bits[k - 1]) if step == 0 else get_xor(k - 1)))\n                    elif')
variants['a_g_factored'] = variants['a_no_mux_all'].replace('self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),\n                                  self._and(d[0], c[3]))', 'self._or(self._and(d[1], self._xor(d[0], c[2])),\n                                self._and(self._not(d[1]), self._and(d[0], c[3])))')
variants['a_special0_cheap'] = variants['a_special0'].replace('    def _one_product_columns', cheap[cheap.index('    def _xor(self, a, b):'):cheap.index('    def _one_product_columns')]+'    def _one_product_columns', 1)
for name, src in variants.items():
    assert '_mux_xor(' not in src
    (p/(name+'.py')).write_text(src)
