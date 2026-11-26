"""Second-stage local construction-time expression variants."""
from pathlib import Path
import itertools
OUT=Path(__file__).resolve().parent
original=(OUT/'shared_original_native.py').read_text()
old_a='''a = self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),
                              self._and(one, q_bits[2 * step + 1]))'''
old_early='''early = self._xor(self._or(self._and(b[0], a[4]), self._and(first, a[3])), b[1])'''
old_g='''g_0 = self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),
                            self._and(d[0], c[3]))'''
old_cell='''val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))'''
variants={
 'a': [old_a, 'a = self._or(self._and(one, get_xor(2)), self._and(two, p))',
       'a = self._or(self._and(one, self._xor(q_bits[2 * step + 1], m_bits[2])), self._and(two, p))'],
 'early':[old_early, 'early = self._or(self._and(b[0], self._xor(b[1], a[4])), self._and(first, self._xor(b[1], a[3])))'],
 'g':[old_g, 'g_0 = self._or(self._and(d[0], c[3]), self._and(d[1], self._or(d[0], self._not(c[2]))))',
      'g_0 = self._and(d[1], self._or(d[0], self._not(c[2])))'],
 'cell':[old_cell, '''val = self._or(self._and(one, self._xor(self._bit(m_bits, k, zero), negative)),
                                       self._and(two, self._xor(self._bit(m_bits, k - 1, zero), negative)))''']}
for i,(a,e,g,c) in enumerate(itertools.product(*variants.values())):
    t=original
    for old,new in ((old_a,a),(old_early,e),(old_g,g),(old_cell,c)):
        assert t.count(old)>=1
        t=t.replace(old,new)
    assert '_mux_xor(' not in t
    (OUT/f'local_{i:02d}.py').write_text(t)
